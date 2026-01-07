import json
import logging
from typing import List
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser

import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# -------------------------------------------------------------------
# 1. Load Embeddings (same model used during indexing)
# NOTE: Keep these top-level so they are deterministic when imported.
# If you prefer lazy init, we can move them into a startup function.
# -------------------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------------------------------------------------------
# 2. Load Persisted Chroma Vector Store
# -------------------------------------------------------------------

vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vector_db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)


# -------------------------------------------------------------------
# 3. Initialize Gemini 2.5 Flash
# -------------------------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.0
)


# -------------------------------------------------------------------
# 4. Output Parser (Strict JSON)
# -------------------------------------------------------------------

output_parser = JsonOutputParser()


# -------------------------------------------------------------------
# Helper: robust retriever call
# Try common retriever method names to maximize compatibility.
# -------------------------------------------------------------------

def get_similar_docs(query: str, retriever, k: int = 5) -> List:
    """Return list of docs from retriever using common method names.

    Falls back gracefully if a method is not available.
    """
    # Prefer explicit method names used by LangChain
    try:
        if hasattr(retriever, "get_relevant_documents"):
            return retriever.get_relevant_documents(query)
        if hasattr(retriever, "get_relevant_items"):
            return retriever.get_relevant_items(query)
        if hasattr(retriever, "retrieve"):
            return retriever.retrieve(query)
        # Some thin wrappers expose invoke
        if hasattr(retriever, "invoke"):
            return retriever.invoke(query)
    except Exception as e:
        logger.warning("Retriever call failed: %s", e)

    # Last resort: try calling retriever directly
    try:
        return retriever(query)
    except Exception as e:
        logger.error("All retriever methods failed: %s", e)
        return []


# -------------------------------------------------------------------
# 5. Improved Prompt Template
# - Include severity options correctly
# - Request a confidence score and sources returned
# - Ask for a short reasoning (<=20 words)
# - Return strict JSON with specified fields
# -------------------------------------------------------------------

prompt = PromptTemplate(
    template="""
You are a support ticket classification agent for a SaaS payroll platform.

Your responsibilities:
- Identify the most appropriate ticket category (single best category)
- Identify severity level
- Provide a confidence score between 0.0 and 1.0 (higher is better)
- Provide a brief reasoning (<=20 words)

Severity definitions:
- Critical: System outage, security breach, data corruption
- High: Core feature broken, multiple users impacted
- Medium: Feature partially broken, workaround exists
- Low: Minor UI or usability issue

Customer Ticket:
{ticket}

Similar Past Tickets (use only as context; don't cite more than 3):
{context}

Return ONLY valid JSON (no extra text) in this exact format:
{{
  "Category": "<string>",
  "Severity": "<Critical | High | Medium | Low>",
  "Reasoning": "<string, <=30 words>",
}}

Make sure "Severity" is one of the four exact options and "Confidence" is a number.
""",
    input_variables=["ticket", "context"]
)


# -------------------------------------------------------------------
# 6. Core Classification Logic (improved)
# - Build concise context with source identifiers
# - Robustly call the retriever and LLM
# - Parse JSON safely and include fallback handling
# -------------------------------------------------------------------

def _format_context(docs: List) -> str:
    if not docs:
        return "No similar past tickets found."

    lines = []
    for i, doc in enumerate(docs[:3]):
        source = None
        try:
            meta = getattr(doc, "metadata", {}) or {}
            source = meta.get("source") or meta.get("id") or meta.get("filename")
        except Exception:
            source = None

        preview = getattr(doc, "page_content", str(doc))
        preview = preview.replace("\n", " ")[:500]
        if source:
            lines.append(f"[{source}] {preview}")
        else:
            lines.append(preview)

    return "\n\n".join(lines)


def classify_ticket(ticket_text: str) -> dict:
    start = time.time()

    docs = get_similar_docs(ticket_text, retriever)

    context = _format_context(docs)

    formatted_prompt = prompt.format(
        ticket=ticket_text,
        context=context
    )

    logger.info("Sending prompt to LLM (len=%d chars)", len(formatted_prompt))

    response = llm.invoke([
        HumanMessage(content=formatted_prompt)
    ])

    # Extract textual content from possible response shapes
    raw_content = None
    try:
        if hasattr(response, "content"):
            raw_content = response.content
        elif isinstance(response, dict) and "content" in response:
            raw_content = response["content"]
        else:
            raw_content = str(response)
    except Exception:
        raw_content = str(response)

    logger.debug("Raw LLM response: %s", raw_content)

    # Try to parse JSON using the output parser first, fallback to json.loads
    parsed = None
    try:
        parsed = output_parser.parse(raw_content)
    except Exception as e:
        logger.warning("JsonOutputParser failed: %s; trying json.loads", e)
        try:
            parsed = json.loads(raw_content)
        except Exception as e2:
            logger.error("Failed to parse LLM output as JSON: %s", e2)
            raise ValueError("LLM output was not valid JSON")

    # Ensure required keys and normalize
    result = {
        "Category": parsed.get("Category") if isinstance(parsed, dict) else None,
        "Severity": parsed.get("Severity") if isinstance(parsed, dict) else None,
        "Reasoning": parsed.get("Reasoning") if isinstance(parsed, dict) else None,
    }

    # Normalize confidence
    try:
        conf = parsed.get("Confidence")
        if isinstance(conf, str):
            conf = float(conf)
        if isinstance(conf, (int, float)):
            # clamp
            result["Confidence"] = max(0.0, min(1.0, float(conf)))
    except Exception:
        result["Confidence"] = None

    elapsed = time.time() - start
    logger.info("Classification completed in %.2fs; Category=%s Severity=%s", elapsed, result["Category"], result["Severity"])

    return result


# -------------------------------------------------------------------
# 7. Interactive CLI Input (unchanged behavior)
# -------------------------------------------------------------------

def main():
    print("\n=== Customer Support Ticket Classifier ===")
    print("Enter your ticket below. Press ENTER twice to submit.\n")

    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)

    ticket_text = "\n".join(lines).strip()

    if not ticket_text:
        print("No ticket entered. Exiting.")
        return

    print("\nProcessing ticket...\n")

    try:
        result = classify_ticket(ticket_text)
        print("Classification Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print("Error while classifying ticket:")
        print(str(e))


# -------------------------------------------------------------------
# 8. Entry Point
# -------------------------------------------------------------------

if __name__ == "__main__":
    main()
