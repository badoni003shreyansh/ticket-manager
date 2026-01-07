from langchain_community.document_loaders import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

CSV_FILE_PATH = "final_ticket_classifier_dataset.csv"

if not os.path.exists(CSV_FILE_PATH):
    raise FileNotFoundError(f"CSV file not found at path: {CSV_FILE_PATH}")

loader = CSVLoader(
    file_path=CSV_FILE_PATH,
    encoding="utf-8"
)

documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunked_documents = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = Chroma.from_documents(
    documents=chunked_documents,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print(f"Embeddings successfully created for {len(chunked_documents)} chunks.")
