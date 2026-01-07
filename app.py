from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback

from ticket_classifier import classify_ticket

app = Flask(__name__)
CORS(app)


@app.route("/health", methods=["GET"])
def health():
	return jsonify({"status": "ok"}), 200


@app.route("/classify", methods=["POST"])
def classify():
	try:
		data = request.get_json(force=True)
		if not isinstance(data, dict):
			return jsonify({"error": "Invalid JSON body"}), 400

		ticket = data.get("ticket")
		if not ticket:
			return jsonify({"error": "Missing 'ticket' in request body"}), 400

		# Call the classifier (this may initialize heavy models on first import)
		result = classify_ticket(ticket)

		return jsonify(result), 200
	except Exception as e:
		tb = traceback.format_exc()
		return jsonify({"error": str(e), "trace": tb}), 500


if __name__ == "__main__":
	app.run(host="0.0.0.0", port=8000)

