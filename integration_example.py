"""Example integration; merge the route body into Member 1's existing app.py."""
from flask import Flask, jsonify, request
from nlp_spellchecker import analyze_text

app = Flask(__name__)

@app.post("/check")
def check():
    payload = request.get_json(silent=True) or {}
    user_text = payload.get("text", "")
    if not isinstance(user_text, str):
        return jsonify({"error": "text must be a string"}), 400

    result = analyze_text(user_text)
    print("Original:", result["original"])
    print("Corrected:", result["corrected"])
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
