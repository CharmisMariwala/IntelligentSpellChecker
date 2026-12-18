from flask import Flask, render_template, request, jsonify
from nlp_spellchecker import analyze_text

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/check", methods=["POST"])
def check():
    try:
        data = request.get_json(silent=True) or {}
        user_text = data.get("text", "")

        result = analyze_text(user_text)

        return jsonify({
            "original": result["original"],
            "corrected": result["corrected"],
            "issues": result["issues"],
            "has_errors": result["has_errors"]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)