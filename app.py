from flask import Flask, render_template, request, jsonify
#from spellchecker import correct_text

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/check", methods=["POST"])
def check():
    text = request.json["text"]

    #corrected = correct_text(text)

    return jsonify({
        "original": text,
        #"corrected": corrected
    })

if __name__ == "__main__":
    app.run(debug=True)