"""Flask web server for SpamShield AI (SMS Spam Detection)."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from spam_engine import SpamEngine


app = Flask(__name__)
engine = SpamEngine(base_dir=".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/info", methods=["GET"])
def info():
    return jsonify(engine.get_info())


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please enter an SMS message to analyze."}), 400
    return jsonify(engine.analyze(text))


@app.route("/api/batch", methods=["POST"])
def batch_predict():
    data = request.get_json(silent=True) or {}
    raw = str(data.get("messages", "")).strip()
    if not raw:
        return jsonify({"error": "Please provide one or more messages (one per line)."}), 400
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return jsonify(engine.analyze_batch(lines[:50]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)
