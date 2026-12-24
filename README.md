# SpamShield AI — SMS Spam Detection

An explainable real-time **SMS & Phishing Detection** web application powered by **TF-IDF Vectorization** and **Multinomial Naive Bayes** (`96.86%` accuracy), built with Flask.

## Project Structure

- `app.py` — Flask web server and REST API (`/`, `/api/info`, `/api/predict`, `/api/batch`)
- `spam_engine.py` — Inference engine with token-level TF-IDF explainability, heuristic threat signals, and batch scanning
- `train.py` — Standalone Python training script (replaces Jupyter notebook)
- `templates/index.html` — Interactive SpamShield AI web UI
- `spam_sms_model.pkl` & `tfidf_vectorizer.pkl` — Pre-trained model and vectorizer

## Quick Start

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 app.py
```

Open `http://127.0.0.1:5001` in your browser (or press **F5** in VS Code).
