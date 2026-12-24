"""Explainable SMS Spam Detection inference engine."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import joblib
import numpy as np


URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+|\b\w+\.(com|in|net|org|xyz|bit\.ly)\b)", re.I)
URGENCY_WORDS = {"urgent", "immediately", "now", "claim", "expire", "limited", "blocked", "suspended", "verify"}
REWARD_WORDS = {"free", "win", "won", "prize", "lottery", "cash", "bonus", "offer", "reward", "gift"}


class SpamEngine:
    """Loads the trained MultinomialNB classifier and TF-IDF vectorizer once."""

    def __init__(self, base_dir: str = ".") -> None:
        self.model = joblib.load(os.path.join(base_dir, "spam_sms_model.pkl"))
        self.vectorizer = joblib.load(os.path.join(base_dir, "tfidf_vectorizer.pkl"))
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())
        # Log-likelihood ratio: positive -> spam indicator, negative -> ham indicator
        self.log_odds = self.model.feature_log_prob_[1] - self.model.feature_log_prob_[0]

    def get_info(self) -> dict[str, Any]:
        return {
            "model_type": type(self.model).__name__,
            "vocab_size": int(len(self.vectorizer.vocabulary_)),
            "reported_accuracy": "96.86%",
            "classes": ["Ham (Safe)", "Spam"],
        }

    def _detect_signals(self, text: str) -> list[str]:
        signals: list[str] = []
        lower = text.lower()
        tokens = set(re.findall(r"[a-z0-9]+", lower))

        if URL_PATTERN.search(text):
            signals.append("Contains URL / Link")
        if tokens & URGENCY_WORDS:
            signals.append("Urgency / Action Pressure")
        if tokens & REWARD_WORDS or any(sym in text for sym in ("₹", "$", "£")):
            signals.append("Prize / Financial Lure")
        if re.search(r"\b\d{4,6}\b", text) and "otp" in tokens:
            signals.append("OTP Pattern (Typically Transactional)")
        return signals

    def analyze(self, text: str) -> dict[str, Any]:
        start = time.perf_counter()
        vec = self.vectorizer.transform([text])
        proba = self.model.predict_proba(vec)[0]
        pred = int(self.model.predict(vec)[0])

        ham_prob = round(float(proba[0]) * 100.0, 2)
        spam_prob = round(float(proba[1]) * 100.0, 2)

        if spam_prob >= 75:
            risk_level = "High Risk"
        elif spam_prob >= 45:
            risk_level = "Suspicious"
        else:
            risk_level = "Safe"

        # Explainability: top contributing tokens in this message
        nz_indices = vec.nonzero()[1]
        token_scores = []
        for idx in nz_indices:
            tfidf_val = float(vec[0, idx])
            score = float(self.log_odds[idx]) * tfidf_val
            token_scores.append((str(self.feature_names[idx]), round(score, 4)))

        spam_triggers = [
            {"word": w, "score": s}
            for w, s in sorted(token_scores, key=lambda x: x[1], reverse=True)
            if s > 0
        ][:6]
        ham_signals = [
            {"word": w, "score": abs(s)}
            for w, s in sorted(token_scores, key=lambda x: x[1])
            if s < 0
        ][:6]

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "text": text,
            "prediction": "SPAM" if pred == 1 else "HAM",
            "is_spam": pred == 1,
            "spam_probability": spam_prob,
            "ham_probability": ham_prob,
            "risk_level": risk_level,
            "spam_triggers": spam_triggers,
            "ham_signals": ham_signals,
            "threat_signals": self._detect_signals(text),
            "latency_ms": elapsed_ms,
        }

    def analyze_batch(self, messages: list[str]) -> dict[str, Any]:
        results = [self.analyze(m) for m in messages if m.strip()]
        spam_count = sum(1 for r in results if r["is_spam"])
        return {
            "total": len(results),
            "spam_count": spam_count,
            "ham_count": len(results) - spam_count,
            "results": results,
        }
