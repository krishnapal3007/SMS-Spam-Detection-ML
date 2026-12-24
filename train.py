"""Training script for SMS Spam Detection using TF-IDF and Multinomial Naive Bayes."""

from __future__ import annotations

import argparse
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def train_model(csv_path: str = "spam.csv", output_dir: str = ".") -> None:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place spam.csv in the project root to retrain."
        )

    df = pd.read_csv(csv_path, encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "message"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(df["message"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, "spam_sms_model.pkl"))
    joblib.dump(vectorizer, os.path.join(output_dir, "tfidf_vectorizer.pkl"))
    print("Saved spam_sms_model.pkl and tfidf_vectorizer.pkl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SMS Spam Detection model.")
    parser.add_argument("--csv", default="spam.csv", help="Path to spam.csv dataset")
    parser.add_argument("--output-dir", default=".", help="Directory to save model files")
    args = parser.parse_args()
    train_model(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
