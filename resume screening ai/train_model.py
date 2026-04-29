"""
Train the AI Resume Screening model.

Run:
    python train_model.py
"""

from pathlib import Path
import re
import string
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


DATA_PATH = Path("dataset.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "resume_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"


def clean_text(text: str) -> str:
    """Clean resume text."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("dataset.csv not found.")

    df = pd.read_csv(DATA_PATH)

    if "resume_text" not in df.columns or "category" not in df.columns:
        raise ValueError("dataset.csv must contain resume_text and category columns.")

    df["clean_resume"] = df["resume_text"].apply(clean_text)

    X = df["clean_resume"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
