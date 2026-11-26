"""Train and compare sentiment analysis models.

Models:
- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine

The script uses a TF-IDF + classifier pipeline to avoid data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "sentiment_dataset.json"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
EVAL_PATH = MODELS_DIR / "evaluation_results.json"
RANDOM_STATE = 42


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}. Run src/data_processing.py first."
        )
    df = pd.read_json(path, encoding="utf-8")
    required = {"text", "sentiment", "source"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")
    df = df.dropna(subset=["text", "sentiment"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df = df[df["text"] != ""]
    df = df[df["sentiment"].isin(["positive", "negative", "neutral"])]
    if df.empty:
        raise ValueError("Dataset is empty after validation.")
    return df


def build_models() -> Dict[str, Pipeline]:
    tfidf = dict(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=50000,
        sublinear_tf=True,
    )
    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf)),
                ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight="balanced")),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf)),
                ("clf", MultinomialNB()),
            ]
        ),
        "Linear Support Vector Machine": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf)),
                ("clf", LinearSVC(random_state=RANDOM_STATE, class_weight="balanced")),
            ]
        ),
    }


def evaluate_predictions(y_true, y_pred) -> Dict:
    labels = ["negative", "neutral", "positive"]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_and_evaluate(test_size: float = 0.2) -> Dict:
    df = load_dataset()
    # Use fast cleaning (negation-preserving) for scalable training; TF-IDF handles tokenization.
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""].copy()

    X = df["clean_text"]
    y = df["sentiment"]
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )

    models = build_models()
    results = {}
    best_name = None
    best_score = -1.0
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate_predictions(y_test, preds)
        results[name] = metrics
        # Select by weighted F1; tie-break by accuracy.
        score = (metrics["f1_weighted"], metrics["accuracy"])
        if score > (best_score, -1.0):
            best_score = metrics["f1_weighted"]
            best_name = name
            best_model = model

    if best_model is None or best_name is None:
        raise RuntimeError("Model training failed: no model was selected.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "labels": ["negative", "neutral", "positive"],
        "random_state": RANDOM_STATE,
    }
    joblib.dump(artifact, MODEL_PATH)

    evaluation = {
        "best_model": best_name,
        "selection_metric": "f1_weighted",
        "random_state": RANDOM_STATE,
        "test_size": test_size,
        "dataset": {
            "path": str(DATA_PATH),
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "sentiment_counts": df["sentiment"].value_counts().to_dict(),
            "source_counts": df["source"].value_counts().to_dict() if "source" in df.columns else {},
        },
        "models": results,
    }
    with EVAL_PATH.open("w", encoding="utf-8") as f:
        json.dump(evaluation, f, ensure_ascii=False, indent=2)

    return evaluation


if __name__ == "__main__":
    eval_results = train_and_evaluate()
    print(json.dumps({"best_model": eval_results["best_model"], "models": {k: v["f1_weighted"] for k, v in eval_results["models"].items()}}, indent=2))
