"""Evaluate the saved sentiment model on the processed dataset."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_text
from src.train_model import DATA_PATH, EVAL_PATH, MODEL_PATH, RANDOM_STATE, evaluate_predictions, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate_saved_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}. Run src/train_model.py first.")
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation results not found: {EVAL_PATH}. Run src/train_model.py first.")

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    df = load_dataset(DATA_PATH)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""]

    X = df["clean_text"]
    y = df["sentiment"]
    stratify = y if y.value_counts().min() >= 2 else None
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
    )
    preds = model.predict(X_test)
    metrics = evaluate_predictions(y_test, preds)
    return {
        "model_name": artifact.get("model_name", "saved_model"),
        "metrics": metrics,
        "test_records": int(len(X_test)),
    }


if __name__ == "__main__":
    result = evaluate_saved_model()
    print(json.dumps({"model": result["model_name"], "accuracy": result["metrics"]["accuracy"], "f1_weighted": result["metrics"]["f1_weighted"]}, indent=2))
