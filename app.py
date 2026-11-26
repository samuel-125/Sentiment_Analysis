"""Streamlit app for the Sentiment Analysis project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.preprocessing import clean_text


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "sentiment_dataset.json"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_model.joblib"
EVAL_PATH = PROJECT_ROOT / "models" / "evaluation_results.json"

st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

SENTIMENT_COLORS = {
    "positive": "#1B9E77",
    "negative": "#D95F02",
    "neutral": "#7570B3",
}


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    df = pd.read_json(DATA_PATH, encoding="utf-8")
    expected = {"text", "sentiment", "source"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df["text"] = df["text"].astype(str)
    df["sentiment"] = df["sentiment"].astype(str).str.lower()
    df["source"] = df["source"].astype(str).str.lower()
    return df


@st.cache_resource(show_spinner=False)
def load_model_artifact() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_evaluation() -> dict[str, Any] | None:
    if not EVAL_PATH.exists():
        return None
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def sentiment_badge(sentiment: str) -> str:
    color = SENTIMENT_COLORS.get(sentiment, "#444444")
    label = sentiment.capitalize()
    return (
        f"<span style='background:{color};color:white;padding:0.35rem 0.75rem;"
        f"border-radius:999px;font-weight:600;font-size:0.95rem;'>{label}</span>"
    )


def predict_sentiment(text: str, artifact: dict[str, Any]) -> dict[str, Any]:
    model = artifact["model"]
    cleaned = clean_text(text)
    if not cleaned.strip():
        return {"error": "Text is empty after preprocessing. Please enter meaningful text."}
    pred = str(model.predict([cleaned])[0]).lower()
    result: dict[str, Any] = {"sentiment": pred, "cleaned_text": cleaned, "confidence": None}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        classes = [str(c).lower() for c in model.classes_]
        prob_map = {c: float(p) for c, p in zip(classes, probs)}
        result["confidence"] = prob_map.get(pred)
        result["probabilities"] = prob_map
    elif hasattr(model, "decision_function"):
        # LinearSVC: provide decision scores as non-probabilistic confidence indicator.
        scores = model.decision_function([cleaned])
        if getattr(scores, "ndim", 1) == 1:
            # Binary edge case; not expected for 3 classes, but handle safely.
            result["decision_score"] = float(scores[0])
        else:
            classes = [str(c).lower() for c in model.classes_]
            score_map = {c: float(s) for c, s in zip(classes, scores[0])}
            result["decision_scores"] = score_map
    return result


def render_home(df: pd.DataFrame | None, evaluation: dict[str, Any] | None, artifact: dict[str, Any] | None) -> None:
    st.title("SENTIMENT ANALYSIS SYSTEM")
    st.caption("Sentiment Analysis Using Natural Language Processing and Machine Learning")

    col1, col2, col3, col4 = st.columns(4)
    total_records = len(df) if df is not None else 0
    sources = df["source"].nunique() if df is not None else 0
    best_model = evaluation.get("best_model") if evaluation else (artifact.get("model_name") if artifact else "N/A")
    best_acc = None
    if evaluation and best_model in evaluation.get("models", {}):
        best_acc = evaluation["models"][best_model].get("accuracy")
    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Data Sources", f"{sources}")
    col3.metric("Best Model", best_model or "N/A")
    col4.metric("Best Accuracy", f"{best_acc:.2%}" if isinstance(best_acc, (int, float)) else "N/A")

    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.subheader("Project Introduction")
        st.write(
            "This system analyzes Twitter and Reddit text to classify sentiment as "
            "**Positive**, **Negative**, or **Neutral**. It includes data processing, "
            "exploratory analysis, machine learning model comparison, and an interactive "
            "Streamlit interface for real-time predictions."
        )
        if df is None:
            st.warning("Processed dataset not found. Run the data processing pipeline to generate `data/sentiment_dataset.json`.")
    with right:
        st.subheader("Sentiment Distribution")
        if df is not None and not df.empty:
            dist = df["sentiment"].value_counts().reindex(["positive", "negative", "neutral"], fill_value=0)
            st.bar_chart(dist)
        else:
            st.info("No dataset available yet.")

    st.subheader("Dataset Source Statistics")
    if df is not None and not df.empty:
        src_counts = df["source"].value_counts()
        st.dataframe(src_counts.rename_axis("source").reset_index(name="records"), use_container_width=True)
    else:
        st.info("Source statistics will appear after the dataset is processed.")


def render_prediction(artifact: dict[str, Any] | None) -> None:
    st.header("Sentiment Prediction")
    if artifact is None:
        st.error("Trained model not found. Run `python -m src.train_model` after processing the dataset.")
        return

    st.write(f"Loaded model: **{artifact.get('model_name', 'Unknown')}**")
    samples = [
        "I love this! It works perfectly and made my day.",
        "This is terrible. I am very disappointed and frustrated.",
        "It is okay, nothing special but it does the job.",
    ]
    sample = st.selectbox("Example text samples", ["Select an example..."] + samples)
    default_text = "" if sample == "Select an example..." else sample
    text = st.text_area("Enter text to analyze", value=default_text, height=140, placeholder="Type a Twitter/Reddit-style message here...")

    if st.button("Analyze Sentiment", type="primary"):
        if not text or not text.strip():
            st.warning("Please enter some text before analyzing.")
            return
        with st.spinner("Analyzing sentiment..."):
            result = predict_sentiment(text, artifact)
        if "error" in result:
            st.warning(result["error"])
            return

        sentiment = result["sentiment"]
        st.markdown(f"### Predicted Sentiment: {sentiment_badge(sentiment)}", unsafe_allow_html=True)
        if result.get("confidence") is not None:
            st.write(f"Confidence: **{result['confidence']:.2%}**")
        if result.get("probabilities"):
            probs_df = pd.DataFrame(
                [{"sentiment": k, "probability": v} for k, v in result["probabilities"].items()]
            ).sort_values("probability", ascending=False)
            st.dataframe(probs_df, use_container_width=True, hide_index=True)
        if result.get("decision_scores"):
            st.caption("Linear SVM does not provide probabilities; showing decision scores instead.")
            scores_df = pd.DataFrame(
                [{"sentiment": k, "decision_score": v} for k, v in result["decision_scores"].items()]
            ).sort_values("decision_score", ascending=False)
            st.dataframe(scores_df, use_container_width=True, hide_index=True)
        with st.expander("Preprocessed text"):
            st.code(result["cleaned_text"])


def render_explorer(df: pd.DataFrame | None) -> None:
    st.header("Dataset Explorer")
    if df is None or df.empty:
        st.warning("Processed dataset not found. Run the data processing pipeline first.")
        return

    c1, c2 = st.columns(2)
    sentiment_filter = c1.multiselect("Filter by sentiment", ["positive", "negative", "neutral"], default=["positive", "negative", "neutral"])
    source_filter = c2.multiselect("Filter by source", sorted(df["source"].unique().tolist()), default=sorted(df["source"].unique().tolist()))

    filtered = df[df["sentiment"].isin(sentiment_filter) & df["source"].isin(source_filter)].copy()
    st.write(f"Showing **{len(filtered):,}** of **{len(df):,}** records.")
    st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)

    st.subheader("Sentiment Distribution")
    if not filtered.empty:
        st.bar_chart(filtered["sentiment"].value_counts().reindex(["positive", "negative", "neutral"], fill_value=0))
    else:
        st.info("No records match the selected filters.")


def render_performance(evaluation: dict[str, Any] | None) -> None:
    st.header("Model Performance")
    if evaluation is None:
        st.warning("Evaluation results not found. Run `python -m src.train_model` to train and evaluate models.")
        return

    models = evaluation.get("models", {})
    if not models:
        st.info("No model evaluation data available.")
        return

    rows = []
    for name, m in models.items():
        rows.append({
            "Model": name,
            "Accuracy": m.get("accuracy", 0.0),
            "Precision (weighted)": m.get("precision_weighted", 0.0),
            "Recall (weighted)": m.get("recall_weighted", 0.0),
            "F1 (weighted)": m.get("f1_weighted", 0.0),
        })
    comp_df = pd.DataFrame(rows).sort_values("F1 (weighted)", ascending=False)
    st.subheader("Model Comparison")
    st.dataframe(comp_df.style.format({
        "Accuracy": "{:.2%}",
        "Precision (weighted)": "{:.2%}",
        "Recall (weighted)": "{:.2%}",
        "F1 (weighted)": "{:.2%}",
    }), use_container_width=True, hide_index=True)

    best = evaluation.get("best_model")
    st.success(f"Best model selected by weighted F1-score: **{best}**" if best else "Best model not recorded.")

    model_name = st.selectbox("View detailed results for", list(models.keys()), index=list(models.keys()).index(best) if best in models else 0)
    m = models[model_name]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        labels = m.get("labels", ["negative", "neutral", "positive"])
        cm = pd.DataFrame(m.get("confusion_matrix", []), index=labels, columns=labels)
        st.dataframe(cm, use_container_width=True)
    with c2:
        st.subheader("Classification Report")
        report = m.get("classification_report", {})
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df, use_container_width=True)


def render_about() -> None:
    st.header("About Project")
    st.subheader("Project Objectives")
    st.markdown(
        """
        - Analyze text from Twitter and Reddit.
        - Classify sentiment as Positive, Negative, or Neutral.
        - Train and evaluate machine learning models.
        - Provide real-time sentiment prediction for user input.
        - Display dataset statistics and visualizations.
        - Deliver a professional Streamlit web interface.
        """
    )
    st.subheader("Technologies Used")
    st.markdown(
        """
        - **Python**: core programming language
        - **Pandas / NumPy**: data processing
        - **NLTK**: text preprocessing
        - **Scikit-learn**: TF-IDF and machine learning models
        - **Matplotlib / Seaborn / WordCloud**: visualization and EDA
        - **Streamlit**: web application
        - **Joblib**: model serialization
        """
    )
    st.subheader("Dataset Information")
    st.write(
        "Dataset source: Twitter and Reddit Sentimental Analysis Dataset from Kaggle. "
        "Original files are preserved in `data/original/`. Cleaned outputs are exported as JSON."
    )
    st.subheader("Methodology")
    st.markdown(
        """
        1. Inspect dataset files, columns, missing values, duplicates, and label mappings.
        2. Clean and standardize labels to positive/negative/neutral.
        3. Export cleaned data to JSON (`twitter_clean.json`, `reddit_clean.json`, `sentiment_dataset.json`).
        4. Preprocess text (cleaning, tokenization, stopword removal with negation preservation, lemmatization).
        5. Train TF-IDF + classifier pipelines (Logistic Regression, Multinomial Naive Bayes, Linear SVM).
        6. Evaluate with Accuracy, Precision, Recall, F1, classification report, and confusion matrix.
        7. Save the best model and serve predictions through Streamlit.
        """
    )


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home / Dashboard", "Sentiment Prediction", "Dataset Explorer", "Model Performance", "About Project"],
    )

    df = None
    data_error = None
    try:
        df = load_dataset()
    except Exception as exc:  # noqa: BLE001 - show friendly error in UI
        data_error = str(exc)

    artifact = None
    model_error = None
    try:
        artifact = load_model_artifact()
    except Exception as exc:  # noqa: BLE001
        model_error = str(exc)

    evaluation = None
    eval_error = None
    try:
        evaluation = load_evaluation()
    except Exception as exc:  # noqa: BLE001
        eval_error = str(exc)

    if data_error:
        st.sidebar.error(f"Dataset error: {data_error}")
    if model_error:
        st.sidebar.error(f"Model error: {model_error}")
    if eval_error:
        st.sidebar.error(f"Evaluation error: {eval_error}")

    if page == "Home / Dashboard":
        render_home(df, evaluation, artifact)
    elif page == "Sentiment Prediction":
        render_prediction(artifact)
    elif page == "Dataset Explorer":
        render_explorer(df)
    elif page == "Model Performance":
        render_performance(evaluation)
    elif page == "About Project":
        render_about()


if __name__ == "__main__":
    main()
