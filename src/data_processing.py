"""Dataset inspection, cleaning, and JSON export for the Sentiment Analysis project.

This module is intentionally defensive: it inspects actual files/columns/labels
before transforming data, and it never guesses label meanings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ORIGINAL_DIR = DATA_DIR / "original"

# Common schema for the Kaggle "Twitter and Reddit Sentimental Analysis Dataset".
# We still verify columns at runtime before using them.
KNOWN_SCHEMAS = {
    "twitter": {
        "file_candidates": ["Twitter_Data.csv", "twitter_data.csv", "Twitter.csv"],
        "text_candidates": ["clean_text", "text", "tweet", "content"],
        "label_candidates": ["category", "sentiment", "label"],
    },
    "reddit": {
        "file_candidates": ["Reddit_Data.csv", "reddit_data.csv", "Reddit.csv"],
        "text_candidates": ["clean_comment", "clean_text", "text", "comment", "content"],
        "label_candidates": ["category", "sentiment", "label"],
    },
}

# Observed common label mapping for this Kaggle dataset: -1 negative, 0 neutral, 1 positive.
# We only apply it when the labels match this pattern exactly.
NUMERIC_LABEL_MAP = {-1: "negative", 0: "neutral", 1: "positive"}
TEXT_LABEL_MAP = {
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "pos": "positive",
    "neg": "negative",
    "neu": "neutral",
}


class DatasetInspectionError(RuntimeError):
    """Raised when dataset files or schemas cannot be safely interpreted."""


def find_dataset_file(source: str) -> Optional[Path]:
    """Find a dataset file for a source in data/original or project root."""
    source = source.lower()
    schema = KNOWN_SCHEMAS.get(source)
    candidates = schema["file_candidates"] if schema else []
    search_dirs = [ORIGINAL_DIR, PROJECT_ROOT, DATA_DIR]
    for directory in search_dirs:
        if not directory.exists():
            continue
        for name in candidates:
            path = directory / name
            if path.exists():
                return path
        # Fallback: any csv containing the source name.
        for path in directory.glob("*.csv"):
            if source in path.name.lower():
                return path
    return None


def detect_column(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def inspect_dataframe(df: pd.DataFrame, source: str, path: Path) -> Dict:
    info = {
        "source": source,
        "path": str(path),
        "rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "missing_values": {str(c): int(df[c].isna().sum()) for c in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return info


def standardize_sentiment_label(value) -> Optional[str]:
    """Map raw sentiment labels to positive/negative/neutral.

    Returns None when the label cannot be safely mapped.
    """
    if pd.isna(value):
        return None
    # Handle numeric labels like -1,0,1 or "-1","0","1".
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer():
            mapped = NUMERIC_LABEL_MAP.get(int(value))
            return mapped
    text = str(value).strip().lower()
    if text in TEXT_LABEL_MAP:
        return TEXT_LABEL_MAP[text]
    try:
        # Numeric strings.
        num = float(text)
        if num.is_integer():
            return NUMERIC_LABEL_MAP.get(int(num))
    except ValueError:
        pass
    return None


def load_and_standardize(source: str) -> Tuple[pd.DataFrame, Dict]:
    """Load a dataset, inspect it, and return a standardized dataframe + report."""
    path = find_dataset_file(source)
    if path is None:
        raise DatasetInspectionError(
            f"No dataset file found for source '{source}'. "
            f"Place the Kaggle CSV in {ORIGINAL_DIR} or the project root."
        )

    df = pd.read_csv(path)
    report = inspect_dataframe(df, source, path)

    schema = KNOWN_SCHEMAS[source]
    text_col = detect_column(df.columns, schema["text_candidates"])
    label_col = detect_column(df.columns, schema["label_candidates"])
    if not text_col or not label_col:
        raise DatasetInspectionError(
            f"Could not detect text/label columns for {source}. "
            f"Columns found: {report['columns']}"
        )

    report["text_column"] = text_col
    report["label_column"] = label_col
    report["raw_label_counts"] = df[label_col].value_counts(dropna=False).to_dict()

    standardized = df[[text_col, label_col]].copy()
    standardized.columns = ["text", "raw_sentiment"]
    standardized["source"] = source
    standardized["text"] = standardized["text"].astype("string")
    standardized["sentiment"] = standardized["raw_sentiment"].apply(standardize_sentiment_label)

    # Safety check: if any labels are unmapped, stop and require manual inspection.
    unmapped = standardized[standardized["sentiment"].isna() & standardized["raw_sentiment"].notna()]
    report["unmapped_label_count"] = int(len(unmapped))
    report["unmapped_label_values"] = unmapped["raw_sentiment"].value_counts().head(20).to_dict()
    if report["unmapped_label_count"] > 0:
        raise DatasetInspectionError(
            f"Unmapped sentiment labels found in {source} dataset: {report['unmapped_label_values']}. "
            "Inspect labels before mapping."
        )

    # Clean invalid/empty records.
    before = len(standardized)
    standardized["text"] = standardized["text"].fillna("").str.strip()
    standardized = standardized[standardized["text"] != ""]
    standardized = standardized[standardized["sentiment"].isin(["positive", "negative", "neutral"])]
    standardized = standardized.drop_duplicates(subset=["text", "sentiment", "source"])
    report["rows_after_cleaning"] = int(len(standardized))
    report["rows_removed"] = int(before - len(standardized))
    report["sentiment_counts"] = standardized["sentiment"].value_counts().to_dict()

    return standardized[["text", "sentiment", "source"]], report


def export_json_records(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = df.to_dict(orient="records")
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def build_processed_datasets() -> Dict:
    """Process available Twitter/Reddit datasets and write JSON outputs.

    Returns an inspection/processing report. Raises DatasetInspectionError when
    no safely processable dataset is found.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)

    reports = {}
    frames = []
    for source in ["twitter", "reddit"]:
        path = find_dataset_file(source)
        if path is None:
            reports[source] = {"source": source, "found": False}
            continue
        df, report = load_and_standardize(source)
        report["found"] = True
        reports[source] = report
        frames.append(df)
        export_json_records(df, DATA_DIR / f"{source}_clean.json")

    available = [df for df in frames if not df.empty]
    if not available:
        raise DatasetInspectionError(
            "No Twitter/Reddit dataset files were found. "
            "Place the downloaded Kaggle CSV files in data/original/."
        )

    # Combine only compatible standardized schemas.
    combined = pd.concat(available, ignore_index=True)
    combined = combined.drop_duplicates(subset=["text", "sentiment", "source"])
    export_json_records(combined, DATA_DIR / "sentiment_dataset.json")

    reports["combined"] = {
        "rows": int(len(combined)),
        "sentiment_counts": combined["sentiment"].value_counts().to_dict(),
        "source_counts": combined["source"].value_counts().to_dict(),
        "output": str(DATA_DIR / "sentiment_dataset.json"),
    }
    return reports


if __name__ == "__main__":
    try:
        report = build_processed_datasets()
        print(json.dumps(report, indent=2))
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
