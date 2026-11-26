"""Reusable text preprocessing utilities for sentiment analysis.

The preprocessing pipeline is designed for social-media text (Twitter/Reddit):
- preserves original text for display
- cleans text for model training
- preserves negations (e.g., "not good") by converting them to tokens
"""

from __future__ import annotations

import html
import re
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


_NEGATION_TOKENS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nobody",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "dont",
    "don't",
    "doesnt",
    "doesn't",
    "didnt",
    "didn't",
    "isnt",
    "isn't",
    "aren't",
    "arent",
    "wasn't",
    "wasnt",
    "weren't",
    "werent",
    "won't",
    "wont",
    "can't",
    "cant",
    "cannot",
    "couldn't",
    "couldnt",
    "shouldn't",
    "shouldnt",
    "wouldn't",
    "wouldnt",
    "haven't",
    "havent",
    "hasn't",
    "hasnt",
    "hadn't",
    "hadnt",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MENTION_HASHTAG_RE = re.compile(r"[@#]\w+")
# Keep letters, numbers, basic sentiment punctuation, and apostrophes/spaces.
# Emojis are kept as unicode characters outside this removal by tokenizing later;
# we avoid aggressively stripping all non-ascii to preserve meaningful signal.
_NON_TEXT_RE = re.compile(r"[^a-zA-Z0-9\s'!?.,:;()\-]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def ensure_nltk_resources() -> None:
    """Download required NLTK resources if they are missing."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def _get_stopwords() -> set[str]:
    ensure_nltk_resources()
    words = set(stopwords.words("english"))
    # Preserve negations because they are critical for sentiment.
    words -= _NEGATION_TOKENS
    return words


_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS: set[str] | None = None


def clean_text(text: str, *, preserve_negations: bool = True) -> str:
    """Clean raw text for model training while preserving sentiment cues."""
    if text is None:
        return ""
    text = str(text)
    text = html.unescape(text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    # Mentions/hashtags often add noise; keep the word part for hashtags.
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"@\w+", " ", text)
    text = _NON_TEXT_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    if preserve_negations:
        # Normalize common contractions/negations to explicit "not" tokens.
        replacements = {
            "can't": "can not",
            "cant": "can not",
            "won't": "will not",
            "wont": "will not",
            "n't": " not",
        }
        for src, tgt in replacements.items():
            text = text.replace(src, tgt)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize_text(text: str) -> List[str]:
    """Tokenize cleaned text using NLTK."""
    ensure_nltk_resources()
    if not text:
        return []
    return word_tokenize(text)


def normalize_tokens(tokens: Iterable[str], *, remove_stopwords: bool = True, lemmatize: bool = True) -> List[str]:
    """Remove stopwords and lemmatize tokens."""
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = _get_stopwords()

    normalized: List[str] = []
    for token in tokens:
        token = token.strip().lower()
        if not token:
            continue
        if remove_stopwords and token in _STOPWORDS and token not in _NEGATION_TOKENS:
            continue
        # Keep short negation/sentiment tokens; drop other single-char noise.
        if len(token) == 1 and token not in {"!", "?"}:
            continue
        if lemmatize:
            token = _LEMMATIZER.lemmatize(token)
        normalized.append(token)
    return normalized


def preprocess_for_model(text: str) -> str:
    """Full preprocessing pipeline returning a cleaned string for vectorization."""
    cleaned = clean_text(text, preserve_negations=True)
    tokens = tokenize_text(cleaned)
    tokens = normalize_tokens(tokens, remove_stopwords=True, lemmatize=True)
    return " ".join(tokens)
