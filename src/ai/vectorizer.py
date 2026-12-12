"""Text preprocessing and TF-IDF vectorization utilities for NetAssist AI."""

from __future__ import annotations

import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# Keep networking tokens like 169.254, 802.1q, 0.0.0.0/0, port numbers, and hyphenated terms.
_NOISE_RE = re.compile(r"[^a-z0-9\.\-/_\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Normalize network problem text while preserving IP prefixes, ports, and protocol terms."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = _NOISE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def create_tfidf_vectorizer(
    max_features: int = 3000,
    ngram_range: tuple[int, int] = (1, 2),
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer tuned for short technical networking descriptions."""
    return TfidfVectorizer(
        preprocessor=preprocess_text,
        token_pattern=r"(?u)\b[a-z0-9][a-z0-9\.\-_/]*\b",
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        stop_words="english",
    )


def save_vectorizer(vectorizer: TfidfVectorizer, path: str | Path) -> None:
    """Persist a fitted TF-IDF vectorizer to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, target)


def load_vectorizer(path: str | Path) -> TfidfVectorizer:
    """Load a previously saved TF-IDF vectorizer from disk."""
    return joblib.load(Path(path))
