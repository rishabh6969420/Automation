"""Extractive TF-IDF email summarizer and action-item extractor."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_ACTION_CUE_PATTERN = re.compile(
    r"\b(please|must|need to|required|submit|review|confirm|reply|update|complete|attend|bring|upload|pay|reset|call|sign)\b",
    re.IGNORECASE,
)
_DEADLINE_CUE_PATTERN = re.compile(
    r"\b(today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|by \d|within \d|deadline|due|before|am|pm)\b",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split email body into clean, non-empty sentences."""
    normalized = re.sub(r"[\r\n]+", " ", text or "").strip()
    if not normalized:
        return []
    raw_sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [s.strip() for s in raw_sentences if len(s.strip()) > 3]


def summarize_email(
    subject: str,
    body: str,
    max_sentences: int = 2,
) -> tuple[str, list[str]]:
    """Generate a concise extractive summary and a list of action items from an email.

    Uses TF-IDF sentence importance combined with positional and action/deadline bonuses.
    """
    sentences = split_sentences(body)
    if not sentences:
        fallback = subject.strip() if subject.strip() else "No content available to summarize."
        return fallback, []

    if len(sentences) <= max_sentences:
        summary = " ".join(sentences)
        actions = _extract_action_items(sentences)
        return summary, actions

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(sentences)
        tfidf_scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()
    except ValueError:
        tfidf_scores = np.ones(len(sentences), dtype=float)

    max_tfidf = float(np.max(tfidf_scores)) if np.max(tfidf_scores) > 0 else 1.0
    subject_tokens = set(re.findall(r"[a-z0-9]{3,}", (subject or "").lower()))

    scored_indices: list[tuple[int, float]] = []
    for idx, sentence in enumerate(sentences):
        score = float(tfidf_scores[idx]) / max_tfidf

        # Early sentences in emails usually carry the primary purpose.
        if idx == 0:
            score += 0.25
        elif idx == 1:
            score += 0.10

        # Boost sentences overlapping with subject terms.
        if subject_tokens:
            sent_tokens = set(re.findall(r"[a-z0-9]{3,}", sentence.lower()))
            overlap = len(subject_tokens & sent_tokens)
            score += min(0.3, overlap * 0.08)

        # Boost actionable or deadline-bearing sentences.
        if _ACTION_CUE_PATTERN.search(sentence):
            score += 0.15
        if _DEADLINE_CUE_PATTERN.search(sentence):
            score += 0.15

        scored_indices.append((idx, score))

    top_indices = sorted(
        sorted(scored_indices, key=lambda x: x[1], reverse=True)[:max_sentences],
        key=lambda x: x[0],
    )
    summary = " ".join(sentences[idx] for idx, _ in top_indices)
    actions = _extract_action_items(sentences)
    return summary, actions


def _extract_action_items(sentences: list[str], limit: int = 2) -> list[str]:
    """Extract sentences containing explicit action requests or deadlines."""
    items: list[str] = []
    for sentence in sentences:
        if _ACTION_CUE_PATTERN.search(sentence) or _DEADLINE_CUE_PATTERN.search(sentence):
            items.append(sentence)
            if len(items) >= limit:
                break
    return items
