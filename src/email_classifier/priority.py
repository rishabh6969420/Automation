"""Priority level assignment engine for classified emails."""

from __future__ import annotations

import re
from dataclasses import dataclass

PRIORITY_LEVELS: tuple[str, ...] = ("Critical", "High", "Medium", "Low")

_BASE_CATEGORY_SCORES: dict[str, int] = {
    "Important": 68,
    "Academic": 52,
    "Personal": 32,
    "Spam": 8,
}

_URGENCY_PATTERNS: list[tuple[str, int, str]] = [
    (r"\b(urgent|immediately|asap|critical|emergency|action required)\b", 20, "Urgent action keyword"),
    (r"\b(overdue|past due|shutoff|suspension|disconnection|blocked|unauthorized)\b", 18, "Risk / overdue alert"),
    (r"\b(security alert|password|2fa|verification code|fraud|cve-)\b", 18, "Security / auth signal"),
    (r"\b(today|tonight|within \d+ hours?|eod|end of day|before noon)\b", 14, "Immediate timeframe"),
    (r"\b(tomorrow|deadline|due|expires?|final notice|cutoff)\b", 12, "Time-sensitive deadline"),
    (r"\b(exam|midterm|final|quiz|submission|interview|defense|flight)\b", 10, "Key scheduled milestone"),
    (r"\b(invoice|payment|payroll|tax|contract|offer letter|lease)\b", 10, "Financial / legal matter"),
]


@dataclass(frozen=True)
class PriorityResult:
    """Assigned priority level, numeric score (0-100), and contributing reasons."""

    level: str
    score: int
    reasons: list[str]


def assign_priority(
    category: str,
    confidence: float,
    subject: str,
    body: str,
) -> PriorityResult:
    """Assign a priority level (Critical, High, Medium, Low) based on category and content cues."""
    combined = f"{subject} {body}".lower()
    base_score = _BASE_CATEGORY_SCORES.get(category, 35)
    reasons: list[str] = [f"Category: {category}"]

    # Spam is always Low priority regardless of clickbait urgency words like "URGENT" or "ACT NOW".
    if category == "Spam":
        spam_score = max(5, min(18, int(round(18 - confidence * 10))))
        reasons.append("Spam suppressed to Low priority")
        return PriorityResult(level="Low", score=spam_score, reasons=reasons)

    score = base_score
    for pattern, boost, label in _URGENCY_PATTERNS:
        if re.search(pattern, combined):
            score += boost
            reasons.append(label)

    # Slight confidence adjustment (+0 to +6 when model is very confident).
    if confidence >= 0.75:
        score += 5
    elif confidence < 0.45:
        score -= 5
        reasons.append("Lower classification confidence")

    score = max(0, min(100, int(round(score))))

    if score >= 82:
        level = "Critical"
    elif score >= 62:
        level = "High"
    elif score >= 36:
        level = "Medium"
    else:
        level = "Low"

    return PriorityResult(level=level, score=score, reasons=reasons)
