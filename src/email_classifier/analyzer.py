"""Unified email analysis orchestrator combining classification, priority, and summary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import pandas as pd

from .data import RawEmail, parse_raw_email
from .model import EmailClassifierModel
from .priority import assign_priority
from .subscriptions import is_otp_or_code_email
from .summarizer import summarize_email


@dataclass(frozen=True)
class EmailAnalysis:
    """Complete AI analysis result for a single email."""

    subject: str
    sender: str
    body: str
    category: str
    confidence: float
    probabilities: dict[str, float]
    priority: str
    priority_score: int
    priority_reasons: list[str]
    summary: str
    action_items: list[str]
    top_keywords: list[str]
    received_at: str = ""
    uid: str = ""
    sender_email: str = ""
    is_subscription: bool = False
    otp_protected: bool = False
    otp_keywords: list[str] | None = None

    def to_flat_dict(self) -> dict[str, object]:
        """Convert to a flat dictionary suitable for tabular display and CSV export."""
        data = asdict(self)
        data["confidence_pct"] = round(self.confidence * 100, 1)
        data["priority_reasons"] = "; ".join(self.priority_reasons)
        data["action_items"] = " | ".join(self.action_items)
        data["top_keywords"] = ", ".join(self.top_keywords)
        data["otp_keywords"] = ", ".join(self.otp_keywords or [])
        return data


class EmailAnalyzer:
    """High-level service for classifying, prioritizing, and summarizing emails."""

    def __init__(self, model: EmailClassifierModel | None = None):
        self.model = model if model is not None else EmailClassifierModel.load_or_train()

    def analyze_email(
        self,
        subject: str,
        body: str,
        sender: str = "",
        received_at: str = "",
        uid: str = "",
        sender_email: str = "",
        is_subscription: bool = False,
    ) -> EmailAnalysis:
        """Analyze a single structured email."""
        prediction = self.model.predict(subject=subject, body=body, sender=sender)
        priority_res = assign_priority(
            category=prediction.category,
            confidence=prediction.confidence,
            subject=subject,
            body=body,
        )
        summary, action_items = summarize_email(subject=subject, body=body)
        otp_protected, otp_keywords = is_otp_or_code_email(subject=subject, body=body)

        return EmailAnalysis(
            subject=subject.strip() or "(No Subject)",
            sender=sender.strip() or "unknown@sender",
            body=body.strip(),
            category=prediction.category,
            confidence=prediction.confidence,
            probabilities=prediction.probabilities,
            priority=priority_res.level,
            priority_score=priority_res.score,
            priority_reasons=priority_res.reasons,
            summary=summary,
            action_items=action_items,
            top_keywords=prediction.top_keywords,
            received_at=received_at.strip(),
            uid=uid,
            sender_email=sender_email.strip().lower(),
            is_subscription=is_subscription,
            otp_protected=otp_protected,
            otp_keywords=otp_keywords,
        )

    def analyze_raw_text(self, raw_text: str) -> EmailAnalysis:
        """Parse raw email text (with optional Subject:/From: headers) and analyze it."""
        parsed = parse_raw_email(raw_text)
        return self.analyze_email(
            subject=parsed.subject,
            body=parsed.body,
            sender=parsed.sender,
        )

    def analyze_batch(self, emails: Iterable[RawEmail]) -> list[EmailAnalysis]:
        """Analyze a sequence of RawEmail objects, sorted by priority score descending."""
        results = [
            self.analyze_email(
                subject=e.subject,
                body=e.body,
                sender=e.sender,
                received_at=e.received_at,
                uid=e.uid,
                sender_email=e.sender_email,
                is_subscription=e.is_subscription,
            )
            for e in emails
        ]
        results.sort(key=lambda r: (r.priority_score, r.confidence), reverse=True)
        return results

    def analyze_dataframe(self, df: pd.DataFrame) -> list[EmailAnalysis]:
        """Analyze emails from a DataFrame containing `subject` and `body` (and optional `sender`)."""
        normalized_cols = {col.lower().strip(): col for col in df.columns}
        body_col = normalized_cols.get("body") or normalized_cols.get("text") or normalized_cols.get("content")
        subject_col = normalized_cols.get("subject") or normalized_cols.get("title")
        sender_col = normalized_cols.get("sender") or normalized_cols.get("from")

        if body_col is None and subject_col is None:
            raise ValueError("CSV must contain at least a 'body' (or 'text') or 'subject' column.")

        emails: list[RawEmail] = []
        for _, row in df.iterrows():
            subj = str(row[subject_col]) if subject_col and pd.notna(row[subject_col]) else ""
            body = str(row[body_col]) if body_col and pd.notna(row[body_col]) else ""
            sender = str(row[sender_col]) if sender_col and pd.notna(row[sender_col]) else ""
            if subj or body:
                emails.append(RawEmail(subject=subj, body=body, sender=sender))
        return self.analyze_batch(emails)
