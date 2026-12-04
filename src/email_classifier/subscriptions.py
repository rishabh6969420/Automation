"""Subscription detection, unsubscribe helpers, OTP/code protection, and auto-trash rules."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests

from .data import RawEmail

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "models" / "auto_trash_rules.json"

_OTP_PATTERNS: list[tuple[str, str]] = [
    (r"\botp\b", "otp"),
    (r"\b(?:one[- ]?time\s+pass(?:word|code)|one[- ]?time\s+pin)\b", "one-time password"),
    (r"\b(?:verification|security|auth(?:entication)?|login|sign[- ]?in|reset|confirmation|access)\s+code\b", "verification/security code"),
    (r"\bpasscode\b", "passcode"),
    (r"\b(?:2fa|mfa|two[- ]?factor)\b", "2FA/MFA"),
    (r"\bpin\s+code\b", "pin code"),
    (r"\bverify\s+your\s+(?:account|email|login|identity|device)\b", "account verification"),
    (r"\bcode\b", "code"),
]


@dataclass(frozen=True)
class SubscriptionGroup:
    """Aggregated view of emails from a subscribed sender or app."""

    sender_email: str
    sender_name: str
    total_count: int
    protected_count: int
    trashable_count: int
    trashable_uids: list[str]
    protected_subjects: list[str]
    sample_subjects: list[str]
    unsubscribe_url: str
    unsubscribe_mailto: str
    one_click_unsubscribe: bool
    is_subscription: bool


@dataclass(frozen=True)
class AutoTrashRule:
    """Persistent rule marking an unsubscribed/blocked sender for automatic trashing."""

    sender_email: str
    sender_name: str
    added_at: str
    unsubscribe_url: str = ""
    status: str = "Active"


def is_otp_or_code_email(subject: str, body: str) -> tuple[bool, list[str]]:
    """Return (True, matched_keywords) when an email contains OTP, code, or verification terms."""
    combined = f"{subject} {body}".lower()
    matched: list[str] = []
    for pattern, label in _OTP_PATTERNS:
        if re.search(pattern, combined):
            if label not in matched:
                matched.append(label)
    return (len(matched) > 0), matched


def group_emails_by_sender(
    emails: Iterable[RawEmail],
    subscriptions_only: bool = True,
) -> list[SubscriptionGroup]:
    """Group fetched emails by sender address with OTP-protection and unsubscribe metadata."""
    buckets: dict[str, list[RawEmail]] = {}
    for mail in emails:
        if subscriptions_only and not mail.is_subscription:
            continue
        addr = (mail.sender_email or mail.sender).strip().lower()
        if not addr:
            continue
        buckets.setdefault(addr, []).append(mail)

    groups: list[SubscriptionGroup] = []
    for addr, items in buckets.items():
        sender_name = next((m.sender_name for m in items if m.sender_name), addr)
        unsub_url = next((m.unsubscribe_url for m in items if m.unsubscribe_url), "")
        unsub_mailto = next((m.unsubscribe_mailto for m in items if m.unsubscribe_mailto), "")
        one_click = any(m.one_click_unsubscribe for m in items)
        is_sub = any(m.is_subscription for m in items)

        trashable_uids: list[str] = []
        protected_subjects: list[str] = []
        for m in items:
            protected, _ = is_otp_or_code_email(m.subject, m.body)
            if protected:
                protected_subjects.append(m.subject)
            elif m.uid:
                trashable_uids.append(m.uid)

        non_otp_count = len(items) - len(protected_subjects)
        sample_subjects = [m.subject for m in items[:3]]

        groups.append(
            SubscriptionGroup(
                sender_email=addr,
                sender_name=sender_name,
                total_count=len(items),
                protected_count=len(protected_subjects),
                trashable_count=non_otp_count,
                trashable_uids=trashable_uids,
                protected_subjects=protected_subjects,
                sample_subjects=sample_subjects,
                unsubscribe_url=unsub_url,
                unsubscribe_mailto=unsub_mailto,
                one_click_unsubscribe=one_click,
                is_subscription=is_sub,
            )
        )

    groups.sort(key=lambda g: (g.trashable_count, g.total_count), reverse=True)
    return groups


def attempt_one_click_unsubscribe(url: str, timeout: int = 10) -> tuple[bool, str]:
    """Send an RFC 8058 one-click POST unsubscribe request to an HTTPS List-Unsubscribe URL."""
    clean_url = url.strip()
    if not clean_url.lower().startswith("https://"):
        return False, "One-click POST requires an HTTPS List-Unsubscribe URL."
    try:
        resp = requests.post(
            clean_url,
            data={"List-Unsubscribe": "One-Click"},
            timeout=timeout,
            allow_redirects=True,
        )
        if 200 <= resp.status_code < 400:
            return True, f"One-click unsubscribe accepted (HTTP {resp.status_code})."
        return False, f"Server returned HTTP {resp.status_code}; use the Unsubscribe link to confirm manually."
    except Exception as exc:
        return False, f"Could not reach unsubscribe endpoint ({exc}); use the Unsubscribe link directly."


def partition_emails_for_auto_trash(
    emails: Iterable[RawEmail],
    blocked_senders: set[str],
) -> tuple[list[RawEmail], list[tuple[RawEmail, list[str]]], list[RawEmail]]:
    """Split emails into (to_trash, protected_otp_from_blocked, normal_keep)."""
    normalized_blocked = {s.strip().lower() for s in blocked_senders if s.strip()}
    to_trash: list[RawEmail] = []
    protected_from_blocked: list[tuple[RawEmail, list[str]]] = []
    normal_keep: list[RawEmail] = []

    for mail in emails:
        addr = (mail.sender_email or mail.sender).strip().lower()
        if addr in normalized_blocked:
            is_protected, matched = is_otp_or_code_email(mail.subject, mail.body)
            if is_protected:
                protected_from_blocked.append((mail, matched))
            else:
                to_trash.append(mail)
        else:
            normal_keep.append(mail)

    return to_trash, protected_from_blocked, normal_keep


class AutoTrashRuleStore:
    """JSON-backed persistence for unsubscribed/auto-trash sender rules."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else DEFAULT_RULES_PATH

    def _read_raw(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_raw(self, data: dict[str, dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_rules(self) -> list[AutoTrashRule]:
        """Return all active auto-trash rules sorted by sender address."""
        raw = self._read_raw()
        rules = [
            AutoTrashRule(
                sender_email=key,
                sender_name=item.get("sender_name", key),
                added_at=item.get("added_at", ""),
                unsubscribe_url=item.get("unsubscribe_url", ""),
                status=item.get("status", "Active"),
            )
            for key, item in raw.items()
        ]
        rules.sort(key=lambda r: r.added_at, reverse=True)
        return rules

    def blocked_senders(self) -> set[str]:
        """Return the set of normalized sender email addresses to auto-trash (excluding OTP/code)."""
        return {r.sender_email.lower() for r in self.list_rules()}

    def add_rule(
        self,
        sender_email: str,
        sender_name: str = "",
        unsubscribe_url: str = "",
        status: str = "Active (Non-OTP → Trash)",
    ) -> AutoTrashRule:
        """Add or update an auto-trash rule for a sender email address."""
        normalized = sender_email.strip().lower()
        if not normalized:
            raise ValueError("Sender email cannot be empty.")
        raw = self._read_raw()
        rule = AutoTrashRule(
            sender_email=normalized,
            sender_name=sender_name.strip() or normalized,
            added_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            unsubscribe_url=unsubscribe_url.strip(),
            status=status,
        )
        raw[normalized] = asdict(rule)
        self._write_raw(raw)
        return rule

    def remove_rule(self, sender_email: str) -> bool:
        """Remove an auto-trash rule for a sender email address."""
        normalized = sender_email.strip().lower()
        raw = self._read_raw()
        if normalized in raw:
            del raw[normalized]
            self._write_raw(raw)
            return True
        return False
