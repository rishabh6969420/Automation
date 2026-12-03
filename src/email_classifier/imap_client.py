"""IMAP email client for fetching and parsing live & historical emails over TLS."""

from __future__ import annotations

import email
import html
import imaplib
import re
from dataclasses import dataclass
from datetime import date, timedelta
from email.header import decode_header
from email.message import Message
from email.utils import parsedate_to_datetime
from typing import Any

from .data import RawEmail, clean_text

PROVIDER_PRESETS: dict[str, tuple[str, int]] = {
    "Gmail": ("imap.gmail.com", 993),
    "Outlook / Office 365": ("outlook.office365.com", 993),
    "Yahoo Mail": ("imap.mail.yahoo.com", 993),
    "iCloud Mail": ("imap.mail.me.com", 993),
    "Custom IMAP": ("", 993),
}

_IMAP_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class IMAPConfig:
    """Connection settings for fetching current and historical emails over IMAP."""

    host: str
    port: int
    username: str
    password: str
    folder: str = "INBOX"
    unread_only: bool = False
    limit: int = 25
    status_filter: str | None = None  # "ALL", "UNSEEN", or "SEEN"
    since_date: date | None = None
    before_date: date | None = None
    offset: int = 0


def format_imap_date(value: date) -> str:
    """Format a date as RFC 3501 DD-Mon-YYYY independent of system locale."""
    month_abbr = _IMAP_MONTHS[value.month - 1]
    return f"{value.day:02d}-{month_abbr}-{value.year}"


def build_search_criteria(config: IMAPConfig) -> list[str]:
    """Build RFC 3501 IMAP SEARCH arguments from config filters."""
    status = (config.status_filter or ("UNSEEN" if config.unread_only else "ALL")).upper()
    if status not in ("ALL", "UNSEEN", "SEEN"):
        status = "ALL"

    criteria: list[str] = [status]
    if config.since_date is not None:
        criteria.extend(["SINCE", format_imap_date(config.since_date)])
    if config.before_date is not None:
        # IMAP BEFORE is strictly < date; add 1 day if inclusive end date is desired by callers,
        # or callers pass exclusive upper bound.
        criteria.extend(["BEFORE", format_imap_date(config.before_date)])
    return criteria


def compute_date_bounds(preset: str, reference_date: date | None = None) -> tuple[date | None, date | None]:
    """Return (since_date, before_date) for common UI time-range presets."""
    today = reference_date or date.today()
    if preset == "Last 7 Days":
        return today - timedelta(days=7), None
    if preset == "Last 30 Days":
        return today - timedelta(days=30), None
    if preset == "Last 90 Days":
        return today - timedelta(days=90), None
    if preset == "Older than 30 Days":
        return None, today - timedelta(days=30)
    if preset == "Older than 90 Days":
        return None, today - timedelta(days=90)
    return None, None


def decode_mime_header(raw_value: str | None) -> str:
    """Decode RFC 2047 MIME-encoded email headers (Subject, From) into a clean Unicode string."""
    if not raw_value:
        return ""
    parts: list[str] = []
    for chunk, encoding in decode_header(raw_value):
        if isinstance(chunk, bytes):
            charset = encoding or "utf-8"
            try:
                parts.append(chunk.decode(charset, errors="replace"))
            except LookupError:
                parts.append(chunk.decode("utf-8", errors="replace"))
        else:
            parts.append(chunk)
    return clean_text("".join(parts))


def html_to_text(raw_html: str) -> str:
    """Strip HTML/CSS/scripts and decode HTML entities into readable plain text."""
    if not raw_html:
        return ""
    no_scripts = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    no_tags = _TAG_RE.sub(" ", no_scripts)
    unescaped = html.unescape(no_tags)
    return clean_text(unescaped)


def _decode_part_payload(part: Message) -> str:
    """Decode a single MIME message part payload to text."""
    payload = part.get_payload(decode=True)
    if payload is None:
        raw = part.get_payload()
        return raw if isinstance(raw, str) else ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def extract_email_body(msg: Message) -> str:
    """Extract the best plain-text body from a MIME email message, falling back to stripped HTML."""
    if not msg.is_multipart():
        content_type = msg.get_content_type()
        decoded = _decode_part_payload(msg)
        if content_type == "text/html":
            return html_to_text(decoded)
        return decoded.strip()

    plain_parts: list[str] = []
    html_parts: list[str] = []

    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = str(part.get("Content-Disposition") or "").lower()
        if "attachment" in disposition:
            continue
        ctype = part.get_content_type()
        if ctype == "text/plain":
            text = _decode_part_payload(part).strip()
            if text:
                plain_parts.append(text)
        elif ctype == "text/html":
            text = html_to_text(_decode_part_payload(part))
            if text:
                html_parts.append(text)

    if plain_parts:
        return "\n\n".join(plain_parts)
    if html_parts:
        return "\n\n".join(html_parts)
    return ""


def format_email_date(raw_date: str | None) -> str:
    """Format an RFC 2822 email Date header into a concise timestamp string."""
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return clean_text(raw_date)


def message_to_raw_email(msg: Message) -> RawEmail:
    """Convert a parsed email.message.Message into a RawEmail object."""
    subject = decode_mime_header(msg.get("Subject"))
    sender = decode_mime_header(msg.get("From"))
    received_at = format_email_date(msg.get("Date"))
    body = extract_email_body(msg)
    return RawEmail(
        subject=subject or "(No Subject)",
        body=body,
        sender=sender or "unknown@sender",
        received_at=received_at,
    )


def _open_imap_connection(
    host: str,
    port: int,
    username: str,
    password: str,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> Any:
    """Open and authenticate an IMAP4_SSL connection."""
    if not host.strip():
        raise ValueError("IMAP host cannot be empty.")
    if not username.strip() or not password:
        raise ValueError("Email address and password/app password are required.")

    client = imap_cls(host.strip(), int(port))
    client.login(username.strip(), password)
    return client


def list_imap_folders(
    host: str,
    port: int,
    username: str,
    password: str,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> list[str]:
    """List available mailbox folders for the connected IMAP account."""
    client = _open_imap_connection(host, port, username, password, imap_cls=imap_cls)
    try:
        status, data = client.list()
        if status != "OK" or not data:
            return ["INBOX"]
        folders: list[str] = []
        for item in data:
            line = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
            match = re.search(r'"[^"]*"\s+"?([^"]+)"?$', line.strip())
            if match:
                folders.append(match.group(1).strip('"'))
            else:
                parts = line.rsplit(" ", 1)
                if parts:
                    folders.append(parts[-1].strip('"'))
        return folders or ["INBOX"]
    finally:
        try:
            client.logout()
        except Exception:
            pass


def _select_slice(msg_ids: list[bytes], limit: int, offset: int) -> list[bytes]:
    """Slice newest-first message IDs with pagination offset."""
    if not msg_ids or limit <= 0:
        return []
    total = len(msg_ids)
    end = max(0, total - max(0, offset))
    if end == 0:
        return []
    start = max(0, end - limit)
    selected = msg_ids[start:end]
    selected.reverse()
    return selected


def fetch_emails_with_total(
    config: IMAPConfig,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> tuple[list[RawEmail], int]:
    """Fetch matching emails (including old/read emails) and return (emails, total_matching_count)."""
    client = _open_imap_connection(
        config.host,
        config.port,
        config.username,
        config.password,
        imap_cls=imap_cls,
    )
    try:
        select_status, _ = client.select(config.folder, readonly=True)
        if select_status != "OK":
            raise RuntimeError(f"Could not open mailbox folder '{config.folder}'.")

        criteria = build_search_criteria(config)
        search_status, data = client.search(None, *criteria)
        if search_status != "OK" or not data or not data[0]:
            return [], 0

        msg_ids = data[0].split()
        total_matching = len(msg_ids)
        target_ids = _select_slice(msg_ids, limit=max(1, config.limit), offset=max(0, config.offset))

        emails: list[RawEmail] = []
        # Fetch in chunks of 20 for faster retrieval of old mail batches, with per-ID fallback.
        chunk_size = 20
        for idx in range(0, len(target_ids), chunk_size):
            chunk = target_ids[idx : idx + chunk_size]
            if len(chunk) > 1:
                try:
                    # Request chunk in ascending ID order so server response reverses cleanly to newest-first.
                    ascending_chunk = list(reversed(chunk))
                    id_set = b",".join(ascending_chunk)
                    fetch_status, msg_data = client.fetch(id_set, "(RFC822)")
                    if fetch_status == "OK" and msg_data:
                        parsed_chunk: list[RawEmail] = []
                        for response_part in msg_data:
                            if isinstance(response_part, tuple) and len(response_part) >= 2:
                                parsed_msg = email.message_from_bytes(response_part[1])
                                parsed_chunk.append(message_to_raw_email(parsed_msg))
                        if len(parsed_chunk) == len(chunk):
                            parsed_chunk.reverse()
                            emails.extend(parsed_chunk)
                            continue
                except Exception:
                    pass

            for msg_id in chunk:
                fetch_status, msg_data = client.fetch(msg_id, "(RFC822)")
                if fetch_status != "OK" or not msg_data:
                    continue
                raw_bytes: bytes | None = None
                for response_part in msg_data:
                    if isinstance(response_part, tuple) and len(response_part) >= 2:
                        raw_bytes = response_part[1]
                        break
                if raw_bytes is None:
                    continue
                parsed_msg = email.message_from_bytes(raw_bytes)
                emails.append(message_to_raw_email(parsed_msg))

        return emails, total_matching
    finally:
        try:
            client.close()
        except Exception:
            pass
        try:
            client.logout()
        except Exception:
            pass


def fetch_emails_imap(
    config: IMAPConfig,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> list[RawEmail]:
    """Fetch matching emails from an IMAP inbox in read-only mode (preserves unread flags)."""
    emails, _ = fetch_emails_with_total(config, imap_cls=imap_cls)
    return emails
