"""IMAP email client for fetching and parsing live emails from Gmail, Outlook, Yahoo, or custom servers."""

from __future__ import annotations

import email
import html
import imaplib
import re
from dataclasses import dataclass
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

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class IMAPConfig:
    """Connection settings for fetching emails over IMAP."""

    host: str
    port: int
    username: str
    password: str
    folder: str = "INBOX"
    unread_only: bool = True
    limit: int = 15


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
    """Format an RFC 2822 email Date header into a concise local-friendly timestamp string."""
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
            # Extract the mailbox name after the delimiter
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


def fetch_emails_imap(
    config: IMAPConfig,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> list[RawEmail]:
    """Fetch recent or unread emails from an IMAP inbox in read-only mode (preserves unread flags)."""
    client = _open_imap_connection(
        config.host,
        config.port,
        config.username,
        config.password,
        imap_cls=imap_cls,
    )
    try:
        # readonly=True ensures reading emails does not mark unread messages as read.
        select_status, _ = client.select(config.folder, readonly=True)
        if select_status != "OK":
            raise RuntimeError(f"Could not open mailbox folder '{config.folder}'.")

        criterion = "UNSEEN" if config.unread_only else "ALL"
        search_status, data = client.search(None, criterion)
        if search_status != "OK" or not data or not data[0]:
            return []

        msg_ids = data[0].split()
        recent_ids = msg_ids[-max(1, config.limit) :]
        recent_ids.reverse()  # Newest first

        emails: list[RawEmail] = []
        for msg_id in recent_ids:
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
        return emails
    finally:
        try:
            client.close()
        except Exception:
            pass
        try:
            client.logout()
        except Exception:
            pass
