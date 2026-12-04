"""IMAP email client for fetching, parsing subscriptions, and trashing non-OTP emails over TLS."""

from __future__ import annotations

import email
import html
import imaplib
import re
from dataclasses import dataclass
from datetime import date, timedelta
from email.header import decode_header
from email.message import Message
from email.utils import parseaddr, parsedate_to_datetime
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
_ANGLE_URL_RE = re.compile(r"<([^>]+)>")
_HTML_UNSUB_LINK_RE = re.compile(
    r"""href\s*=\s*["'](https?://[^"']*?(?:unsub|opt[-_]?out|preferences|manage[-_]?sub)[^"']*)["']""",
    re.IGNORECASE,
)
_TEXT_UNSUB_URL_RE = re.compile(
    r"(https?://\S*(?:unsub|opt[-_]?out|preferences)\S*)",
    re.IGNORECASE,
)
_BODY_SUB_CUE_RE = re.compile(
    r"\b(unsubscribe|opt out|manage your preferences|email preferences|subscription preferences)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IMAPConfig:
    """Connection settings for fetching and managing emails over IMAP."""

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


def _quote_mailbox(folder: str) -> str:
    """Quote IMAP mailbox names containing spaces or special characters."""
    cleaned = folder.strip()
    if not cleaned:
        return "INBOX"
    if cleaned.startswith('"') and cleaned.endswith('"'):
        return cleaned
    if any(ch in cleaned for ch in (" ", "[", "]", "&", "(", ")")):
        escaped = cleaned.replace('"', '\\"')
        return f'"{escaped}"'
    return cleaned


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


def _extract_bodies(msg: Message) -> tuple[str, str]:
    """Return (plain_text_body, raw_html_body) from a MIME email message."""
    if not msg.is_multipart():
        content_type = msg.get_content_type()
        decoded = _decode_part_payload(msg)
        if content_type == "text/html":
            return html_to_text(decoded), decoded
        return decoded.strip(), ""

    plain_parts: list[str] = []
    html_text_parts: list[str] = []
    raw_html_parts: list[str] = []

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
            raw_html = _decode_part_payload(part)
            raw_html_parts.append(raw_html)
            text = html_to_text(raw_html)
            if text:
                html_text_parts.append(text)

    combined_html = "\n".join(raw_html_parts)
    if plain_parts:
        return "\n\n".join(plain_parts), combined_html
    if html_text_parts:
        return "\n\n".join(html_text_parts), combined_html
    return "", combined_html


def extract_email_body(msg: Message) -> str:
    """Extract the best plain-text body from a MIME email message, falling back to stripped HTML."""
    plain, _ = _extract_bodies(msg)
    return plain


def format_email_date(raw_date: str | None) -> str:
    """Format an RFC 2822 email Date header into a concise timestamp string."""
    if not raw_date:
        return ""
    try:
        dt = parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return clean_text(raw_date)


def extract_subscription_metadata(
    msg: Message,
    plain_body: str,
    raw_html: str,
) -> tuple[bool, str, str, bool]:
    """Detect if an email is from a subscription/app mailing list and extract unsubscribe targets."""
    list_unsub = decode_mime_header(msg.get("List-Unsubscribe"))
    list_unsub_post = decode_mime_header(msg.get("List-Unsubscribe-Post"))
    list_id = decode_mime_header(msg.get("List-Id"))
    precedence = decode_mime_header(msg.get("Precedence")).lower()

    unsub_url = ""
    unsub_mailto = ""

    if list_unsub:
        targets = _ANGLE_URL_RE.findall(list_unsub)
        if not targets:
            targets = [t.strip() for t in list_unsub.split(",")]
        for target in targets:
            lower = target.strip().lower()
            if lower.startswith(("http://", "https://")) and not unsub_url:
                unsub_url = target.strip()
            elif lower.startswith("mailto:") and not unsub_mailto:
                unsub_mailto = target.strip()[7:].split("?")[0].strip()

    if not unsub_url and raw_html:
        match = _HTML_UNSUB_LINK_RE.search(raw_html)
        if match:
            unsub_url = html.unescape(match.group(1)).strip()

    if not unsub_url and plain_body:
        match = _TEXT_UNSUB_URL_RE.search(plain_body)
        if match:
            unsub_url = match.group(1).rstrip(").,>").strip()

    one_click = bool(
        unsub_url.lower().startswith("https://")
        and "one-click" in list_unsub_post.lower()
    )
    has_body_cue = bool(_BODY_SUB_CUE_RE.search(plain_body or ""))
    is_subscription = bool(
        list_unsub
        or list_id
        or precedence in ("bulk", "list")
        or unsub_url
        or has_body_cue
    )
    return is_subscription, unsub_url, unsub_mailto, one_click


def message_to_raw_email(msg: Message, uid: str = "") -> RawEmail:
    """Convert a parsed email.message.Message into a RawEmail object with subscription metadata."""
    subject = decode_mime_header(msg.get("Subject"))
    sender = decode_mime_header(msg.get("From"))
    parsed_name, parsed_addr = parseaddr(sender)
    sender_email = (parsed_addr or sender).strip().lower()
    sender_name = parsed_name.strip() or sender_email or "Unknown Sender"
    received_at = format_email_date(msg.get("Date"))

    body, raw_html = _extract_bodies(msg)
    is_sub, unsub_url, unsub_mailto, one_click = extract_subscription_metadata(
        msg, plain_body=body, raw_html=raw_html
    )
    return RawEmail(
        subject=subject or "(No Subject)",
        body=body,
        sender=sender or "unknown@sender",
        received_at=received_at,
        uid=uid,
        sender_email=sender_email,
        sender_name=sender_name,
        is_subscription=is_sub,
        unsubscribe_url=unsub_url,
        unsubscribe_mailto=unsub_mailto,
        one_click_unsubscribe=one_click,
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


def _parse_list_line(line: str) -> tuple[str, str]:
    """Parse an IMAP LIST line into (flags_str, folder_name)."""
    flags_match = re.match(r"^\(([^)]*)\)\s+", line.strip())
    flags = flags_match.group(1) if flags_match else ""
    name_match = re.search(r'"[^"]*"\s+"?([^"]+)"?$', line.strip())
    if name_match:
        return flags, name_match.group(1).strip('"')
    parts = line.rsplit(" ", 1)
    return flags, parts[-1].strip('"') if parts else "INBOX"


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
            _, folder_name = _parse_list_line(line)
            if folder_name:
                folders.append(folder_name)
        return folders or ["INBOX"]
    finally:
        try:
            client.logout()
        except Exception:
            pass


def detect_trash_folder(client: Any) -> str:
    """Detect the server's Trash/Bin folder via IMAP \\Trash flag or standard names."""
    status, data = client.list()
    candidates: list[str] = []
    if status == "OK" and data:
        for item in data:
            line = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
            flags, folder_name = _parse_list_line(line)
            if re.search(r"\\Trash\b", flags, re.IGNORECASE):
                return folder_name
            candidates.append(folder_name)

    for preferred in ("[Gmail]/Bin", "[Gmail]/Trash", "Trash", "Deleted Items", "Deleted", "Bin"):
        for existing in candidates:
            if existing.lower() == preferred.lower():
                return existing
    return "[Gmail]/Trash"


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


def _extract_uid_from_header(meta_bytes: bytes, fallback_uid: str) -> str:
    """Extract UID number from an IMAP FETCH response header like b'12 (UID 4501 RFC822 {123}'."""
    match = re.search(rb"\bUID\s+(\d+)\b", meta_bytes, re.IGNORECASE)
    if match:
        return match.group(1).decode("ascii")
    return fallback_uid


def fetch_emails_with_total(
    config: IMAPConfig,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> tuple[list[RawEmail], int]:
    """Fetch matching emails by UID in read-only mode and return (emails, total_matching_count)."""
    client = _open_imap_connection(
        config.host,
        config.port,
        config.username,
        config.password,
        imap_cls=imap_cls,
    )
    try:
        select_status, _ = client.select(_quote_mailbox(config.folder), readonly=True)
        if select_status != "OK":
            raise RuntimeError(f"Could not open mailbox folder '{config.folder}'.")

        criteria = build_search_criteria(config)
        search_status, data = client.uid("SEARCH", None, *criteria)
        if search_status != "OK" or not data or not data[0]:
            return [], 0

        msg_uids = data[0].split()
        total_matching = len(msg_uids)
        target_uids = _select_slice(msg_uids, limit=max(1, config.limit), offset=max(0, config.offset))

        emails: list[RawEmail] = []
        chunk_size = 20
        for idx in range(0, len(target_uids), chunk_size):
            chunk = target_uids[idx : idx + chunk_size]
            if len(chunk) > 1:
                try:
                    ascending_chunk = list(reversed(chunk))
                    uid_set = b",".join(ascending_chunk)
                    fetch_status, msg_data = client.uid("FETCH", uid_set, "(UID RFC822)")
                    if fetch_status == "OK" and msg_data:
                        parsed_chunk: list[RawEmail] = []
                        chunk_pos = 0
                        for response_part in msg_data:
                            if isinstance(response_part, tuple) and len(response_part) >= 2:
                                fallback = (
                                    ascending_chunk[chunk_pos].decode("ascii")
                                    if chunk_pos < len(ascending_chunk)
                                    else ""
                                )
                                uid_str = _extract_uid_from_header(response_part[0], fallback)
                                parsed_msg = email.message_from_bytes(response_part[1])
                                parsed_chunk.append(message_to_raw_email(parsed_msg, uid=uid_str))
                                chunk_pos += 1
                        if len(parsed_chunk) == len(chunk):
                            parsed_chunk.reverse()
                            emails.extend(parsed_chunk)
                            continue
                except Exception:
                    pass

            for msg_uid in chunk:
                uid_ascii = msg_uid.decode("ascii")
                fetch_status, msg_data = client.uid("FETCH", msg_uid, "(UID RFC822)")
                if fetch_status != "OK" or not msg_data:
                    continue
                raw_bytes: bytes | None = None
                resolved_uid = uid_ascii
                for response_part in msg_data:
                    if isinstance(response_part, tuple) and len(response_part) >= 2:
                        resolved_uid = _extract_uid_from_header(response_part[0], uid_ascii)
                        raw_bytes = response_part[1]
                        break
                if raw_bytes is None:
                    continue
                parsed_msg = email.message_from_bytes(raw_bytes)
                emails.append(message_to_raw_email(parsed_msg, uid=resolved_uid))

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


def fetch_sender_emails_imap(
    config: IMAPConfig,
    sender_email: str,
    max_scan: int = 500,
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> list[RawEmail]:
    """Search and fetch all emails from a specific sender address in config.folder (read-only)."""
    target_sender = sender_email.strip().lower()
    if not target_sender:
        return []

    client = _open_imap_connection(
        config.host,
        config.port,
        config.username,
        config.password,
        imap_cls=imap_cls,
    )
    try:
        select_status, _ = client.select(_quote_mailbox(config.folder), readonly=True)
        if select_status != "OK":
            raise RuntimeError(f"Could not open mailbox folder '{config.folder}'.")

        escaped = target_sender.replace('"', "")
        search_status, data = client.uid("SEARCH", None, "FROM", f'"{escaped}"')
        if search_status != "OK" or not data or not data[0]:
            return []

        msg_uids = data[0].split()[-max(1, max_scan) :]
        emails: list[RawEmail] = []
        chunk_size = 20
        for idx in range(0, len(msg_uids), chunk_size):
            chunk = msg_uids[idx : idx + chunk_size]
            if len(chunk) > 1:
                try:
                    uid_set = b",".join(chunk)
                    fetch_status, msg_data = client.uid("FETCH", uid_set, "(UID RFC822)")
                    if fetch_status == "OK" and msg_data:
                        parsed_chunk: list[RawEmail] = []
                        chunk_pos = 0
                        for response_part in msg_data:
                            if isinstance(response_part, tuple) and len(response_part) >= 2:
                                fallback = (
                                    chunk[chunk_pos].decode("ascii") if chunk_pos < len(chunk) else ""
                                )
                                uid_str = _extract_uid_from_header(response_part[0], fallback)
                                parsed_msg = email.message_from_bytes(response_part[1])
                                parsed_chunk.append(message_to_raw_email(parsed_msg, uid=uid_str))
                                chunk_pos += 1
                        if len(parsed_chunk) == len(chunk):
                            emails.extend(parsed_chunk)
                            continue
                except Exception:
                    pass

            for msg_uid in chunk:
                uid_ascii = msg_uid.decode("ascii")
                fetch_status, msg_data = client.uid("FETCH", msg_uid, "(UID RFC822)")
                if fetch_status != "OK" or not msg_data:
                    continue
                for response_part in msg_data:
                    if isinstance(response_part, tuple) and len(response_part) >= 2:
                        uid_str = _extract_uid_from_header(response_part[0], uid_ascii)
                        parsed_msg = email.message_from_bytes(response_part[1])
                        emails.append(message_to_raw_email(parsed_msg, uid=uid_str))
                        break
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


def move_uids_to_trash(
    config: IMAPConfig,
    uids: list[str],
    imap_cls: Any = imaplib.IMAP4_SSL,
) -> tuple[int, str]:
    """Move specified IMAP message UIDs from config.folder into the account's Trash/Bin folder."""
    clean_uids = [str(u).strip() for u in uids if str(u).strip().isdigit()]
    if not clean_uids:
        return 0, ""

    client = _open_imap_connection(
        config.host,
        config.port,
        config.username,
        config.password,
        imap_cls=imap_cls,
    )
    try:
        trash_folder = detect_trash_folder(client)
        select_status, _ = client.select(_quote_mailbox(config.folder), readonly=False)
        if select_status != "OK":
            raise RuntimeError(f"Could not open '{config.folder}' in read-write mode.")

        # Skip COPY/MOVE if already in Trash; just delete if user is running from Trash.
        already_in_trash = config.folder.strip().lower() == trash_folder.strip().lower()
        uid_set = ",".join(clean_uids)

        if not already_in_trash:
            moved_via_move = False
            try:
                move_status, _ = client.uid("MOVE", uid_set, _quote_mailbox(trash_folder))
                if move_status == "OK":
                    moved_via_move = True
            except Exception:
                moved_via_move = False

            if not moved_via_move:
                copy_status, _ = client.uid("COPY", uid_set, _quote_mailbox(trash_folder))
                if copy_status != "OK":
                    raise RuntimeError(f"Failed to move or copy messages to '{trash_folder}'.")
                store_status, _ = client.uid("STORE", uid_set, "+FLAGS.SILENT", r"(\Deleted)")
                if store_status != "OK":
                    raise RuntimeError("Failed to mark moved messages for deletion.")
                client.expunge()
        else:
            store_status, _ = client.uid("STORE", uid_set, "+FLAGS.SILENT", r"(\Deleted)")
            if store_status != "OK":
                raise RuntimeError("Failed to mark messages for deletion.")
            client.expunge()

        return len(clean_uids), trash_folder
    finally:
        try:
            client.close()
        except Exception:
            pass
        try:
            client.logout()
        except Exception:
            pass
