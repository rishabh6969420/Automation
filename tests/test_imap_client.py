"""Unit tests for the IMAP client, old-email date/status filters, pagination, and MIME parsing."""

from __future__ import annotations

import sys
from datetime import date
from email.message import EmailMessage
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier import EmailAnalyzer, EmailClassifierModel  # noqa: E402
from email_classifier.imap_client import (  # noqa: E402
    IMAPConfig,
    build_search_criteria,
    compute_date_bounds,
    decode_mime_header,
    extract_email_body,
    fetch_emails_imap,
    fetch_emails_with_total,
    format_imap_date,
    html_to_text,
    list_imap_folders,
    message_to_raw_email,
)


def _build_sample_mime_message(
    subject: str,
    sender: str,
    plain_body: str | None = None,
    html_body: str | None = None,
    attachment_text: str | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["Date"] = "Thu, 03 Dec 2026 14:30:00 +0000"

    if plain_body is not None and html_body is not None:
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")
    elif html_body is not None:
        msg.add_alternative(html_body, subtype="html")
    else:
        msg.set_content(plain_body or "")

    if attachment_text is not None:
        msg.add_attachment(
            attachment_text.encode("utf-8"),
            maintype="text",
            subtype="plain",
            filename="notes.txt",
        )
    return msg.as_bytes()


class _FakeIMAPServer:
    """In-memory fake IMAP4_SSL server supporting chunked fetch and search criteria."""

    messages_by_id: dict[bytes, bytes] = {}
    last_readonly: bool | None = None
    last_criteria: tuple[str, ...] | None = None

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.logged_in = False
        self.closed = False
        self.logged_out = False

    def login(self, user: str, password: str) -> tuple[str, list[bytes]]:
        if password != "secret-app-pw":
            raise RuntimeError("Invalid credentials")
        self.logged_in = True
        return ("OK", [b"Logged in"])

    def list(self) -> tuple[str, list[bytes]]:
        return (
            "OK",
            [
                b'(\\HasNoChildren) "/" "INBOX"',
                b'(\\HasNoChildren) "/" "[Gmail]/All Mail"',
            ],
        )

    def select(self, folder: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        _FakeIMAPServer.last_readonly = readonly
        if folder not in ("INBOX", "[Gmail]/All Mail"):
            return ("NO", [b"Folder not found"])
        return ("OK", [str(len(self.messages_by_id)).encode()])

    def search(self, charset: str | None, *criteria: str) -> tuple[str, list[bytes]]:
        _FakeIMAPServer.last_criteria = criteria
        if not self.messages_by_id:
            return ("OK", [b""])
        ids = b" ".join(sorted(self.messages_by_id.keys(), key=lambda x: int(x)))
        return ("OK", [ids])

    def fetch(self, msg_id_spec: bytes, parts: str) -> tuple[str, list[tuple[bytes, bytes] | bytes]]:
        requested = msg_id_spec.split(b",")
        response: list[tuple[bytes, bytes] | bytes] = []
        for mid in requested:
            raw = self.messages_by_id[mid]
            response.append((mid + b" (RFC822)", raw))
            response.append(b")")
        return ("OK", response)

    def close(self) -> tuple[str, list[bytes]]:
        self.closed = True
        return ("OK", [b"Closed"])

    def logout(self) -> tuple[str, list[bytes]]:
        self.logged_out = True
        return ("BYE", [b"Logged out"])


def test_decode_mime_header_and_html_to_text() -> None:
    encoded = "=?UTF-8?B?V2VsY29tZSDwn5On?="
    assert "Welcome" in decode_mime_header(encoded)

    cleaned = html_to_text(
        "<html><head><style>body{color:red}</style></head>"
        "<body><h1>Invoice Overdue</h1><p>Pay &amp; confirm today.</p></body></html>"
    )
    assert "Invoice Overdue" in cleaned
    assert "Pay & confirm today." in cleaned
    assert "color:red" not in cleaned


def test_extract_email_body_prefers_plain_and_ignores_attachments() -> None:
    raw = _build_sample_mime_message(
        subject="CS 401 Assignment Update",
        sender="prof@university.edu",
        plain_body="Submit Homework 4 on Canvas by Friday.",
        html_body="<p>Submit Homework 4 on Canvas by Friday.</p>",
        attachment_text="ATTACHMENT_SHOULD_NOT_BE_IN_BODY",
    )
    import email

    parsed = email.message_from_bytes(raw)
    body = extract_email_body(parsed)
    assert "Submit Homework 4 on Canvas by Friday." in body
    assert "ATTACHMENT_SHOULD_NOT_BE_IN_BODY" not in body

    raw_email = message_to_raw_email(parsed)
    assert raw_email.subject == "CS 401 Assignment Update"
    assert raw_email.sender == "prof@university.edu"
    assert raw_email.received_at == "2026-12-03 14:30"


def test_search_criteria_and_date_bounds() -> None:
    assert format_imap_date(date(2026, 11, 4)) == "04-Nov-2026"

    since_7, before_7 = compute_date_bounds("Last 7 Days", reference_date=date(2026, 12, 4))
    assert since_7 == date(2026, 11, 27)
    assert before_7 is None

    since_old, before_old = compute_date_bounds("Older than 30 Days", reference_date=date(2026, 12, 4))
    assert since_old is None
    assert before_old == date(2026, 11, 4)

    cfg = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="u@gmail.com",
        password="p",
        status_filter="SEEN",
        since_date=date(2026, 10, 1),
        before_date=date(2026, 11, 1),
    )
    assert build_search_criteria(cfg) == ["SEEN", "SINCE", "01-Oct-2026", "BEFORE", "01-Nov-2026"]


def test_fetch_emails_imap_readonly_and_classification() -> None:
    _FakeIMAPServer.messages_by_id = {
        b"1": _build_sample_mime_message(
            subject="WIN $10,000 FREE CASH PRIZE NOW!",
            sender="promo@winner-deals.xyz",
            html_body="<p>Click here to claim your free gift card today! Limited offer!</p>",
        ),
        b"2": _build_sample_mime_message(
            subject="Security Alert: Unauthorized sign-in blocked",
            sender="security@accounts.google.com",
            plain_body="Reset your password immediately and review active sessions.",
        ),
    }

    folders = list_imap_folders(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        imap_cls=_FakeIMAPServer,
    )
    assert "INBOX" in folders
    assert "[Gmail]/All Mail" in folders

    config = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        folder="INBOX",
        unread_only=True,
        limit=10,
    )
    fetched = fetch_emails_imap(config, imap_cls=_FakeIMAPServer)
    assert _FakeIMAPServer.last_readonly is True
    assert _FakeIMAPServer.last_criteria == ("UNSEEN",)
    assert len(fetched) == 2
    assert fetched[0].subject.startswith("Security Alert")
    assert fetched[1].subject.startswith("WIN $10,000")

    model = EmailClassifierModel()
    model.train()
    analyzer = EmailAnalyzer(model=model)
    analyzed = analyzer.analyze_batch(fetched)
    assert analyzed[0].category == "Important"
    assert analyzed[0].priority in ("Critical", "High")
    assert analyzed[1].category == "Spam"
    assert analyzed[1].priority == "Low"


def test_fetch_old_emails_pagination_with_offset() -> None:
    _FakeIMAPServer.messages_by_id = {
        str(i).encode(): _build_sample_mime_message(
            subject=f"Old Email #{i}",
            sender="friend@gmail.com",
            plain_body=f"Dinner plans message number {i}",
        )
        for i in range(1, 6)
    }

    page1_cfg = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        folder="[Gmail]/All Mail",
        status_filter="ALL",
        limit=2,
        offset=0,
    )
    page1, total = fetch_emails_with_total(page1_cfg, imap_cls=_FakeIMAPServer)
    assert _FakeIMAPServer.last_criteria == ("ALL",)
    assert total == 5
    assert [e.subject for e in page1] == ["Old Email #5", "Old Email #4"]

    page2_cfg = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        folder="[Gmail]/All Mail",
        status_filter="ALL",
        limit=2,
        offset=2,
    )
    page2, total2 = fetch_emails_with_total(page2_cfg, imap_cls=_FakeIMAPServer)
    assert total2 == 5
    assert [e.subject for e in page2] == ["Old Email #3", "Old Email #2"]


def test_fetch_emails_imap_validates_inputs() -> None:
    bad_cfg = IMAPConfig(
        host="",
        port=993,
        username="user@gmail.com",
        password="secret",
    )
    with pytest.raises(ValueError):
        fetch_emails_imap(bad_cfg, imap_cls=_FakeIMAPServer)
