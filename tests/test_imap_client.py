"""Unit tests for the IMAP client, UID search/trash, subscription headers, and MIME parsing."""

from __future__ import annotations

import email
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
    fetch_sender_emails_imap,
    format_imap_date,
    html_to_text,
    list_imap_folders,
    message_to_raw_email,
    move_uids_to_trash,
)


def _build_sample_mime_message(
    subject: str,
    sender: str,
    plain_body: str | None = None,
    html_body: str | None = None,
    attachment_text: str | None = None,
    list_unsubscribe: str | None = None,
    list_unsubscribe_post: str | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["Date"] = "Thu, 03 Dec 2026 14:30:00 +0000"
    if list_unsubscribe:
        msg["List-Unsubscribe"] = list_unsubscribe
    if list_unsubscribe_post:
        msg["List-Unsubscribe-Post"] = list_unsubscribe_post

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
    """In-memory fake IMAP4_SSL server supporting UID search/fetch/copy/store and \\Trash detection."""

    messages_by_uid: dict[bytes, bytes] = {}
    trashed_uids: list[tuple[str, str]] = []
    deleted_uids: list[str] = []
    expunged: bool = False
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
                b'(\\HasNoChildren \\All) "/" "[Gmail]/All Mail"',
                b'(\\HasNoChildren \\Trash) "/" "[Gmail]/Bin"',
            ],
        )

    def select(self, folder: str, readonly: bool = False) -> tuple[str, list[bytes]]:
        _FakeIMAPServer.last_readonly = readonly
        clean = folder.strip('"')
        if clean not in ("INBOX", "[Gmail]/All Mail", "[Gmail]/Bin"):
            return ("NO", [b"Folder not found"])
        return ("OK", [str(len(self.messages_by_uid)).encode()])

    def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
        cmd = command.upper()
        if cmd == "SEARCH":
            criteria = tuple(str(a) for a in args[1:])
            _FakeIMAPServer.last_criteria = criteria
            if len(criteria) >= 2 and criteria[0] == "FROM":
                needle = criteria[1].strip('"').lower()
                matched = [
                    u
                    for u, raw in sorted(self.messages_by_uid.items(), key=lambda kv: int(kv[0]))
                    if needle.encode("utf-8") in raw.lower()
                ]
                return ("OK", [b" ".join(matched)])
            if not self.messages_by_uid:
                return ("OK", [b""])
            uids = b" ".join(sorted(self.messages_by_uid.keys(), key=lambda x: int(x)))
            return ("OK", [uids])

        if cmd == "FETCH":
            uid_spec = args[0]
            uid_bytes = uid_spec if isinstance(uid_spec, bytes) else str(uid_spec).encode("ascii")
            requested = uid_bytes.split(b",")
            response: list[object] = []
            for uid in requested:
                raw = self.messages_by_uid[uid]
                response.append((b"1 (UID " + uid + b" RFC822 {100}", raw))
                response.append(b")")
            return ("OK", response)

        if cmd == "COPY":
            uid_set = str(args[0])
            dest_folder = str(args[1]).strip('"')
            for uid in uid_set.split(","):
                _FakeIMAPServer.trashed_uids.append((uid, dest_folder))
            return ("OK", [b"Copied"])

        if cmd == "STORE":
            uid_set = str(args[0])
            for uid in uid_set.split(","):
                _FakeIMAPServer.deleted_uids.append(uid)
            return ("OK", [b"Stored"])

        return ("NO", [b"Unsupported command"])

    def expunge(self) -> tuple[str, list[bytes]]:
        _FakeIMAPServer.expunged = True
        for uid in list(_FakeIMAPServer.deleted_uids):
            self.messages_by_uid.pop(uid.encode("ascii"), None)
        return ("OK", [b"Expunged"])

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


def test_extract_email_body_and_subscription_headers() -> None:
    raw = _build_sample_mime_message(
        subject="Weekly Digest from Spotify",
        sender="Spotify News <news@spotify.com>",
        plain_body="Check out your weekly mixtape.",
        html_body="<p>Check out your weekly mixtape.</p>",
        attachment_text="ATTACHMENT_SHOULD_NOT_BE_IN_BODY",
        list_unsubscribe="<mailto:unsub@spotify.com>, <https://spotify.com/unsub?id=123>",
        list_unsubscribe_post="List-Unsubscribe=One-Click",
    )

    parsed = email.message_from_bytes(raw)
    body = extract_email_body(parsed)
    assert "Check out your weekly mixtape." in body
    assert "ATTACHMENT_SHOULD_NOT_BE_IN_BODY" not in body

    raw_email = message_to_raw_email(parsed, uid="99")
    assert raw_email.uid == "99"
    assert raw_email.sender_email == "news@spotify.com"
    assert raw_email.sender_name == "Spotify News"
    assert raw_email.is_subscription is True
    assert raw_email.unsubscribe_url == "https://spotify.com/unsub?id=123"
    assert raw_email.unsubscribe_mailto == "unsub@spotify.com"
    assert raw_email.one_click_unsubscribe is True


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
    _FakeIMAPServer.messages_by_uid = {
        b"10": _build_sample_mime_message(
            subject="WIN $10,000 FREE CASH PRIZE NOW!",
            sender="promo@winner-deals.xyz",
            html_body="<p>Click here to claim your free gift card today! Limited offer!</p>",
        ),
        b"20": _build_sample_mime_message(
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
    assert "[Gmail]/Bin" in folders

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
    assert fetched[0].uid == "20"
    assert fetched[1].uid == "10"

    model = EmailClassifierModel()
    model.train()
    analyzer = EmailAnalyzer(model=model)
    analyzed = analyzer.analyze_batch(fetched)
    assert analyzed[0].category == "Important"
    assert analyzed[1].category == "Spam"


def test_fetch_old_emails_pagination_with_offset() -> None:
    _FakeIMAPServer.messages_by_uid = {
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


def test_move_uids_to_trash_and_fetch_sender_emails() -> None:
    _FakeIMAPServer.trashed_uids = []
    _FakeIMAPServer.deleted_uids = []
    _FakeIMAPServer.expunged = False
    _FakeIMAPServer.messages_by_uid = {
        b"101": _build_sample_mime_message(
            subject="Big Sale 50% OFF",
            sender="deals@shopapp.com",
            plain_body="Shop our weekend sale!",
            list_unsubscribe="<https://shopapp.com/unsub>",
        ),
        b"102": _build_sample_mime_message(
            subject="Your ShopApp OTP is 839201",
            sender="deals@shopapp.com",
            plain_body="Use verification code 839201 to sign in.",
        ),
    }

    cfg = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        folder="INBOX",
    )
    sender_mails = fetch_sender_emails_imap(cfg, "deals@shopapp.com", imap_cls=_FakeIMAPServer)
    assert len(sender_mails) == 2

    moved, trash_folder = move_uids_to_trash(cfg, ["101"], imap_cls=_FakeIMAPServer)
    assert moved == 1
    assert trash_folder == "[Gmail]/Bin"
    assert ("101", "[Gmail]/Bin") in _FakeIMAPServer.trashed_uids
    assert _FakeIMAPServer.expunged is True
    assert b"102" in _FakeIMAPServer.messages_by_uid
    assert b"101" not in _FakeIMAPServer.messages_by_uid


def test_move_uids_to_trash_uses_uid_move_when_supported() -> None:
    class _MoveSupportedIMAP(_FakeIMAPServer):
        moved_via_uid_move: list[tuple[str, str]] = []

        def uid(self, command: str, *args: object) -> tuple[str, list[object]]:
            if command.upper() == "MOVE":
                uid_set = str(args[0])
                dest = str(args[1]).strip('"')
                for uid in uid_set.split(","):
                    _MoveSupportedIMAP.moved_via_uid_move.append((uid, dest))
                    self.messages_by_uid.pop(uid.encode("ascii"), None)
                return ("OK", [b"Moved"])
            return super().uid(command, *args)

    _MoveSupportedIMAP.moved_via_uid_move = []
    _MoveSupportedIMAP.messages_by_uid = {
        b"301": _build_sample_mime_message(
            subject="Promo Blast",
            sender="promo@brand.com",
            plain_body="Buy now!",
        )
    }
    cfg = IMAPConfig(
        host="imap.gmail.com",
        port=993,
        username="user@gmail.com",
        password="secret-app-pw",
        folder="INBOX",
    )
    moved, trash_folder = move_uids_to_trash(cfg, ["301"], imap_cls=_MoveSupportedIMAP)
    assert moved == 1
    assert trash_folder == "[Gmail]/Bin"
    assert _MoveSupportedIMAP.moved_via_uid_move == [("301", "[Gmail]/Bin")]
    assert b"301" not in _MoveSupportedIMAP.messages_by_uid


def test_fetch_emails_imap_validates_inputs() -> None:
    bad_cfg = IMAPConfig(
        host="",
        port=993,
        username="user@gmail.com",
        password="secret",
    )
    with pytest.raises(ValueError):
        fetch_emails_imap(bad_cfg, imap_cls=_FakeIMAPServer)
