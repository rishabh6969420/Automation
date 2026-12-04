"""Unit tests for OTP/code protection, subscription grouping, and auto-trash rules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier.data import RawEmail  # noqa: E402
from email_classifier.subscriptions import (  # noqa: E402
    AutoTrashRuleStore,
    group_emails_by_sender,
    is_otp_or_code_email,
    partition_emails_for_auto_trash,
)


def test_is_otp_or_code_email_protection() -> None:
    protected_cases = [
        ("Your OTP for login", "Enter 492810 to continue."),
        ("Verification code inside", "Your one-time password expires in 5 minutes."),
        ("Account login", "Use passcode 9941 to verify your account."),
        ("2FA Alert", "Your security code is 112233."),
        ("Confirm email", "Please enter code 774120 on the screen."),
    ]
    for subj, body in protected_cases:
        flag, matches = is_otp_or_code_email(subj, body)
        assert flag is True
        assert len(matches) >= 1

    normal_promo = ("50% Off Weekend Sale!", "Shop new sneakers and free shipping today.")
    flag, matches = is_otp_or_code_email(*normal_promo)
    assert flag is False
    assert matches == []


def test_group_emails_by_sender_and_partition_auto_trash() -> None:
    emails = [
        RawEmail(
            subject="Weekly Newsletter #42",
            body="Top tech news this week.",
            sender="News <news@app.io>",
            sender_email="news@app.io",
            sender_name="News",
            uid="1",
            is_subscription=True,
            unsubscribe_url="https://app.io/unsub",
            one_click_unsubscribe=True,
        ),
        RawEmail(
            subject="Your login OTP is 918273",
            body="Do not share this one-time code with anyone.",
            sender="News <news@app.io>",
            sender_email="news@app.io",
            sender_name="News",
            uid="2",
            is_subscription=True,
        ),
        RawEmail(
            subject="Lunch tomorrow?",
            body="Want to grab tacos at noon?",
            sender="friend@gmail.com",
            sender_email="friend@gmail.com",
            sender_name="Friend",
            uid="3",
            is_subscription=False,
        ),
    ]

    groups = group_emails_by_sender(emails, subscriptions_only=True)
    assert len(groups) == 1
    grp = groups[0]
    assert grp.sender_email == "news@app.io"
    assert grp.total_count == 2
    assert grp.protected_count == 1
    assert grp.trashable_count == 1
    assert grp.trashable_uids == ["1"]
    assert grp.one_click_unsubscribe is True

    to_trash, protected_otp, normal_keep = partition_emails_for_auto_trash(
        emails, blocked_senders={"news@app.io"}
    )
    assert [m.uid for m in to_trash] == ["1"]
    assert [m.uid for m, _ in protected_otp] == ["2"]
    assert [m.uid for m in normal_keep] == ["3"]


def test_auto_trash_rule_store_persistence(tmp_path: Path) -> None:
    store = AutoTrashRuleStore(path=tmp_path / "rules.json")
    assert store.list_rules() == []

    store.add_rule("Promo@Shop.com", sender_name="Shop App", unsubscribe_url="https://shop.com/unsub")
    assert "promo@shop.com" in store.blocked_senders()
    rules = store.list_rules()
    assert len(rules) == 1
    assert rules[0].sender_email == "promo@shop.com"

    assert store.remove_rule("promo@shop.com") is True
    assert store.list_rules() == []
