"""Integration tests for the Email Classifier Streamlit dashboard using AppTest."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier import subscriptions  # noqa: E402
from email_classifier.data import RawEmail  # noqa: E402
from email_classifier.subscriptions import AutoTrashRuleStore  # noqa: E402

APP_PATH = ROOT_DIR / "app.py"


def test_streamlit_app_renders_title_and_quick_category_buttons() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Email Classifier"

    # Load 8-email demo inbox from sidebar
    demo_buttons = [btn for btn in at.sidebar.button if "Demo Inbox" in btn.label]
    assert len(demo_buttons) == 1
    demo_buttons[0].click().run()

    assert not at.exception
    assert len(at.session_state["analyzed_emails"]) == 8
    assert len(at.dataframe[0].value) == 8

    # Click "Spam (2)" quick category filter button
    spam_btns = [btn for btn in at.button if btn.key == "quick_cat_btn_Spam"]
    assert len(spam_btns) == 1
    spam_btns[0].click().run()

    assert not at.exception
    assert at.session_state["live_quick_cat"] == "Spam"
    assert len(at.dataframe[0].value) == 2

    # Click "All (8)" quick category filter button back
    all_btns = [btn for btn in at.button if btn.key == "quick_cat_btn_All"]
    assert len(all_btns) == 1
    all_btns[0].click().run()
    assert not at.exception
    assert at.session_state["live_quick_cat"] == "All"
    assert len(at.dataframe[0].value) == 8


def test_subscriptions_view_stays_active_and_unsub_button_works(
    tmp_path: Path, monkeypatch
) -> None:
    import app as app_module

    rules_file = tmp_path / "rules.json"
    monkeypatch.setattr(subscriptions, "DEFAULT_RULES_PATH", rules_file)
    temp_store = AutoTrashRuleStore(path=rules_file)

    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()

    # Seed session with one subscription promo email and one OTP email from the same sender
    sub_promo = RawEmail(
        subject="Weekly Deals 50% OFF",
        body="Shop big discounts this weekend!",
        sender="Devta Realm <news@devtarealm.com>",
        sender_email="news@devtarealm.com",
        sender_name="Devta Realm",
        uid="501",
        is_subscription=True,
        unsubscribe_url="https://devtarealm.com/unsub",
    )
    sub_otp = RawEmail(
        subject="Your Devta Realm OTP is 448822",
        body="Use verification code 448822 to sign in.",
        sender="Devta Realm <news@devtarealm.com>",
        sender_email="news@devtarealm.com",
        sender_name="Devta Realm",
        uid="502",
        is_subscription=True,
    )
    at.session_state["raw_emails"] = [sub_promo, sub_otp]
    at.session_state["analyzed_emails"] = app_module.get_analyzer().analyze_batch([sub_promo, sub_otp])

    # Navigate to Subscriptions & Auto-Trash
    nav_btn = [btn for btn in at.button if btn.key == "nav_Subscriptions & Auto-Trash"][0]
    nav_btn.click().run()
    assert not at.exception
    assert at.session_state["active_view"] == "Subscriptions & Auto-Trash"

    # Click "Unsubscribe & Trash All Non-OTP Mails"
    unsub_btns = [btn for btn in at.button if (btn.key or "").startswith("unsub_trash_")]
    assert len(unsub_btns) == 1
    unsub_btns[0].click().run()

    assert not at.exception
    # Navigation stays on Subscriptions & Auto-Trash and displays feedback banner
    assert at.session_state["active_view"] == "Subscriptions & Auto-Trash"
    assert len(at.success) >= 1
    # Promo email removed, OTP email preserved
    remaining = at.session_state["raw_emails"]
    assert len(remaining) == 1
    assert remaining[0].uid == "502"
    assert "news@devtarealm.com" in temp_store.blocked_senders()
