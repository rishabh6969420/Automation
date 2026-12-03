"""Integration test for the Streamlit dashboard using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_renders_and_loads_demo_inbox() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.title) == 1

    # Click "Load Demo Inbox (8 Emails)" in the sidebar
    demo_buttons = [btn for btn in at.sidebar.button if "Demo Inbox" in btn.label]
    assert len(demo_buttons) == 1
    demo_buttons[0].click().run()

    assert not at.exception
    assert len(at.session_state["analyzed_emails"]) == 8
