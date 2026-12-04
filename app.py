"""Streamlit Dashboard for Email Classifier — Live IMAP Triage & Subscription Auto-Trash."""

from __future__ import annotations

import imaplib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier import (  # noqa: E402
    CATEGORIES,
    AutoTrashRuleStore,
    EmailAnalysis,
    EmailAnalyzer,
    EmailClassifierModel,
    IMAPConfig,
    PROVIDER_PRESETS,
    SAMPLE_EMAILS,
    attempt_one_click_unsubscribe,
    compute_date_bounds,
    fetch_emails_with_total,
    fetch_sender_emails_imap,
    get_training_dataframe,
    group_emails_by_sender,
    is_otp_or_code_email,
    list_imap_folders,
    move_uids_to_trash,
    partition_emails_for_auto_trash,
)
from email_classifier.data import RawEmail  # noqa: E402
from email_classifier.model import DEFAULT_MODEL_PATH  # noqa: E402
from email_classifier.priority import PRIORITY_LEVELS  # noqa: E402

CATEGORY_COLORS = {
    "Important": "#dc2626",
    "Academic": "#2563eb",
    "Personal": "#059669",
    "Spam": "#6b7280",
}

PRIORITY_COLORS = {
    "Critical": "#991b1b",
    "High": "#ea580c",
    "Medium": "#ca8a04",
    "Low": "#4b5563",
}

STATUS_OPTIONS = {
    "All Emails (Old + New)": "ALL",
    "Unread Emails Only": "UNSEEN",
    "Read / Old Emails Only": "SEEN",
}

TIME_RANGE_OPTIONS = [
    "All Time (Include All Old Mails)",
    "Last 7 Days",
    "Last 30 Days",
    "Last 90 Days",
    "Older than 30 Days",
    "Older than 90 Days",
    "Custom Date Range",
]

NAV_VIEWS = [
    "Connect Live Inbox",
    "Subscriptions & Auto-Trash",
    "Manual & Batch Input",
    "Triage Dashboard",
    "Model & TF-IDF Insights",
]


@st.cache_resource
def get_analyzer() -> EmailAnalyzer:
    """Load or train the TF-IDF classifier once per Streamlit server process."""
    model = EmailClassifierModel.load_or_train(DEFAULT_MODEL_PATH)
    return EmailAnalyzer(model=model)


def get_rule_store() -> AutoTrashRuleStore:
    """Return the local auto-trash rule store."""
    return AutoTrashRuleStore()


def badge_html(label: str, color: str) -> str:
    """Render an inline pill badge."""
    return (
        f'<span style="background-color:{color};color:#ffffff;padding:2px 10px;'
        f'border-radius:999px;font-size:0.8rem;font-weight:600;display:inline-block;'
        f'margin-right:6px;">{label}</span>'
    )


def set_feedback(level: str, message: str) -> None:
    """Store a status banner message that survives st.rerun()."""
    st.session_state.action_feedback = (level, message)


def render_feedback() -> None:
    """Display and clear any pending feedback banner."""
    feedback = st.session_state.pop("action_feedback", None)
    if not feedback:
        return
    level, message = feedback
    if level == "success":
        st.success(message)
    elif level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.info(message)


def render_analysis_card(item: EmailAnalysis, expanded: bool = True) -> None:
    """Render a detailed classification, priority, and summary card for one email."""
    cat_color = CATEGORY_COLORS.get(item.category, "#374151")
    prio_color = PRIORITY_COLORS.get(item.priority, "#374151")

    date_prefix = f"{item.received_at} · " if item.received_at else ""
    otp_prefix = "[OTP/Code Protected] " if item.otp_protected else ""
    header = (
        f"{otp_prefix}[{item.priority} · {item.priority_score}/100] "
        f"[{item.category} · {item.confidence * 100:.0f}%] "
        f"{date_prefix}{item.subject}"
    )
    with st.expander(header, expanded=expanded):
        badges = (
            badge_html(f"Category: {item.category}", cat_color)
            + badge_html(f"Priority: {item.priority} ({item.priority_score}/100)", prio_color)
            + badge_html(f"Confidence: {item.confidence * 100:.1f}%", "#1f2937")
        )
        if item.otp_protected:
            badges += badge_html("OTP / Code Protected (Never Deleted)", "#047857")
        if item.is_subscription:
            badges += badge_html("Subscription / App Mail", "#7c3aed")
        st.markdown(badges, unsafe_allow_html=True)

        meta_parts = [f"From: {item.sender}"]
        if item.received_at:
            meta_parts.append(f"Received: {item.received_at}")
        st.caption(" · ".join(meta_parts))

        st.markdown("**AI Summary**")
        st.info(item.summary)

        if item.action_items:
            st.markdown("**Detected Action Items / Deadlines**")
            for action in item.action_items:
                st.markdown(f"- {action}")

        col_left, col_right = st.columns([1.2, 1])
        with col_left:
            st.markdown("**Priority Signals**")
            st.write(", ".join(item.priority_reasons))
            if item.otp_protected and item.otp_keywords:
                st.markdown("**Protected OTP/Code Match**")
                st.write(", ".join(f"`{kw}`" for kw in item.otp_keywords))
            if item.top_keywords:
                st.markdown("**Top TF-IDF Signals**")
                st.write(", ".join(f"`{kw}`" for kw in item.top_keywords))
        with col_right:
            st.markdown("**Category Probabilities**")
            prob_df = pd.DataFrame(
                {
                    "Category": list(item.probabilities.keys()),
                    "Probability (%)": [round(v * 100, 1) for v in item.probabilities.values()],
                }
            ).sort_values("Probability (%)", ascending=False)
            st.dataframe(prob_df, hide_index=True, width="stretch")

        with st.popover("View Original Email Body"):
            st.text(item.body or "(Empty body)")


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults: dict[str, object] = {
        "active_view": "Connect Live Inbox",
        "live_quick_cat": "All",
        "analyzed_emails": [],
        "raw_emails": [],
        "draft_subject": "",
        "draft_sender": "",
        "draft_body": "",
        "imap_config": None,
        "imap_folders": ["INBOX"],
        "imap_total_matching": 0,
        "imap_fetched_count": 0,
        "auto_trash_enabled": True,
        "auto_watch_enabled": False,
        "auto_trash_log": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def add_results(
    results: list[EmailAnalysis],
    raw_items: list[RawEmail] | None = None,
    replace: bool = False,
) -> None:
    """Store analyzed and raw emails in session state and sort by priority score descending."""
    if replace:
        combined = list(results)
        combined_raw = list(raw_items or [])
    else:
        combined = list(st.session_state.analyzed_emails) + list(results)
        combined_raw = list(st.session_state.raw_emails) + list(raw_items or [])
    combined.sort(key=lambda r: (r.priority_score, r.confidence), reverse=True)
    st.session_state.analyzed_emails = combined
    st.session_state.raw_emails = combined_raw


def _append_trash_log(entry: dict[str, str]) -> None:
    log: list[dict[str, str]] = st.session_state.auto_trash_log
    log.insert(0, entry)
    st.session_state.auto_trash_log = log[:100]


def _apply_auto_trash(
    config: IMAPConfig,
    raw_emails: list[RawEmail],
) -> tuple[list[RawEmail], int, int, str]:
    """Move non-OTP emails from blocked/unsubscribed senders straight to Trash/Bin."""
    blocked = get_rule_store().blocked_senders()
    if not blocked or not st.session_state.auto_trash_enabled:
        return raw_emails, 0, 0, ""

    to_trash, protected_otp, normal_keep = partition_emails_for_auto_trash(raw_emails, blocked)
    trashed_count = 0
    trash_folder = ""

    uids_to_trash = [m.uid for m in to_trash if m.uid]
    if uids_to_trash:
        trashed_count, trash_folder = move_uids_to_trash(config, uids_to_trash)
        now_str = datetime.now().strftime("%H:%M:%S")
        for m in to_trash:
            _append_trash_log(
                {
                    "Time": now_str,
                    "Action": f"Moved to {trash_folder}",
                    "Sender": m.sender_email or m.sender,
                    "Subject": m.subject,
                    "Reason": "Unsubscribed / Auto-Trash Rule (no OTP/code keyword)",
                }
            )

    if protected_otp:
        now_str = datetime.now().strftime("%H:%M:%S")
        for m, keywords in protected_otp:
            _append_trash_log(
                {
                    "Time": now_str,
                    "Action": "Kept Safe in Inbox",
                    "Sender": m.sender_email or m.sender,
                    "Subject": m.subject,
                    "Reason": f"OTP/Code Protected ({', '.join(keywords)})",
                }
            )

    remaining = normal_keep + [m for m, _ in protected_otp]
    return remaining, trashed_count, len(protected_otp), trash_folder


def sync_live_inbox(
    analyzer: EmailAnalyzer,
    config: IMAPConfig,
    replace: bool = True,
) -> tuple[bool, str]:
    """Fetch current or historical emails via IMAP, apply auto-trash rules, and classify remaining."""
    try:
        raw_emails, total_matching = fetch_emails_with_total(config)
    except imaplib.IMAP4.error as exc:
        return False, f"IMAP authentication or protocol error: {exc}"
    except Exception as exc:
        return False, f"Could not connect to IMAP server: {exc}"

    st.session_state.imap_config = config
    st.session_state.imap_total_matching = total_matching

    if not raw_emails:
        if replace:
            st.session_state.imap_fetched_count = 0
        return True, f"Connected to `{config.folder}` — no matching emails found for the selected filters."

    trashed_count = 0
    protected_count = 0
    trash_folder = ""
    try:
        remaining_raw, trashed_count, protected_count, trash_folder = _apply_auto_trash(config, raw_emails)
    except Exception as exc:
        remaining_raw = raw_emails
        _append_trash_log(
            {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Action": "Auto-Trash Warning",
                "Sender": config.username,
                "Subject": "Sync rule execution",
                "Reason": str(exc),
            }
        )

    results = analyzer.analyze_batch(remaining_raw) if remaining_raw else []
    add_results(results, raw_items=remaining_raw, replace=replace)
    if results:
        st.session_state.latest_result = results[0]

    if replace:
        st.session_state.imap_fetched_count = len(raw_emails)
    else:
        st.session_state.imap_fetched_count = min(
            total_matching, st.session_state.imap_fetched_count + len(raw_emails)
        )

    parts = [
        f"Classified **{len(results)}** email(s) from `{config.folder}` "
        f"({st.session_state.imap_fetched_count} of {total_matching} matching loaded)."
    ]
    if trashed_count > 0:
        parts.append(f"Auto-trashed **{trashed_count}** non-OTP email(s) to `{trash_folder}`.")
    if protected_count > 0:
        parts.append(f"Protected **{protected_count}** OTP/code email(s) from deletion.")
    return True, " ".join(parts)


def unsubscribe_and_trash_sender(
    analyzer: EmailAnalyzer,
    config: IMAPConfig | None,
    sender_email: str,
    sender_name: str,
    unsubscribe_url: str,
    one_click_supported: bool,
    attempt_unsub: bool = True,
    fallback_uids: list[str] | None = None,
) -> tuple[bool, str]:
    """Unsubscribe (when supported), add auto-trash rule, and move all non-OTP emails to Trash."""
    messages: list[str] = []
    if attempt_unsub and unsubscribe_url:
        if one_click_supported:
            ok_unsub, unsub_msg = attempt_one_click_unsubscribe(unsubscribe_url)
            messages.append(unsub_msg if ok_unsub else f"Unsubscribe note: {unsub_msg}")
        else:
            messages.append(
                "Auto-trash rule activated. Use 'Open Unsubscribe Page' if the sender requires web confirmation."
            )

    rule_store = get_rule_store()
    rule_store.add_rule(
        sender_email=sender_email,
        sender_name=sender_name,
        unsubscribe_url=unsubscribe_url,
    )

    trashed_count = 0
    protected_count = 0
    trash_folder = ""
    target_addr = sender_email.strip().lower()

    if config is not None:
        try:
            sender_mails = fetch_sender_emails_imap(config, sender_email)
            to_trash_uids: list[str] = []
            seen_uids: set[str] = set()
            protected_uids: set[str] = set()
            protected_items: list[tuple[str, list[str]]] = []
            trashed_subjects: list[str] = []

            for mail in sender_mails:
                is_prot, matched = is_otp_or_code_email(mail.subject, mail.body)
                if is_prot:
                    if mail.uid:
                        protected_uids.add(mail.uid)
                    protected_items.append((mail.subject, matched))
                elif mail.uid and mail.uid not in seen_uids:
                    seen_uids.add(mail.uid)
                    to_trash_uids.append(mail.uid)
                    trashed_subjects.append(mail.subject)

            # Also include any loaded non-OTP UIDs in case IMAP FROM search omits display-name variants.
            for uid in fallback_uids or []:
                clean_uid = str(uid).strip()
                if clean_uid and clean_uid not in seen_uids and clean_uid not in protected_uids:
                    seen_uids.add(clean_uid)
                    to_trash_uids.append(clean_uid)
                    trashed_subjects.append(f"Message UID {clean_uid}")

            if to_trash_uids:
                trashed_count, trash_folder = move_uids_to_trash(config, to_trash_uids)
                now_str = datetime.now().strftime("%H:%M:%S")
                for subj in trashed_subjects[:20]:
                    _append_trash_log(
                        {
                            "Time": now_str,
                            "Action": f"Moved to {trash_folder}",
                            "Sender": sender_email,
                            "Subject": subj,
                            "Reason": "Unsubscribed & cleaned (non-OTP)",
                        }
                    )
            protected_count = len(protected_items)
            for subj, kw in protected_items:
                _append_trash_log(
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Action": "Kept Safe in Inbox",
                        "Sender": sender_email,
                        "Subject": subj,
                        "Reason": f"OTP/Code Protected ({', '.join(kw)})",
                    }
                )
        except Exception as exc:
            return False, f"Saved auto-trash rule for `{sender_email}`, but IMAP trash cleanup failed: {exc}"

    # Remove trashed items from active session view while keeping OTP-protected emails
    kept_raw: list[RawEmail] = []
    for m in st.session_state.raw_emails:
        addr = (m.sender_email or m.sender).strip().lower()
        if addr == target_addr:
            is_prot, _ = is_otp_or_code_email(m.subject, m.body)
            if is_prot:
                kept_raw.append(m)
        else:
            kept_raw.append(m)

    st.session_state.raw_emails = kept_raw
    st.session_state.analyzed_emails = analyzer.analyze_batch(kept_raw) if kept_raw else []
    if st.session_state.analyzed_emails:
        st.session_state.latest_result = st.session_state.analyzed_emails[0]
    else:
        st.session_state.pop("latest_result", None)

    summary_msg = (
        f"Rule saved for `{sender_email}` — moved **{trashed_count}** non-OTP email(s) to "
        f"`{trash_folder or 'Trash'}` and protected **{protected_count}** OTP/code email(s)."
    )
    if messages:
        summary_msg = f"{summary_msg} ({messages[0]})"
    return True, summary_msg


def render_connected_inbox_view(filtered: list[EmailAnalysis]) -> None:
    """Render classified live/old emails directly inside the Connect Live Inbox view."""
    if not st.session_state.analyzed_emails:
        st.info(
            "Connect your email account on the left (or click **Load Demo Inbox (8 Emails)** in the sidebar) "
            "to classify both new and old emails and view them right here."
        )
        return

    total_loaded = len(st.session_state.analyzed_emails)
    total_matching = st.session_state.imap_total_matching
    if total_matching > 0 and st.session_state.imap_config is not None:
        st.caption(
            f"Loaded **{total_loaded}** classified email(s) from `{st.session_state.imap_config.folder}` "
            f"(**{total_matching}** total matching emails in mailbox)."
        )

    counts_by_cat = {cat: sum(1 for r in filtered if r.category == cat) for cat in CATEGORIES}

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Shown", len(filtered))
    k2.metric("Important", counts_by_cat["Important"])
    k3.metric("Academic", counts_by_cat["Academic"])
    k4.metric("Personal", counts_by_cat["Personal"])
    k5.metric("Spam", counts_by_cat["Spam"])

    st.markdown("**Quick Category Filter**")
    if st.session_state.live_quick_cat not in ("All", *CATEGORIES):
        st.session_state.live_quick_cat = "All"

    cat_options = ["All", *CATEGORIES]
    btn_cols = st.columns(len(cat_options))
    for idx, cat in enumerate(cat_options):
        cat_count = len(filtered) if cat == "All" else counts_by_cat[cat]
        is_selected = st.session_state.live_quick_cat == cat
        if btn_cols[idx].button(
            f"{cat} ({cat_count})",
            key=f"quick_cat_btn_{cat}",
            type="primary" if is_selected else "secondary",
            width="stretch",
        ):
            st.session_state.live_quick_cat = cat
            st.rerun()

    search_query = st.text_input(
        "Search classified emails",
        placeholder="Filter by subject, sender, or summary...",
        key="live_search",
    ).strip().lower()

    quick_cat = st.session_state.live_quick_cat
    visible = filtered
    if quick_cat != "All":
        visible = [r for r in visible if r.category == quick_cat]
    if search_query:
        visible = [
            r
            for r in visible
            if search_query in r.subject.lower()
            or search_query in r.sender.lower()
            or search_query in r.summary.lower()
        ]

    if not visible:
        st.warning(f"No emails found in **{quick_cat}** matching your current filters.")
        return

    st.caption(f"Showing **{len(visible)}** email(s) in **{quick_cat}**")

    table_df = pd.DataFrame(
        [
            {
                "Priority": r.priority,
                "Score": r.priority_score,
                "Category": r.category,
                "OTP Safe": "Yes" if r.otp_protected else "",
                "Conf (%)": round(r.confidence * 100, 1),
                "Received": r.received_at,
                "From": r.sender,
                "Subject": r.subject,
                "AI Summary": r.summary,
            }
            for r in visible
        ]
    )
    st.dataframe(table_df, hide_index=True, width="stretch")

    st.markdown("**Email Cards & AI Summaries**")
    for idx, item in enumerate(visible):
        render_analysis_card(item, expanded=(idx == 0))


@st.fragment(run_every=60)
def live_auto_watch_poll() -> None:
    """Periodically check newly arrived emails and auto-trash non-OTP blocked senders."""
    cfg: IMAPConfig | None = st.session_state.get("imap_config")
    if cfg is None or not st.session_state.get("auto_watch_enabled"):
        return
    analyzer = get_analyzer()
    watch_cfg = IMAPConfig(
        host=cfg.host,
        port=cfg.port,
        username=cfg.username,
        password=cfg.password,
        folder=cfg.folder,
        unread_only=True,
        limit=cfg.limit,
        status_filter="UNSEEN",
        offset=0,
    )
    ok, msg = sync_live_inbox(analyzer, watch_cfg, replace=False)
    stamp = datetime.now().strftime("%H:%M:%S")
    if ok:
        st.caption(f"Auto-Watch ({stamp}): {msg}")
    else:
        st.caption(f"Auto-Watch ({stamp}) warning: {msg}")


def main() -> None:
    st.set_page_config(
        page_title="Email Classifier",
        page_icon="📧",
        layout="wide",
    )
    init_session_state()
    analyzer = get_analyzer()
    rule_store = get_rule_store()

    st.title("Email Classifier")
    st.caption(
        "Connect your email inbox via IMAP to classify new & old emails into Spam, Important, Academic, "
        "or Personal, assign priorities, generate summaries, and auto-trash unsubscribed senders (keeping OTP/code mail safe)."
    )

    # --- Sidebar ---
    with st.sidebar:
        st.header("Inbox & Model Controls")

        active_config: IMAPConfig | None = st.session_state.imap_config
        if active_config is not None:
            st.success(f"Connected: {active_config.username}")
            st.caption(
                f"Server: {active_config.host} · Folder: {active_config.folder} · "
                f"Loaded: {st.session_state.imap_fetched_count}/{st.session_state.imap_total_matching}"
            )
            st.session_state.auto_trash_enabled = st.checkbox(
                "Auto-Trash blocked senders on sync (keep OTP/code)",
                value=st.session_state.auto_trash_enabled,
            )
            st.session_state.auto_watch_enabled = st.checkbox(
                "Auto-Check new mail every 60s",
                value=st.session_state.auto_watch_enabled,
            )
            if st.session_state.auto_watch_enabled:
                live_auto_watch_poll()

            if st.button("Sync Latest Emails", type="primary", width="stretch"):
                latest_cfg = IMAPConfig(
                    host=active_config.host,
                    port=active_config.port,
                    username=active_config.username,
                    password=active_config.password,
                    folder=active_config.folder,
                    unread_only=active_config.unread_only,
                    limit=active_config.limit,
                    status_filter=active_config.status_filter,
                    since_date=active_config.since_date,
                    before_date=active_config.before_date,
                    offset=0,
                )
                with st.spinner("Syncing latest emails from your inbox..."):
                    ok, msg = sync_live_inbox(analyzer, latest_cfg, replace=True)
                set_feedback("success" if ok else "error", msg)
                st.rerun()

            remaining = st.session_state.imap_total_matching - st.session_state.imap_fetched_count
            if remaining > 0:
                if st.button(f"Load Next {min(active_config.limit, remaining)} Older Emails", width="stretch"):
                    older_cfg = IMAPConfig(
                        host=active_config.host,
                        port=active_config.port,
                        username=active_config.username,
                        password=active_config.password,
                        folder=active_config.folder,
                        unread_only=active_config.unread_only,
                        limit=active_config.limit,
                        status_filter=active_config.status_filter,
                        since_date=active_config.since_date,
                        before_date=active_config.before_date,
                        offset=st.session_state.imap_fetched_count,
                    )
                    with st.spinner("Fetching older emails..."):
                        ok, msg = sync_live_inbox(analyzer, older_cfg, replace=False)
                    set_feedback("success" if ok else "error", msg)
                    st.rerun()

            if st.button("Disconnect Account", width="stretch"):
                st.session_state.imap_config = None
                st.session_state.imap_total_matching = 0
                st.session_state.imap_fetched_count = 0
                st.session_state.auto_watch_enabled = False
                set_feedback("info", "Disconnected email account from session.")
                st.rerun()
            st.divider()

        metrics = analyzer.model.metrics
        if metrics is not None:
            m1, m2 = st.columns(2)
            m1.metric("Test Accuracy", f"{metrics.accuracy * 100:.1f}%")
            m2.metric("5-Fold CV", f"{metrics.cv_accuracy_mean * 100:.1f}%")

        if st.button("Retrain TF-IDF Model", width="stretch"):
            fresh_model = EmailClassifierModel()
            fresh_model.train()
            fresh_model.save(DEFAULT_MODEL_PATH)
            st.cache_resource.clear()
            set_feedback("success", "TF-IDF model retrained and saved.")
            st.rerun()

        st.divider()
        st.subheader("Quick Demo Actions")
        if st.button("Load Demo Inbox (8 Emails)", width="stretch"):
            demo_results = analyzer.analyze_batch(SAMPLE_EMAILS)
            st.session_state.raw_emails = list(SAMPLE_EMAILS)
            st.session_state.analyzed_emails = demo_results
            st.session_state.latest_result = demo_results[0]
            st.session_state.imap_total_matching = 0
            st.session_state.imap_fetched_count = 0
            st.session_state.live_quick_cat = "All"
            set_feedback("success", f"Loaded and analyzed {len(demo_results)} sample emails.")
            st.rerun()

        if st.button("Clear Analyzed Inbox", width="stretch"):
            st.session_state.analyzed_emails = []
            st.session_state.raw_emails = []
            st.session_state.imap_total_matching = 0
            st.session_state.imap_fetched_count = 0
            st.session_state.live_quick_cat = "All"
            st.session_state.pop("latest_result", None)
            st.rerun()

        st.divider()
        st.subheader("Dashboard Filters")
        selected_categories = st.multiselect(
            "Filter by Category",
            options=list(CATEGORIES),
            default=list(CATEGORIES),
        )
        selected_priorities = st.multiselect(
            "Filter by Priority",
            options=list(PRIORITY_LEVELS),
            default=list(PRIORITY_LEVELS),
        )

    sidebar_filtered = [
        r
        for r in st.session_state.analyzed_emails
        if r.category in selected_categories and r.priority in selected_priorities
    ]

    # Persistent top navigation bar (keeps active page across button reruns)
    nav_cols = st.columns(len(NAV_VIEWS))
    for idx, view_name in enumerate(NAV_VIEWS):
        is_active = st.session_state.active_view == view_name
        if nav_cols[idx].button(
            view_name,
            key=f"nav_{view_name}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state.active_view = view_name
            st.rerun()

    st.divider()
    render_feedback()

    active_view = st.session_state.active_view

    # --- View 1: Live & Historical IMAP Email Connection ---
    if active_view == "Connect Live Inbox":
        col_conn, col_live_preview = st.columns([0.95, 1.35], gap="large")

        with col_conn:
            st.subheader("Connect Your Email (New & Old Mails)")
            st.write(
                "Fetch both **old (already-read)** and **unread** emails over read-only TLS IMAP. "
                "Your credentials stay in memory for this session only."
            )

            provider = st.selectbox(
                "Email Provider",
                options=list(PROVIDER_PRESETS.keys()),
                index=0,
            )
            preset_host, preset_port = PROVIDER_PRESETS[provider]

            c_host, c_port = st.columns([3, 1])
            imap_host = c_host.text_input(
                "IMAP Host",
                value=preset_host,
                placeholder="imap.gmail.com",
            )
            imap_port = int(
                c_port.number_input("Port", min_value=1, max_value=65535, value=preset_port)
            )

            email_user = st.text_input(
                "Email Address",
                placeholder="you@gmail.com",
            )
            email_pass = st.text_input(
                "App Password / Password",
                type="password",
                placeholder="16-character Google App Password (no spaces)",
            )

            f_col1, f_col2 = st.columns([2, 1])
            folder_choice = f_col1.selectbox(
                "Mailbox Folder (use [Gmail]/All Mail for archived old mails)",
                options=st.session_state.imap_folders,
                index=0,
            )
            if f_col2.button("Load Folders", width="stretch"):
                try:
                    folders = list_imap_folders(imap_host, imap_port, email_user, email_pass)
                    st.session_state.imap_folders = folders
                    set_feedback("success", f"Found {len(folders)} folder(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not list folders: {exc}")

            status_label = st.selectbox(
                "Which Emails to Classify",
                options=list(STATUS_OPTIONS.keys()),
                index=0,
            )
            status_code = STATUS_OPTIONS[status_label]

            time_range = st.selectbox(
                "Time Range",
                options=TIME_RANGE_OPTIONS,
                index=0,
            )
            since_date: date | None = None
            before_date: date | None = None
            if time_range == "Custom Date Range":
                d1, d2 = st.columns(2)
                start_d = d1.date_input("From Date", value=date.today() - timedelta(days=30))
                end_d = d2.date_input("To Date", value=date.today())
                since_date = start_d
                before_date = end_d + timedelta(days=1)
            else:
                since_date, before_date = compute_date_bounds(time_range)

            opt1, opt2 = st.columns([1.3, 1])
            fetch_limit = opt1.slider("Emails per batch", min_value=5, max_value=200, value=25, step=5)
            replace_existing = opt2.checkbox("Replace current list", value=True)

            if st.button("Connect & Classify Emails", type="primary", width="stretch"):
                config = IMAPConfig(
                    host=imap_host,
                    port=imap_port,
                    username=email_user,
                    password=email_pass,
                    folder=folder_choice,
                    unread_only=(status_code == "UNSEEN"),
                    limit=fetch_limit,
                    status_filter=status_code,
                    since_date=since_date,
                    before_date=before_date,
                    offset=0,
                )
                with st.spinner("Connecting over TLS and classifying your emails..."):
                    ok, msg = sync_live_inbox(analyzer, config, replace=replace_existing)
                set_feedback("success" if ok else "error", msg)
                if ok:
                    st.session_state.live_quick_cat = "All"
                st.rerun()

            remaining = st.session_state.imap_total_matching - st.session_state.imap_fetched_count
            if active_config is not None and remaining > 0:
                if st.button(
                    f"Fetch Next {min(active_config.limit, remaining)} Older Emails ({remaining} more available)",
                    width="stretch",
                ):
                    older_cfg = IMAPConfig(
                        host=active_config.host,
                        port=active_config.port,
                        username=active_config.username,
                        password=active_config.password,
                        folder=active_config.folder,
                        unread_only=active_config.unread_only,
                        limit=active_config.limit,
                        status_filter=active_config.status_filter,
                        since_date=active_config.since_date,
                        before_date=active_config.before_date,
                        offset=st.session_state.imap_fetched_count,
                    )
                    with st.spinner("Fetching older emails from your mailbox..."):
                        ok, msg = sync_live_inbox(analyzer, older_cfg, replace=False)
                    set_feedback("success" if ok else "error", msg)
                    st.rerun()

            with st.expander("How to connect Gmail, Outlook, or Yahoo (Old + New Emails)"):
                st.markdown(
                    """
                    - **Gmail**: Enable 2-Step Verification, create a **16-character App Password** under *Security → App passwords*, and paste it **without spaces**.
                    - **Old + Archived Emails**: Select **All Emails (Old + New)** + **All Time**; use **Load Folders** and pick `[Gmail]/All Mail` for archived messages.
                    - **Auto-Trash Safety**: Normal browsing uses `readonly=True`. Emails are only moved to Trash/Bin when you unsubscribe/block a sender, and any email containing `otp`, `code`, `2fa`, `passcode`, or verification terms is **always kept safe**.
                    """
                )

        with col_live_preview:
            st.subheader("Classified Inbox (Live Web View)")
            render_connected_inbox_view(sidebar_filtered)

    # --- View 2: Subscriptions & Auto-Trash ---
    elif active_view == "Subscriptions & Auto-Trash":
        st.subheader("Subscribed Apps & Newsletters Manager")
        st.write(
            "View apps, newsletters, and services you are subscribed to. Unsubscribe and move all of their emails "
            "straight to **Trash/Bin**, while **protecting any email with `otp`, `code`, `passcode`, or `2FA` keywords**."
        )

        col_subs_main, col_subs_rules = st.columns([1.35, 1], gap="large")

        with col_subs_main:
            raw_list: list[RawEmail] = st.session_state.raw_emails
            show_scope = st.radio(
                "Sender Scope",
                options=["Detected Subscriptions & Apps Only", "All Loaded Senders"],
                horizontal=True,
                key="subs_scope_radio",
            )
            subs_only = show_scope == "Detected Subscriptions & Apps Only"
            groups = group_emails_by_sender(raw_list, subscriptions_only=subs_only)

            if not raw_list:
                st.info(
                    "Connect and fetch emails in **Connect Live Inbox** first so we can detect your subscriptions."
                )
            elif not groups:
                st.info(
                    "No `List-Unsubscribe` subscription emails found in the currently loaded batch. "
                    "Switch to **All Loaded Senders** above or load older emails from `[Gmail]/All Mail`."
                )
            else:
                st.caption(f"Found **{len(groups)}** sender(s) in {len(raw_list)} loaded email(s).")
                blocked_set = rule_store.blocked_senders()

                for idx, grp in enumerate(groups):
                    is_blocked = grp.sender_email in blocked_set
                    status_tag = " [AUTO-TRASH ACTIVE]" if is_blocked else ""
                    title = (
                        f"{grp.sender_name} ({grp.sender_email}) — "
                        f"{grp.total_count} email(s) · {grp.trashable_count} trashable · "
                        f"{grp.protected_count} OTP/code safe{status_tag}"
                    )
                    with st.expander(title, expanded=(idx < 3)):
                        b_html = (
                            badge_html(f"Total: {grp.total_count}", "#1f2937")
                            + badge_html(f"Will Trash: {grp.trashable_count}", "#dc2626")
                            + badge_html(f"OTP/Code Protected: {grp.protected_count}", "#047857")
                        )
                        if grp.one_click_unsubscribe:
                            b_html += badge_html("1-Click Unsubscribe Supported", "#7c3aed")
                        st.markdown(b_html, unsafe_allow_html=True)

                        st.markdown("**Sample Subjects**")
                        for subj in grp.sample_subjects:
                            st.markdown(f"- {subj}")

                        if grp.protected_subjects:
                            st.success(
                                "Protected OTP/Code emails (will NOT be deleted): "
                                + "; ".join(grp.protected_subjects[:3])
                            )

                        btn_cols = st.columns([1, 1.3])
                        if grp.unsubscribe_url:
                            btn_cols[0].link_button(
                                "Open Unsubscribe Page",
                                grp.unsubscribe_url,
                                width="stretch",
                            )
                        elif grp.unsubscribe_mailto:
                            btn_cols[0].caption(f"Mailto Unsub: `{grp.unsubscribe_mailto}`")
                        else:
                            btn_cols[0].caption("No unsubscribe link in headers")

                        action_label = (
                            "Unsubscribe & Trash All Non-OTP Mails"
                            if (grp.unsubscribe_url or grp.is_subscription)
                            else "Block Sender & Trash Non-OTP Mails"
                        )
                        if btn_cols[1].button(
                            action_label,
                            key=f"unsub_trash_{idx}_{grp.sender_email}",
                            type="primary",
                            width="stretch",
                        ):
                            with st.spinner(
                                f"Unsubscribing and moving non-OTP emails from {grp.sender_email} to Trash..."
                            ):
                                ok, msg = unsubscribe_and_trash_sender(
                                    analyzer=analyzer,
                                    config=active_config,
                                    sender_email=grp.sender_email,
                                    sender_name=grp.sender_name,
                                    unsubscribe_url=grp.unsubscribe_url,
                                    one_click_supported=grp.one_click_unsubscribe,
                                    attempt_unsub=bool(grp.unsubscribe_url),
                                    fallback_uids=grp.trashable_uids,
                                )
                            set_feedback("success" if ok else "error", msg)
                            st.rerun()

        with col_subs_rules:
            st.subheader("Auto-Trash Rules (Except OTP / Code)")
            st.info(
                "Protected keywords (never deleted): `otp`, `one-time password`, `verification code`, "
                "`security code`, `passcode`, `2fa`, `mfa`, `pin code`, `code`, `verify your account`."
            )

            with st.form("manual_block_sender_form"):
                manual_sender = st.text_input(
                    "Add sender to Auto-Trash manually",
                    placeholder="newsletter@example.com",
                )
                manual_add = st.form_submit_button("Add Rule & Trash Non-OTP Mails")
            if manual_add:
                if not manual_sender.strip() or "@" not in manual_sender:
                    st.warning("Enter a valid sender email address.")
                else:
                    ok, msg = unsubscribe_and_trash_sender(
                        analyzer=analyzer,
                        config=active_config,
                        sender_email=manual_sender.strip(),
                        sender_name=manual_sender.strip(),
                        unsubscribe_url="",
                        one_click_supported=False,
                        attempt_unsub=False,
                    )
                    set_feedback("success" if ok else "error", msg)
                    st.rerun()

            rules = rule_store.list_rules()
            if not rules:
                st.caption("No auto-trash rules configured yet.")
            else:
                st.markdown(f"**Active Blocked / Unsubscribed Senders ({len(rules)})**")
                for r_idx, rule in enumerate(rules):
                    rc1, rc2 = st.columns([3, 1])
                    rc1.markdown(f"**{rule.sender_email}**  \n_{rule.status}_ · Added {rule.added_at}")
                    if rc2.button("Remove", key=f"rm_rule_{r_idx}_{rule.sender_email}"):
                        rule_store.remove_rule(rule.sender_email)
                        set_feedback("info", f"Removed auto-trash rule for `{rule.sender_email}`.")
                        st.rerun()

            if st.session_state.auto_trash_log:
                st.divider()
                st.markdown("**Recent Auto-Trash & OTP Protection Log**")
                log_df = pd.DataFrame(st.session_state.auto_trash_log)
                st.dataframe(log_df, hide_index=True, width="stretch")

    # --- View 3: Manual Single & Batch Email Input ---
    elif active_view == "Manual & Batch Input":
        col_input, col_preview = st.columns([1.1, 1], gap="large")

        with col_input:
            st.subheader("Single Email Input")
            st.write("Prefill a quick sample or enter an email manually:")
            sample_cols = st.columns(4)
            sample_by_cat = {e.category: e for e in SAMPLE_EMAILS}
            for idx, cat in enumerate(CATEGORIES):
                if sample_cols[idx].button(cat, key=f"fill_{cat}", width="stretch"):
                    sample = sample_by_cat[cat]
                    st.session_state.draft_subject = sample.subject
                    st.session_state.draft_sender = sample.sender
                    st.session_state.draft_body = sample.body
                    st.rerun()

            input_mode = st.radio(
                "Input Format",
                options=["Structured Fields", "Paste Raw Email (Headers + Body)"],
                horizontal=True,
            )

            if input_mode == "Structured Fields":
                with st.form("single_email_form"):
                    subject = st.text_input(
                        "Subject",
                        value=st.session_state.draft_subject,
                        placeholder="e.g., Action Required: Midterm Exam Schedule Update",
                    )
                    sender = st.text_input(
                        "Sender (optional)",
                        value=st.session_state.draft_sender,
                        placeholder="e.g., prof.smith@university.edu",
                    )
                    body = st.text_area(
                        "Email Body",
                        value=st.session_state.draft_body,
                        height=200,
                        placeholder="Paste the email message content here...",
                    )
                    submitted = st.form_submit_button("Classify & Summarize", type="primary")

                if submitted:
                    if not subject.strip() and not body.strip():
                        st.warning("Please enter at least a subject or email body.")
                    else:
                        result = analyzer.analyze_email(subject=subject, body=body, sender=sender)
                        add_results(
                            [result],
                            raw_items=[RawEmail(subject=subject, body=body, sender=sender)],
                        )
                        st.session_state.latest_result = result
                        st.success(
                            f"Classified as **{result.category}** ({result.confidence * 100:.1f}%) "
                            f"with **{result.priority}** priority."
                        )
            else:
                with st.form("raw_email_form"):
                    raw_text = st.text_area(
                        "Raw Email Text",
                        height=260,
                        placeholder=(
                            "From: alerts@bank.com\n"
                            "Subject: Urgent Security Alert\n\n"
                            "We detected an unrecognized sign-in..."
                        ),
                    )
                    submitted_raw = st.form_submit_button("Parse & Classify", type="primary")

                if submitted_raw:
                    if not raw_text.strip():
                        st.warning("Please paste raw email text first.")
                    else:
                        result = analyzer.analyze_raw_text(raw_text)
                        add_results([result])
                        st.session_state.latest_result = result
                        st.success(
                            f"Classified as **{result.category}** ({result.confidence * 100:.1f}%) "
                            f"with **{result.priority}** priority."
                        )

            st.divider()
            st.subheader("Batch Upload (.csv or .txt/.eml)")
            uploaded_files = st.file_uploader(
                "Upload a CSV (columns: `subject`, `body`, optional `sender`) or multiple `.txt`/`.eml` files",
                type=["csv", "txt", "eml"],
                accept_multiple_files=True,
            )
            if uploaded_files and st.button("Process Uploaded Files", width="stretch"):
                batch_results: list[EmailAnalysis] = []
                for uploaded in uploaded_files:
                    if uploaded.name.lower().endswith(".csv"):
                        try:
                            csv_df = pd.read_csv(uploaded)
                            batch_results.extend(analyzer.analyze_dataframe(csv_df))
                        except Exception as exc:
                            st.error(f"Could not parse `{uploaded.name}`: {exc}")
                    else:
                        raw_content = uploaded.getvalue().decode("utf-8", errors="replace")
                        batch_results.append(analyzer.analyze_raw_text(raw_content))

                if batch_results:
                    add_results(batch_results)
                    st.session_state.latest_result = batch_results[0]
                    st.success(
                        f"Analyzed {len(batch_results)} uploaded email(s). Check the Triage Dashboard view!"
                    )

        with col_preview:
            st.subheader("Latest Classification Result")
            latest: EmailAnalysis | None = st.session_state.get("latest_result")
            if latest is None and st.session_state.analyzed_emails:
                latest = st.session_state.analyzed_emails[0]
            if latest is None:
                st.info(
                    "Submit an email on the left, connect your live inbox, or click "
                    "**Load Demo Inbox (8 Emails)** in the sidebar."
                )
            else:
                render_analysis_card(latest, expanded=True)

    # --- View 4: Triage Dashboard ---
    elif active_view == "Triage Dashboard":
        all_results: list[EmailAnalysis] = st.session_state.analyzed_emails
        if not all_results:
            st.info(
                "No emails analyzed yet. Connect your inbox in **Connect Live Inbox**, submit an email in "
                "**Manual & Batch Input**, or click **Load Demo Inbox (8 Emails)** in the sidebar."
            )
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Emails Shown", f"{len(sidebar_filtered)} / {len(all_results)}")
            high_prio = sum(1 for r in sidebar_filtered if r.priority in ("Critical", "High"))
            k2.metric("Critical / High Priority", high_prio)
            spam_count = sum(1 for r in sidebar_filtered if r.category == "Spam")
            k3.metric("Spam Detected", spam_count)
            avg_conf = (
                sum(r.confidence for r in sidebar_filtered) / len(sidebar_filtered) * 100
                if sidebar_filtered
                else 0.0
            )
            k4.metric("Avg Confidence", f"{avg_conf:.1f}%")

            if sidebar_filtered:
                flat_df = pd.DataFrame([r.to_flat_dict() for r in sidebar_filtered])

                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("Distribution by Category")
                    cat_counts = (
                        flat_df["category"]
                        .value_counts()
                        .reindex(list(CATEGORIES), fill_value=0)
                        .rename_axis("Category")
                        .to_frame("Emails")
                    )
                    st.bar_chart(cat_counts)
                with c2:
                    st.subheader("Distribution by Priority")
                    prio_counts = (
                        flat_df["priority"]
                        .value_counts()
                        .reindex(list(PRIORITY_LEVELS), fill_value=0)
                        .rename_axis("Priority")
                        .to_frame("Emails")
                    )
                    st.bar_chart(prio_counts)

                st.subheader("Triage Queue (Sorted by Priority)")
                display_cols = [
                    "priority",
                    "priority_score",
                    "category",
                    "confidence_pct",
                    "subject",
                    "sender",
                    "received_at",
                    "summary",
                    "top_keywords",
                ]
                st.dataframe(
                    flat_df[display_cols].rename(
                        columns={
                            "priority": "Priority",
                            "priority_score": "Score",
                            "category": "Category",
                            "confidence_pct": "Confidence (%)",
                            "subject": "Subject",
                            "sender": "Sender",
                            "received_at": "Received",
                            "summary": "Summary",
                            "top_keywords": "Top Keywords",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )

                csv_bytes = flat_df[display_cols + ["action_items", "priority_reasons"]].to_csv(
                    index=False
                ).encode("utf-8")
                st.download_button(
                    label="Export Analyzed Inbox as CSV",
                    data=csv_bytes,
                    file_name="email_triage_results.csv",
                    mime="text/csv",
                )

                st.subheader("Detailed Email Summaries")
                for idx, item in enumerate(sidebar_filtered):
                    render_analysis_card(item, expanded=(idx < 2))
            else:
                st.warning("No emails match the current sidebar filters.")

    # --- View 5: Model & TF-IDF Insights ---
    elif active_view == "Model & TF-IDF Insights":
        train_df = get_training_dataframe()
        st.subheader("Training Corpus Overview")
        st.write(
            f"Built-in balanced training dataset contains **{len(train_df)} labeled emails** across "
            f"4 categories (`Spam`, `Important`, `Academic`, `Personal`), vectorized with TF-IDF "
            f"(unigrams + bigrams, sublinear TF scaling) and classified via Logistic Regression."
        )
        dist_df = (
            train_df["category"]
            .value_counts()
            .reindex(list(CATEGORIES), fill_value=0)
            .rename_axis("Category")
            .to_frame("Training Samples")
        )
        st.bar_chart(dist_df)

        if metrics is not None:
            st.subheader("Validation Metrics (Stratified 80/20 Split & 5-Fold CV)")
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Hold-out Test Accuracy", f"{metrics.accuracy * 100:.1f}%")
            m_col2.metric(
                "5-Fold CV Accuracy",
                f"{metrics.cv_accuracy_mean * 100:.1f}% ± {metrics.cv_accuracy_std * 100:.1f}%",
            )
            m_col3.metric("Split Size (Train / Test)", f"{metrics.train_size} / {metrics.test_size}")

            report_rows = []
            for label in metrics.labels:
                stats = metrics.classification_report.get(label, {})
                report_rows.append(
                    {
                        "Category": label,
                        "Precision": round(stats.get("precision", 0.0), 3),
                        "Recall": round(stats.get("recall", 0.0), 3),
                        "F1-Score": round(stats.get("f1-score", 0.0), 3),
                        "Support": int(stats.get("support", 0)),
                    }
                )
            st.markdown("**Per-Class Classification Report**")
            st.dataframe(pd.DataFrame(report_rows), hide_index=True, width="stretch")

            cm_df = pd.DataFrame(
                metrics.confusion_matrix,
                index=[f"Actual: {lbl}" for lbl in metrics.labels],
                columns=[f"Pred: {lbl}" for lbl in metrics.labels],
            )
            st.markdown("**Confusion Matrix**")
            st.dataframe(cm_df, width="stretch")

            if metrics.top_features_by_class:
                st.subheader("Top Learned TF-IDF Terms by Category")
                kw_cols = st.columns(len(metrics.labels))
                for idx, label in enumerate(metrics.labels):
                    terms = metrics.top_features_by_class.get(label, [])
                    kw_cols[idx].markdown(f"**{label}**")
                    for term in terms:
                        kw_cols[idx].markdown(f"- `{term}`")


if __name__ == "__main__":
    main()
