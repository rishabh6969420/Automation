"""Streamlit Dashboard for the AI-Powered Email Classifier with Live IMAP Inbox Sync."""

from __future__ import annotations

import imaplib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from email_classifier import (  # noqa: E402
    CATEGORIES,
    IMAPConfig,
    PROVIDER_PRESETS,
    SAMPLE_EMAILS,
    EmailAnalysis,
    EmailAnalyzer,
    EmailClassifierModel,
    fetch_emails_imap,
    get_training_dataframe,
    list_imap_folders,
)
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


@st.cache_resource
def get_analyzer() -> EmailAnalyzer:
    """Load or train the TF-IDF classifier once per Streamlit server process."""
    model = EmailClassifierModel.load_or_train(DEFAULT_MODEL_PATH)
    return EmailAnalyzer(model=model)


def badge_html(label: str, color: str) -> str:
    """Render an inline pill badge."""
    return (
        f'<span style="background-color:{color};color:#ffffff;padding:2px 10px;'
        f'border-radius:999px;font-size:0.8rem;font-weight:600;display:inline-block;'
        f'margin-right:6px;">{label}</span>'
    )


def render_analysis_card(item: EmailAnalysis, expanded: bool = True) -> None:
    """Render a detailed classification, priority, and summary card for one email."""
    cat_color = CATEGORY_COLORS.get(item.category, "#374151")
    prio_color = PRIORITY_COLORS.get(item.priority, "#374151")

    header = f"[{item.priority} · {item.priority_score}/100] [{item.category} · {item.confidence * 100:.0f}%] {item.subject}"
    with st.expander(header, expanded=expanded):
        st.markdown(
            badge_html(f"Category: {item.category}", cat_color)
            + badge_html(f"Priority: {item.priority} ({item.priority_score}/100)", prio_color)
            + badge_html(f"Confidence: {item.confidence * 100:.1f}%", "#1f2937"),
            unsafe_allow_html=True,
        )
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
    if "analyzed_emails" not in st.session_state:
        st.session_state.analyzed_emails = []
    if "draft_subject" not in st.session_state:
        st.session_state.draft_subject = ""
    if "draft_sender" not in st.session_state:
        st.session_state.draft_sender = ""
    if "draft_body" not in st.session_state:
        st.session_state.draft_body = ""
    if "imap_config" not in st.session_state:
        st.session_state.imap_config = None
    if "imap_folders" not in st.session_state:
        st.session_state.imap_folders = ["INBOX"]


def add_results(results: list[EmailAnalysis], replace: bool = False) -> None:
    """Store analyzed emails in session state and sort by priority score descending."""
    if replace:
        combined = list(results)
    else:
        combined = list(results) + list(st.session_state.analyzed_emails)
    combined.sort(key=lambda r: (r.priority_score, r.confidence), reverse=True)
    st.session_state.analyzed_emails = combined


def sync_live_inbox(
    analyzer: EmailAnalyzer,
    config: IMAPConfig,
    replace: bool = True,
) -> tuple[bool, str]:
    """Fetch emails via IMAP and classify/prioritize/summarize them."""
    try:
        raw_emails = fetch_emails_imap(config)
    except imaplib.IMAP4.error as exc:
        return False, f"IMAP authentication or protocol error: {exc}"
    except Exception as exc:
        return False, f"Could not connect to IMAP server: {exc}"

    if not raw_emails:
        filter_label = "unread " if config.unread_only else ""
        return True, f"Connected to `{config.folder}` — no {filter_label}emails found."

    results = analyzer.analyze_batch(raw_emails)
    add_results(results, replace=replace)
    st.session_state.latest_result = results[0]
    st.session_state.imap_config = config
    return True, f"Fetched and classified **{len(results)}** email(s) from `{config.folder}`."


def main() -> None:
    st.set_page_config(
        page_title="AI-Powered Email Classifier",
        page_icon="📧",
        layout="wide",
    )
    init_session_state()
    analyzer = get_analyzer()

    st.title("AI-Powered Email Classifier & Live Inbox Triage")
    st.caption(
        "Connect your email inbox via IMAP (or paste/upload emails) to classify into Spam, Important, "
        "Academic, or Personal, assign priority levels, and generate summaries."
    )

    # --- Sidebar ---
    with st.sidebar:
        st.header("Inbox & Model Controls")

        active_config: IMAPConfig | None = st.session_state.imap_config
        if active_config is not None:
            st.success(f"Connected: {active_config.username}")
            st.caption(f"Server: {active_config.host} · Folder: {active_config.folder}")
            if st.button("Sync Inbox Now", type="primary", width="stretch"):
                with st.spinner("Syncing emails from your inbox..."):
                    ok, msg = sync_live_inbox(analyzer, active_config, replace=True)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
            if st.button("Disconnect Account", width="stretch"):
                st.session_state.imap_config = None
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
            st.success("Model retrained and saved.")
            st.rerun()

        st.divider()
        st.subheader("Quick Demo Actions")
        if st.button("Load Demo Inbox (8 Emails)", width="stretch"):
            demo_results = analyzer.analyze_batch(SAMPLE_EMAILS)
            st.session_state.analyzed_emails = demo_results
            st.session_state.latest_result = demo_results[0]
            st.success(f"Loaded and analyzed {len(demo_results)} sample emails.")

        if st.button("Clear Analyzed Inbox", width="stretch"):
            st.session_state.analyzed_emails = []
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

    tab_live, tab_analyze, tab_dashboard, tab_insights = st.tabs(
        [
            "Connect Live Inbox",
            "Manual & Batch Input",
            "Triage Dashboard",
            "Model & TF-IDF Insights",
        ]
    )

    # --- Tab 1: Live IMAP Email Connection ---
    with tab_live:
        col_conn, col_live_preview = st.columns([1.1, 1], gap="large")

        with col_conn:
            st.subheader("Connect Your Email Account (Read-Only IMAP)")
            st.write(
                "Connect directly to Gmail, Outlook, Yahoo, iCloud, or any IMAP mailbox. "
                "Your credentials stay in memory for this session only and are never saved to disk."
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
                placeholder="16-character Google App Password (recommended)",
            )

            f_col1, f_col2 = st.columns([2, 1])
            folder_choice = f_col1.selectbox(
                "Mailbox Folder",
                options=st.session_state.imap_folders,
                index=0,
            )
            if f_col2.button("Load Folders", width="stretch"):
                try:
                    folders = list_imap_folders(imap_host, imap_port, email_user, email_pass)
                    st.session_state.imap_folders = folders
                    st.success(f"Found {len(folders)} folder(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not list folders: {exc}")

            opt1, opt2, opt3 = st.columns([1, 1, 1.4])
            unread_only = opt1.checkbox("Unread only", value=True)
            replace_existing = opt2.checkbox("Replace current list", value=True)
            fetch_limit = opt3.slider("Max emails", min_value=1, max_value=50, value=15)

            if st.button("Connect & Classify Inbox", type="primary", width="stretch"):
                config = IMAPConfig(
                    host=imap_host,
                    port=imap_port,
                    username=email_user,
                    password=email_pass,
                    folder=folder_choice,
                    unread_only=unread_only,
                    limit=fetch_limit,
                )
                with st.spinner("Connecting over TLS and classifying your emails..."):
                    ok, msg = sync_live_inbox(analyzer, config, replace=replace_existing)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            with st.expander("How to connect Gmail, Outlook, or Yahoo"):
                st.markdown(
                    """
                    - **Gmail**: Enable 2-Step Verification on your Google Account, then create a **16-character App Password** under *Security → App passwords* and paste it above (`imap.gmail.com`, port `993`). Make sure IMAP is enabled in Gmail settings.
                    - **Outlook / Office 365**: Use `outlook.office365.com`, port `993` (or an App Password if 2FA is enabled; note some corporate Microsoft 365 tenants restrict basic IMAP auth).
                    - **Yahoo / iCloud**: Generate an App-Specific Password in your account security settings.
                    - **Unread Safety**: This app opens folders with `readonly=True`, so fetching and classifying your emails will **not** mark unread emails as read.
                    """
                )

        with col_live_preview:
            st.subheader("Top Prioritized Email")
            if st.session_state.analyzed_emails:
                top_email = st.session_state.analyzed_emails[0]
                render_analysis_card(top_email, expanded=True)
                if len(st.session_state.analyzed_emails) > 1:
                    st.info(
                        f"Showing the highest-priority email out of **{len(st.session_state.analyzed_emails)}** "
                        "analyzed emails. Open the **Triage Dashboard** tab to inspect all emails, charts, and CSV export."
                    )
            else:
                st.info(
                    "Connect your account on the left (or click **Load Demo Inbox (8 Emails)** in the sidebar) "
                    "to classify and prioritize your inbox."
                )

    # --- Tab 2: Manual Single & Batch Email Input ---
    with tab_analyze:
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
                        add_results([result])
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
                    st.success(f"Analyzed {len(batch_results)} uploaded email(s). Check the Triage Dashboard tab!")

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

    # --- Tab 3: Triage Dashboard ---
    with tab_dashboard:
        all_results: list[EmailAnalysis] = st.session_state.analyzed_emails
        if not all_results:
            st.info(
                "No emails analyzed yet. Connect your inbox in **Connect Live Inbox**, submit an email in "
                "**Manual & Batch Input**, or click **Load Demo Inbox (8 Emails)** in the sidebar."
            )
        else:
            filtered = [
                r
                for r in all_results
                if r.category in selected_categories and r.priority in selected_priorities
            ]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Emails Shown", f"{len(filtered)} / {len(all_results)}")
            high_prio = sum(1 for r in filtered if r.priority in ("Critical", "High"))
            k2.metric("Critical / High Priority", high_prio)
            spam_count = sum(1 for r in filtered if r.category == "Spam")
            k3.metric("Spam Detected", spam_count)
            avg_conf = (sum(r.confidence for r in filtered) / len(filtered) * 100) if filtered else 0.0
            k4.metric("Avg Confidence", f"{avg_conf:.1f}%")

            if filtered:
                flat_df = pd.DataFrame([r.to_flat_dict() for r in filtered])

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
                for idx, item in enumerate(filtered):
                    render_analysis_card(item, expanded=(idx < 2))
            else:
                st.warning("No emails match the current sidebar filters.")

    # --- Tab 4: Model & TF-IDF Insights ---
    with tab_insights:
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
