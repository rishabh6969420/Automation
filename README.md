# Email Classifier

An interactive email triage application built with **Python**, **Scikit-learn**, **TF-IDF**, and **Streamlit** that connects directly to your email inbox via **read-only IMAP** (or accepts manual/CSV input), classifies emails into **Spam**, **Important**, **Academic**, or **Personal**, assigns **Priority Levels** (`Critical`, `High`, `Medium`, `Low`), generates **extractive summaries** with action items, and manages **Subscriptions & Auto-Trash** (keeping OTP/code emails safe).

## Features

- **Live & Historical Inbox Connection (IMAP)**: Connect directly to **Gmail**, **Outlook / Office 365**, **Yahoo Mail**, **iCloud**, or any custom IMAP server in read-only mode (`readonly=True`, preserving unread status) to fetch and classify **both new and old emails** (`All`, `Unread only`, or `Read / Old only`) with date-range filtering and older-batch pagination.
- **Subscriptions & Auto-Trash (OTP/Code Safe)**: Detects subscribed apps and newsletters (`List-Unsubscribe`, `List-Id`, body links), supports 1-click RFC 8058 unsubscribe + direct unsubscribe links, moves all non-OTP emails from unsubscribed/blocked senders straight to Trash/Bin, and automatically protects any email containing `otp`, `code`, `passcode`, `2fa`, or verification terms.
- **TF-IDF + Logistic Regression Classifier**: Classifies emails into `Spam`, `Important`, `Academic`, or `Personal` with confidence scores and top contributing TF-IDF keywords.
- **Priority Assignment Engine**: Scores emails from `0–100` (`Critical`, `High`, `Medium`, `Low`) using category priors, urgency cues, deadlines, and security signals while suppressing Spam to `Low`.
- **Extractive Email Summarizer**: Uses sentence-level TF-IDF scoring plus positional and deadline weighting to produce concise summaries and extract action items.
- **Streamlit Triage Dashboard**:
  - Live IMAP sync + sidebar "Sync Inbox Now" button.
  - Single-email structured form, raw email (`From:` / `Subject:`) parser, and batch `.csv` / `.txt` / `.eml` upload.
  - Interactive category/priority filters, KPI metrics, distribution charts, and CSV export.
  - Model evaluation tab with accuracy, 5-fold cross-validation, confusion matrix, and top learned TF-IDF features per class.

## Connecting Gmail (Recommended Setup)

1. Enable **2-Step Verification** on your Google Account.
2. Create a **16-character App Password** under Google Account → *Security* → *App passwords*.
3. Ensure IMAP is enabled in Gmail settings.
4. In the **Connect Live Inbox** tab of the dashboard, select **Gmail**, enter your email address and App Password, and click **Connect & Classify Inbox**.

> Credentials are kept only in Streamlit session memory and are never written to disk.

## Project Structure

- `app.py` — Streamlit web dashboard
- `src/email_classifier/imap_client.py` — Read-only IMAP client, MIME header decoder, and HTML-to-text body parser
- `src/email_classifier/data.py` — Curated labeled email dataset, sample inbox, and text parsing helpers
- `src/email_classifier/model.py` — Scikit-learn TF-IDF + Logistic Regression pipeline, evaluation, and persistence
- `src/email_classifier/priority.py` — Rule + confidence-based priority assignment (`Critical` / `High` / `Medium` / `Low`)
- `src/email_classifier/summarizer.py` — TF-IDF extractive email summarizer & action-item extractor
- `src/email_classifier/analyzer.py` — Unified analysis service for single emails, raw text, and batches
- `sample_emails.csv` — Sample CSV for testing batch uploads
- `tests/` — Automated pytest suite (classifier, priority, summarizer, IMAP parsing/mocking, and Streamlit `AppTest`)

## Quick Start

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Run automated tests:

```powershell
pytest -v
```
