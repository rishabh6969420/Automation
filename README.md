# AI-Powered Email Classifier

An interactive email triage application built with **Python**, **Scikit-learn**, **TF-IDF**, and **Streamlit** that classifies incoming emails into **Spam**, **Important**, **Academic**, or **Personal**, assigns **Priority Levels** (`Critical`, `High`, `Medium`, `Low`), generates **extractive summaries** with action items, and visualizes results on an interactive dashboard.

## Features

- **TF-IDF + Logistic Regression Classifier**: Classifies emails into `Spam`, `Important`, `Academic`, or `Personal` with confidence scores and top contributing TF-IDF keywords.
- **Priority Assignment Engine**: Scores emails from `0–100` (`Critical`, `High`, `Medium`, `Low`) using category priors, urgency cues, deadlines, and security signals while suppressing Spam to `Low`.
- **Extractive Email Summarizer**: Uses sentence-level TF-IDF scoring plus positional and deadline weighting to produce concise summaries and extract action items.
- **Streamlit Triage Dashboard**:
  - Single-email structured form, raw email (`From:` / `Subject:`) parser, and batch `.csv` / `.txt` / `.eml` upload.
  - Interactive category/priority filters, KPI metrics, distribution charts, and CSV export.
  - Model evaluation tab with accuracy, 5-fold cross-validation, confusion matrix, and top learned TF-IDF features per class.

## Project Structure

- `app.py` — Streamlit web dashboard
- `src/email_classifier/data.py` — Curated labeled email dataset, sample inbox, and text parsing helpers
- `src/email_classifier/model.py` — Scikit-learn TF-IDF + Logistic Regression pipeline, evaluation, and persistence
- `src/email_classifier/priority.py` — Rule + confidence-based priority assignment (`Critical` / `High` / `Medium` / `Low`)
- `src/email_classifier/summarizer.py` — TF-IDF extractive email summarizer & action-item extractor
- `src/email_classifier/analyzer.py` — Unified analysis service for single emails, raw text, and batches
- `sample_emails.csv` — Sample CSV for testing batch uploads
- `tests/test_classifier.py` — Automated pytest suite

## Quick Start

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Run automated tests:

```powershell
pytest -v
```
