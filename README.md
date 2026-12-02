<div align="center">

# WhatsApp Chat Analyzer

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-black?logo=vercel)](https://whatsapp-chat-analyzer-blond.vercel.app/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live-brightgreen?logo=github)](https://adnancodex.github.io/whatsapp-chat-analyzer/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python)](requirements.txt)

**Upload a WhatsApp chat export (.txt or .zip) and get instant insights — no message text is ever shown.**

Created by Muhammad Adnan

[Try the live demo](https://whatsapp-chat-analyzer-blond.vercel.app/) · [EDA findings](reports/eda/EDA_SUMMARY.md)

![WhatsApp Chat Analyzer demo — upload screen](docs/demo-screenshot.png)

</div>

## Features

| Area | What you get |
|---|---|
| Overview | Total messages, words, media, links, active days, longest active streak |
| Activity | Timeline, busiest hours and weekdays, 7×24 heatmap |
| Members | Most active members and per-member stats |
| Words | Word cloud and most common words (top 20) |
| Emoji | Most used emoji |
| Sentiment and Emotion | Trained models when available, rule-based fallback, labelled honestly |
| Links and length | Shared domains and message-length stats |
| Member Engagement | Engagement score, reply reliability, catalyst rate, conversation starters |
| Person Psychology | Rule-based personality type per member (26 types), trait badges and patterns |
| Export | PDF report or per-user CSV summary, counts only |

## Quick start

1. Export a chat from WhatsApp: open a chat → ⋮ → More → Export chat → Without media.
2. Open the [live demo](https://whatsapp-chat-analyzer-blond.vercel.app/) and drop the exported `.txt` file (or a `.zip` containing it).
3. Explore the dashboard. Try `data/sample_chat.txt` first — a small synthetic chat made for testing.

## What the EDA found

Measured on a real 13,655-message group export (Jan–Oct 2020). Full findings in [`reports/eda/EDA_SUMMARY.md`](reports/eda/EDA_SUMMARY.md).

| Metric | Value |
|---|---|
| Messages parsed | 13,655 |
| Senders | 154 |
| Peak day | 2020-09-13 — 504 messages |
| Peak hour | 21:00 |
| Top emoji | 😂 — 1,896 of 4,557 clusters (41.6%) |
| Media / deleted | 687 / 311 |
| Roman Hinglish | 10.9% of text messages |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # tests only
```

Preprocessing pipeline (multi-format parser, anonymisation, parse report):

```bash
python -m src.preprocessor data/raw/whatsapp-chat-data.txt
python -m src.preprocessor data/sample_chat.txt --no-anonymise
```

FastAPI backend (http://localhost:8000, docs at /docs):

```bash
uvicorn api.main:app --port 8000
```

Streamlit dashboard (http://localhost:8501):

```bash
streamlit run streamlit_app.py
```

Tests (54 tests: parser, API, models, Streamlit):

```bash
python -m pytest tests/ -q
```

The pipeline and EDA scripts expect the primary export at `data/raw/whatsapp-chat-data.txt`. That file is not in this repository — see [`data/README.md`](data/README.md) for the dataset sources.

## Models

TF-IDF + Logistic Regression baselines, trained on the local secondary datasets. Metrics are held-out scores on each model's own dataset, not WhatsApp-chat accuracy.

| Model | Data | Held-out score |
|---|---|---|
| Sentiment (3 classes) | Hinglish YouTube comments, 3,190 rows | Accuracy 0.605, macro F1 0.580 |
| Emotion (6 classes) | dair-ai/emotion, 16,000 train / 2,000 test | Accuracy 0.872, macro F1 0.835 |

Retrain with `python scripts/train_models.py` after installing `requirements-dev.txt` as well (Parquet support for the training datasets lives there, keeping the runtime install smaller). Models and full per-class metrics are in `models/`. The app and API use the trained models when they load and fall back to a rule-based lexicon otherwise, labelled honestly in each response.

## Privacy and security

- Chats never leave your device in the browser demo — everything runs locally. A person without the `.txt` file has no server copy, account, URL or API endpoint from which to fetch someone else's chat.
- The browser demo is locked down with a Content Security Policy (`connect-src 'none'` and `script-src-attr 'none'`), no external scripts, a local jsPDF 4.2.1 bundle protected by Subresource Integrity, no-referrer metadata, download blob revocation and in-memory state wipe on page hide.
- Vercel serves additional security headers (CSP with `frame-ancestors 'none'`, COEP/COOP/CORP, `nosniff`, Referrer-Policy, Permissions-Policy, X-Frame-Options, HSTS and no-store HTML responses). Vercel system DDoS mitigations are active, with Firewall Bot Protection set to Challenge, a per-IP rate-limit rule and write-method denial for the static demo; the OWASP managed ruleset is not enabled because it requires an Enterprise plan. GitHub Pages uses the in-page CSP, referrer and SRI protections.
- The optional API keeps anonymised uploads only in memory for 30 minutes, caps stored uploads, supports immediate deletion by upload id, returns no-store security headers, rate limits abusive traffic, rejects oversized uploads before parsing, bounds concurrent parsing, and loads trained model pickles only after SHA-256 verification.
- The overall PDF member table no longer includes a Predicted type column or a not-enough-data person-type category; it follows the earlier activity, style and sentiment report layout.
- No message content is displayed or exported anywhere; reports contain counts and statistics only.
- Personality insights are rule-based, not a clinical psychological assessment.
- Real chat exports are never committed to this repository (see [`data/README.md`](data/README.md)).
- See [`SECURITY.md`](SECURITY.md) for the security model, controls and residual risks.

## Repository structure

```text
whatsapp-chat-analyzer/
├── index.html                    Browser demo (served by GitHub Pages and Vercel)
├── assets/
│   └── jspdf-4.2.1.umd.min.js    jsPDF 4.2.1, bundled locally for PDF export
├── streamlit_app.py              Streamlit dashboard
├── src/
│   ├── preprocessor.py           Phase 4 pipeline: multi-format parser, anonymisation
│   ├── eda.py                    EDA pipeline for the primary chat export
│   └── eda_secondary.py          EDA for the secondary (sentiment / emotion) datasets
├── api/
│   ├── main.py                   FastAPI app: upload, stats, CSV export
│   └── analysis.py               Word, emoji, engagement and sentiment helpers
├── models/
│   ├── sentiment_model.pkl       Trained sentiment baseline
│   ├── emotion_model.pkl         Trained emotion baseline
│   └── metrics.json              Measured held-out metrics
├── scripts/
│   ├── train_models.py           Trains both baselines
│   ├── security_checks.py        Verifies demo security posture
│   └── build_notebook.py         Builds EDA.ipynb from the EDA scripts
├── tests/
│   ├── test_preprocessor.py      Parser cases and end-to-end file tests
│   ├── test_api.py               API endpoints and no-message-text checks
│   ├── test_models.py            Model load and metrics checks
│   └── test_streamlit.py         Streamlit compile and import checks
├── notebooks/
│   └── EDA.ipynb                 Exploratory data analysis notebook
├── reports/
│   └── eda/
│       ├── EDA_SUMMARY.md        Full EDA findings
│       ├── eda_stats.json        Measured EDA statistics
│       ├── secondary_datasets.json
│       └── charts/               10 EDA charts (PNG)
├── docs/
│   └── demo-screenshot.png       Demo upload screen
├── data/
│   ├── README.md                 Dataset notes — real data is never committed
│   └── sample_chat.txt           Small synthetic chat for testing
├── requirements.txt
├── requirements-dev.txt
├── SECURITY.md                   Security model, controls and residual risks
├── vercel.json                   Static deploy + security headers
└── README.md
```

## Project status

| Phase | Status |
|---|---|
| 1. Research | Done — see `reports/eda/EDA_SUMMARY.md` |
| 2. Datasets | Done — see `reports/eda/secondary_datasets.json` |
| 3. EDA | Done — see `notebooks/EDA.ipynb` and `reports/eda/` |
| 4. Preprocessing | Done — see `src/preprocessor.py` |
| 5. Browser demo | Done — `index.html` |
| 6. Full app (Python / FastAPI / Streamlit) | Done — `api/`, `streamlit_app.py`, `models/` |
