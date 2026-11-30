# Data

Real WhatsApp chat exports are **never committed** to this repository. The
`data/` folder only holds documentation and a small synthetic sample.

## Layout (local only, not in git)

```text
data/
├── raw/
│   ├── whatsapp-chat-data.txt        Primary EDA export (real, private)
│   └── secondary/                    Sentiment / emotion datasets
└── processed/
    └── chat_parsed_anonymised.csv    Parsed primary export (13,655 rows)
```

Both `data/raw/` and `data/processed/` are git-ignored (see `.gitignore`).

## Datasets used in EDA

| Purpose | Dataset | Notes |
|---|---|---|
| Primary EDA | Tusharnankani WhatsApp export (GitHub, MIT) | Real college-group export, 13,655 messages, 154 senders |
| Parser test | Kamya Chat Dataset (Kaggle) | iOS bracket format, used to test parser robustness |
| Sentiment | Sentiment140 (subsample) + Hinglish YouTube Sentiments (Hugging Face) | 3,190 Hinglish rows measured |
| Emotion | dair-ai/emotion (Hugging Face) | 20,000 rows, 6 classes |

Full details: `reports/eda/EDA_SUMMARY.md` and `reports/eda/secondary_datasets.json`.

## Sample file

`sample_chat.txt` is a small **synthetic** chat written for testing the demo.
Names and messages are invented. Drop it into the demo upload to see the
dashboard without using a real chat.
