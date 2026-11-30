"""Phase 3 EDA — secondary datasets (summary-level only).

- Hugging Face: shae2977/hinglish-youtube-sentiments-dataset,
  dair-ai/emotion (config 'split' only; 'unsplit' 416k rows skipped).
- Kaggle Kamya chat dataset: one public direct-download attempt only.
- Sentiment140: NOT downloaded (305 MB); subsample plan recorded only.
"""
import json
import subprocess
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

BASE = Path(__file__).resolve().parent
RAW_SEC = BASE / "data" / "raw" / "secondary"
RAW_SEC.mkdir(parents=True, exist_ok=True)
OUT = BASE / "reports" / "eda" / "secondary_datasets.json"

api = HfApi()
report = {"huggingface": {}, "kaggle": {}, "not_downloaded": {}}


def describe_df(df, text_col, label_col=None):
    info = {
        "rows": int(len(df)),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns if int(df[c].isna().sum()) > 0},
    }
    if label_col and label_col in df.columns:
        vc = df[label_col].value_counts(dropna=False)
        info["label_balance"] = {str(k): int(v) for k, v in vc.items()}
        info["label_balance_pct"] = {str(k): round(100 * v / len(df), 2) for k, v in vc.items()}
    if text_col in df.columns:
        texts = df[text_col].dropna().astype(str)
        chars = texts.str.len()
        words = texts.str.split().str.len()
        info["text_length_chars"] = {
            "mean": round(float(chars.mean()), 2), "median": float(chars.median()),
            "min": int(chars.min()), "max": int(chars.max()),
        }
        info["text_length_words"] = {
            "mean": round(float(words.mean()), 2), "median": float(words.median()),
            "min": int(words.min()), "max": int(words.max()),
        }
        info["duplicate_texts"] = int(texts.duplicated().sum())
        info["empty_texts"] = int((texts.str.strip() == "").sum())
    return info


def fetch_hf(repo_id, keep_configs=None, text_col=None, label_col=None):
    entry = {"repo": repo_id, "status": "ok", "files": {}, "splits": {}}
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet")
        parquet = [f for f in files if f.endswith(".parquet")]
        entry["parquet_files_found"] = parquet
        for f in parquet:
            parts = f.split("/")
            config = parts[0] if len(parts) > 2 else "default"
            if keep_configs and config not in keep_configs:
                entry["files"][f] = "skipped (config not needed)"
                continue
            local = hf_hub_download(repo_id, f, repo_type="dataset",
                                    revision="refs/convert/parquet",
                                    local_dir=str(RAW_SEC / repo_id.split("/")[-1]))
            df = pd.read_parquet(local)
            split = parts[1] if len(parts) > 2 else parts[0]
            entry["splits"][f"{config}/{split}"] = describe_df(df, text_col, label_col)
            entry["files"][f] = "downloaded"
    except Exception as e:
        entry["status"] = f"FAILED: {type(e).__name__}: {e}"
    return entry


report["huggingface"]["hinglish_youtube_sentiment"] = fetch_hf(
    "shae2977/hinglish-youtube-sentiments-dataset",
    text_col="comment", label_col="sentiment")
report["huggingface"]["dair_ai_emotion"] = fetch_hf(
    "dair-ai/emotion", keep_configs={"split"},
    text_col="text", label_col="label")

# Kaggle: single public direct-download attempt (no credentials, no login)
kamya = {"repo": "kamyamehra/chat-dataset",
         "url": "https://www.kaggle.com/api/v1/datasets/download/kamyamehra/chat-dataset"}
try:
    r = subprocess.run(
        ["curl", "-sL", "-o", "/tmp/kamya_chat_dataset.zip", "-w", "%{http_code}:%{size_download}",
         kamya["url"]], capture_output=True, text=True, timeout=120)
    code, size = r.stdout.strip().split(":")
    kamya["http_status"] = code
    kamya["bytes_downloaded"] = int(size)
    if code == "200" and int(size) > 1000:
        kamya["status"] = "downloaded (unexpected without login)"
    else:
        kamya["status"] = ("BLOCKED: Kaggle requires login/API credentials for dataset "
                           "download; not attempted further, no credentials used.")
except Exception as e:
    kamya["status"] = f"FAILED: {type(e).__name__}: {e}"
report["kaggle"]["kamya_chat_dataset"] = kamya

report["not_downloaded"]["sentiment140"] = {
    "reason": "Deliberately not downloaded (305 MB). Subsample plan for training phase: "
              "balanced subsample of 50k-100k rows from the 1.6M-tweet file, "
              "TF-IDF + Logistic Regression / MultinomialNB / Linear SVM baseline.",
    "source": "https://www.kaggle.com/datasets/kazanova/sentiment140",
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(json.dumps(report, indent=2, ensure_ascii=False))
