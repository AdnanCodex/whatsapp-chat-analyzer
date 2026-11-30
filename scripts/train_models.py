#!/usr/bin/env python3
"""
Train ML baselines for the WhatsApp Chat Analyzer (Phase 4).

Two lightweight TF-IDF + LogisticRegression baselines:
  1. Sentiment (3 classes) — Hinglish YouTube comments dataset.
  2. Emotion   (6 classes) — dair-ai/emotion dataset.

IMPORTANT CAVEAT (recorded in models/metrics.json too):
  Neither dataset is WhatsApp chat. The sentiment data is Hinglish
  YouTube comments; the emotion data is English social-media-style text.
  These are BASELINES, not WhatsApp-tuned models. Expect a domain gap
  when they are applied to real WhatsApp exports.

Run from the project root:
    .venv/bin/python scripts/train_models.py

Outputs:
    models/sentiment_model.pkl
    models/emotion_model.pkl
    models/metrics.json

Only row counts and metric numbers are printed — never example texts.
"""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "raw" / "secondary"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]  # sorted order used by sklearn
EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def build_pipeline() -> Pipeline:
    """TF-IDF (word 1-2 grams, capped vocab) + balanced LogisticRegression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=20_000,
                    lowercase=True,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def evaluate(y_true, y_pred, labels):
    """Return accuracy, macro-F1 and per-class precision/recall/F1."""
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        str(label): {
            "precision": round(report[str(label)]["precision"], 4),
            "recall": round(report[str(label)]["recall"], 4),
            "f1": round(report[str(label)]["f1-score"], 4),
            "support": int(report[str(label)]["support"]),
        }
        for label in labels
    }
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "per_class": per_class,
    }


def train_sentiment() -> dict:
    path = (
        DATA
        / "hinglish-youtube-sentiments-dataset"
        / "default"
        / "train"
        / "0000.parquet"
    )
    df = pd.read_parquet(path)
    X = df["comment"].astype(str)
    y = df["sentiment"].astype(str)
    print(f"[sentiment] loaded {len(df)} rows from {path.name}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[sentiment] train={len(X_train)} test={len(X_test)} (stratified 80/20)")

    t0 = time.time()
    model = build_pipeline()
    model.fit(X_train, y_train)
    train_secs = round(time.time() - t0, 1)

    y_pred = model.predict(X_test)
    metrics = evaluate(y_test, y_pred, sorted(y.unique()))
    joblib.dump(model, MODELS_DIR / "sentiment_model.pkl")

    result = {
        "task": "sentiment",
        "dataset": "Hinglish YouTube sentiments (3,190 comments; "
        "Negative 44.73% / Positive 31.13% / Neutral 24.14%)",
        "rows_used": int(len(df)),
        "held_out_split": "stratified 80/20 train/test split "
        f"(train={len(X_train)}, test={len(X_test)}, random_state=42)",
        "labels": sorted(y.unique()),
        "label_mapping": {label: i for i, label in enumerate(sorted(y.unique()))},
        "train_time_seconds": train_secs,
        "model_file": "sentiment_model.pkl",
        **metrics,
    }
    print(
        f"[sentiment] accuracy={metrics['accuracy']} macro-F1={metrics['macro_f1']} "
        f"({train_secs}s)"
    )
    return result


def train_emotion() -> dict:
    base = DATA / "emotion" / "split"
    train_df = pd.read_parquet(base / "train" / "0000.parquet")
    val_df = pd.read_parquet(base / "validation" / "0000.parquet")
    test_df = pd.read_parquet(base / "test" / "0000.parquet")
    print(
        f"[emotion] loaded train={len(train_df)} validation={len(val_df)} "
        f"test={len(test_df)} rows"
    )

    X_train, y_train = train_df["text"].astype(str), train_df["label"].astype(int)
    X_val, y_val = val_df["text"].astype(str), val_df["label"].astype(int)
    X_test, y_test = test_df["text"].astype(str), test_df["label"].astype(int)

    t0 = time.time()
    model = build_pipeline()
    model.fit(X_train, y_train)
    train_secs = round(time.time() - t0, 1)

    y_pred_test = model.predict(X_test)
    metrics = evaluate(y_test, y_pred_test, list(range(6)))
    y_pred_val = model.predict(X_val)
    val_metrics = evaluate(y_val, y_pred_val, list(range(6)))
    joblib.dump(model, MODELS_DIR / "emotion_model.pkl")

    result = {
        "task": "emotion",
        "dataset": "dair-ai/emotion (train 16,000 / validation 2,000 / test 2,000; "
        "joy 33.51%, surprise 3.58% — imbalanced)",
        "rows_used": int(len(train_df)),
        "held_out_split": "trained on the provided train split (16,000 rows); "
        f"evaluated on the provided test split ({len(test_df)} rows); "
        f"validation split ({len(val_df)} rows) also reported",
        "labels": EMOTION_LABELS,
        "label_mapping": {name: i for i, name in enumerate(EMOTION_LABELS)},
        "train_time_seconds": train_secs,
        "model_file": "emotion_model.pkl",
        "validation": {
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "per_class": val_metrics["per_class"],
        },
        **metrics,
    }
    print(
        f"[emotion] test accuracy={metrics['accuracy']} macro-F1={metrics['macro_f1']} | "
        f"validation accuracy={val_metrics['accuracy']} "
        f"macro-F1={val_metrics['macro_f1']} ({train_secs}s)"
    )
    return result


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sentiment = train_sentiment()
    emotion = train_emotion()

    metrics = {
        "generated_by": "scripts/train_models.py",
        "random_state": RANDOM_STATE,
        "model": "TF-IDF (word ngrams 1-2, max_features=20000, sublinear_tf) "
        "+ LogisticRegression (class_weight='balanced', max_iter=1000)",
        "caveat": "BASELINES ONLY — domain mismatch: the sentiment data is "
        "Hinglish YouTube comments and the emotion data is English "
        "social-media-style text; neither is WhatsApp chat. These models "
        "were NOT trained or tuned on WhatsApp exports, so accuracy on "
        "real WhatsApp messages will differ (likely lower). Do not present "
        "these numbers as WhatsApp-chat accuracy.",
        "total_train_time_seconds": round(time.time() - t0, 1),
        "sentiment": sentiment,
        "emotion": emotion,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ===")
    print(
        f"sentiment: accuracy={sentiment['accuracy']} "
        f"macro-F1={sentiment['macro_f1']} "
        f"(test n={sentiment['per_class']['Negative']['support'] + sentiment['per_class']['Neutral']['support'] + sentiment['per_class']['Positive']['support']})"
    )
    print(
        f"emotion:   accuracy={emotion['accuracy']} "
        f"macro-F1={emotion['macro_f1']} (test n=2000)"
    )
    print(f"total time: {metrics['total_train_time_seconds']}s")
    print("saved: models/sentiment_model.pkl, models/emotion_model.pkl, models/metrics.json")


if __name__ == "__main__":
    main()
