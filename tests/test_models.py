"""ML model tests: joblib loads, label sets, and metrics.json values.

Predictions are made on 3 short invented strings; only label-set
membership is asserted (never a specific label for a given string —
these are baseline models trained on other domains).
"""

import json

import joblib
import pytest

from conftest import EMOTION_MODEL, METRICS_FILE, SENTIMENT_MODEL

SENTIMENT_LABELS = {"Negative", "Neutral", "Positive"}
EMOTION_LABELS = {"sadness", "joy", "love", "anger", "fear", "surprise"}

# Short invented strings (not real chat content).
SAMPLE_TEXTS = [
    "I love this, it is wonderful and amazing",
    "I hate this, it is terrible and awful",
    "The meeting is at eleven tomorrow",
]


@pytest.fixture(scope="module")
def metrics():
    with open(METRICS_FILE, encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def sentiment_model():
    return joblib.load(SENTIMENT_MODEL)


@pytest.fixture(scope="module")
def emotion_model():
    return joblib.load(EMOTION_MODEL)


def test_sentiment_model_loads_and_predicts_within_label_set(sentiment_model):
    assert sentiment_model is not None
    preds = [str(p) for p in sentiment_model.predict(SAMPLE_TEXTS)]
    assert len(preds) == 3
    assert set(preds) <= SENTIMENT_LABELS


def test_emotion_model_loads_and_predicts_within_label_set(emotion_model, metrics):
    assert emotion_model is not None
    # Emotion classes are ints 0-5; map them via metrics.json label_mapping.
    label_map = {int(v): k for k, v in metrics["emotion"]["label_mapping"].items()}
    raw = list(emotion_model.predict(SAMPLE_TEXTS))
    assert len(raw) == 3
    mapped = [label_map[int(p)] for p in raw]
    assert set(mapped) <= EMOTION_LABELS


def test_metrics_json_sentiment_values(metrics):
    assert "accuracy" in metrics["sentiment"]
    assert "macro_f1" in metrics["sentiment"]
    assert metrics["sentiment"]["accuracy"] == pytest.approx(0.605, abs=1e-9)
    assert metrics["sentiment"]["macro_f1"] == pytest.approx(0.5797, abs=1e-9)
    assert metrics["sentiment"]["labels"] == ["Negative", "Neutral", "Positive"]


def test_metrics_json_emotion_values(metrics):
    assert "accuracy" in metrics["emotion"]
    assert "macro_f1" in metrics["emotion"]
    # Test-split numbers (validation accuracy 0.8785 is a different split).
    assert metrics["emotion"]["accuracy"] == pytest.approx(0.8715, abs=1e-9)
    assert metrics["emotion"]["macro_f1"] == pytest.approx(0.8346, abs=1e-9)
    assert metrics["emotion"]["labels"] == [
        "sadness", "joy", "love", "anger", "fear", "surprise",
    ]


def test_model_files_exist():
    assert SENTIMENT_MODEL.exists()
    assert EMOTION_MODEL.exists()
    assert METRICS_FILE.exists()
