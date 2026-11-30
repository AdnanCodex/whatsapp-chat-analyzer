"""Shared fixtures / paths for the WhatsApp Chat Analyzer pytest suite.

The work root is put on ``sys.path`` first so ``src.*`` and ``api.*``
import cleanly from plain test modules (no ``tests/__init__.py`` needed).
All tests use invented strings or counts only — never real message content.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ANDROID_FILE = ROOT / "data" / "raw" / "whatsapp-chat-data.txt"
KAMYA_FILE = ROOT / "data" / "raw" / "secondary" / "kamya" / "_chat.txt"
SAMPLE_FILE = ROOT / "data" / "sample_chat.txt"
METRICS_FILE = ROOT / "models" / "metrics.json"
SENTIMENT_MODEL = ROOT / "models" / "sentiment_model.pkl"
EMOTION_MODEL = ROOT / "models" / "emotion_model.pkl"
STREAMLIT_APP = ROOT / "streamlit_app.py"
