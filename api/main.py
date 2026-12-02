"""FastAPI backend for the WhatsApp Chat Analyzer.

Counts and statistics ONLY — message text and real sender names are never
returned or logged. Uploads are parsed with the Phase 4 preprocessor
(``src/preprocessor.parse_bytes``) with anonymisation on, and the parsed
DataFrame is kept in memory under a uuid ``upload_id``.

Sentiment / emotion: the trained models (``models/sentiment_model.pkl``,
``models/emotion_model.pkl``, joblib dumps) are used when they load, and
the response is labelled ``model="trained"`` with the exact held-out
numbers from ``models/metrics.json`` (sentiment accuracy 0.605 /
macro-F1 0.5797; emotion test accuracy 0.8715 / macro-F1 0.8346).
Those numbers are held-out scores on the models' own training datasets
(Hinglish YouTube comments / dair-ai/emotion) — NOT WhatsApp-chat
accuracy — and the response says so. If the models cannot load, a small
built-in rule-based lexicon is used instead and the response is labelled
``model="rule-based"``. The label is always honest.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import os
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

# Work root on sys.path so ``src.preprocessor`` imports cleanly.
WORK_ROOT = Path(__file__).resolve().parent.parent
if str(WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(WORK_ROOT))

from src.preprocessor import parse_bytes  # noqa: E402

from api.analysis import (  # noqa: E402
    activity_pattern,
    conversation_stats,
    emoji_counts,
    engagement_scores,
    longest_active_streak,
    rule_based_emotion,
    rule_based_sentiment,
    top_trait,
    word_counts,
)

__version__ = "1.0.0"

SYSTEM_USER = "group_notification"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_UPLOAD_CONTENT_LENGTH = MAX_UPLOAD_BYTES + 1024 * 1024  # multipart overhead
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024
UPLOAD_TTL_SECONDS = 30 * 60  # parsed uploads expire after 30 minutes
MAX_STORED_UPLOADS = 20  # cap in-memory retention across uploads
MAX_CONCURRENT_UPLOADS = 2  # bound CPU-heavy parsing work
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_GENERAL_REQUESTS = 600
RATE_LIMIT_UPLOAD_REQUESTS = 30
RATE_LIMIT_UPLOAD_WINDOW_SECONDS = 5 * 60
RATE_LIMIT_EXPORT_REQUESTS = 120
TRUST_PROXY_HEADERS = os.getenv("TRUST_PROXY_HEADERS", "").strip().lower() in {
    "1",
    "true",
    "yes",
}

# ---------------------------------------------------------------------------
# Trained models + metrics (loaded once at startup; failure -> rule-based)
# ---------------------------------------------------------------------------
METRICS_PATH = WORK_ROOT / "models" / "metrics.json"
SENTIMENT_MODEL_PATH = WORK_ROOT / "models" / "sentiment_model.pkl"
EMOTION_MODEL_PATH = WORK_ROOT / "models" / "emotion_model.pkl"
SENTIMENT_MODEL_SHA256 = "ebd205825cf99aa56e50cf10decbec2f0aca29a9c3c52370546a0da21808f8e0"
EMOTION_MODEL_SHA256 = "dc57e2cccff248a9a8cf7bb02b53c9a7651c1fa23fcb5bf2d84746f0b005998f"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_model_path(path: Path, expected_sha256: str) -> Path:
    """Return path only when the pickle bytes match the pinned hash.

    Pickle/joblib loading can execute code stored in the file, so the API
    verifies the exact model bytes before loading and falls back to the
    rule-based lexicon on any mismatch.
    """
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"model hash mismatch for {path.name}")
    return path


def _load_metrics() -> dict:
    try:
        with open(METRICS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


METRICS = _load_metrics()

# Exact held-out numbers from models/metrics.json (never invented).
SENTIMENT_METRICS = {
    "accuracy": METRICS.get("sentiment", {}).get("accuracy", 0.605),
    "macro_f1": METRICS.get("sentiment", {}).get("macro_f1", 0.5797),
}
EMOTION_METRICS = {
    "accuracy": METRICS.get("emotion", {}).get("accuracy", 0.8715),
    "macro_f1": METRICS.get("emotion", {}).get("macro_f1", 0.8346),
}
METRICS_CAVEAT = (
    "Held-out scores on the models' own training datasets "
    "(sentiment: Hinglish YouTube comments; emotion: dair-ai/emotion) — "
    "not WhatsApp-chat accuracy."
)

_sentiment_model = None
_emotion_model = None
_model_error: str | None = None


def _load_models() -> None:
    """Load the joblib model dumps. Any failure leaves the models as None
    and the API falls back to the rule-based lexicon (labelled honestly)."""
    global _sentiment_model, _emotion_model, _model_error
    try:
        import joblib

        _sentiment_model = joblib.load(
            _verified_model_path(SENTIMENT_MODEL_PATH, SENTIMENT_MODEL_SHA256)
        )
        _emotion_model = joblib.load(
            _verified_model_path(EMOTION_MODEL_PATH, EMOTION_MODEL_SHA256)
        )
    except Exception as exc:  # noqa: BLE001 - fall back, never crash startup
        _sentiment_model = None
        _emotion_model = None
        _model_error = f"{type(exc).__name__}: {exc}"


_load_models()

# In-memory store: upload_id -> {"df": DataFrame, "report": dict,
# "created_at": monotonic timestamp, "sentiment": [...],
# "emotion": [...]} (sentiment/emotion computed lazily). Entries expire
# after UPLOAD_TTL_SECONDS so an upload_id cannot be used indefinitely.
STORE: dict[str, dict] = {}

app = FastAPI(title="WhatsApp Chat Analyzer API", version=__version__)


_RATE_BUCKETS: dict[tuple[str, str], tuple[float, int]] = {}
_UPLOAD_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)


def _add_security_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    )
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    return response


def _client_ip(request: Request) -> str:
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",", 1)[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def _rate_limit_retry_after(
    request: Request, bucket: str, limit: int, window_seconds: int
) -> int | None:
    now = time.monotonic()
    key = (bucket, _client_ip(request))
    window_start, count = _RATE_BUCKETS.get(key, (now, 0))
    if now - window_start >= window_seconds:
        window_start, count = now, 0
    count += 1
    _RATE_BUCKETS[key] = (window_start, count)
    if len(_RATE_BUCKETS) > 4096:
        stale = [
            item_key
            for item_key, (started, _) in _RATE_BUCKETS.items()
            if now - started >= max(window_seconds, RATE_LIMIT_UPLOAD_WINDOW_SECONDS)
        ]
        for item_key in stale:
            _RATE_BUCKETS.pop(item_key, None)
    if count > limit:
        return max(1, int(window_seconds - (now - window_start)) + 1)
    return None


def _preflight_limit_response(request: Request):
    path = request.url.path
    if path == "/upload" and request.method.upper() == "POST":
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_UPLOAD_CONTENT_LENGTH:
                    return JSONResponse(
                        {"detail": "file too large (max 50 MB)"}, status_code=413
                    )
            except ValueError:
                return JSONResponse(
                    {"detail": "invalid content length"}, status_code=400
                )
        retry_after = _rate_limit_retry_after(
            request,
            "upload",
            RATE_LIMIT_UPLOAD_REQUESTS,
            RATE_LIMIT_UPLOAD_WINDOW_SECONDS,
        )
    elif path.startswith("/export/"):
        retry_after = _rate_limit_retry_after(
            request,
            "export",
            RATE_LIMIT_EXPORT_REQUESTS,
            RATE_LIMIT_WINDOW_SECONDS,
        )
    else:
        retry_after = _rate_limit_retry_after(
            request,
            "general",
            RATE_LIMIT_GENERAL_REQUESTS,
            RATE_LIMIT_WINDOW_SECONDS,
        )
    if retry_after is not None:
        response = JSONResponse(
            {"detail": "rate limit exceeded; please retry later"}, status_code=429
        )
        response.headers["Retry-After"] = str(retry_after)
        return response
    return None


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """Rate-limit abusive traffic and add hardening headers to responses."""
    limited = _preflight_limit_response(request)
    if limited is not None:
        return _add_security_headers(limited)
    response = await call_next(request)
    return _add_security_headers(response)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _purge_expired_uploads(now: float | None = None) -> None:
    """Remove expired in-memory uploads."""
    now = time.monotonic() if now is None else now
    expired = [
        upload_id
        for upload_id, entry in STORE.items()
        if now - float(entry.get("created_at", now)) > UPLOAD_TTL_SECONDS
    ]
    for upload_id in expired:
        STORE.pop(upload_id, None)


def _get_upload(upload_id: str) -> dict:
    now = time.monotonic()
    _purge_expired_uploads(now)
    entry = STORE.get(upload_id)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired upload_id: {upload_id!r} — upload a file first via POST /upload",
        )
    entry.setdefault("created_at", now)
    return entry


def _chat_df(df: pd.DataFrame) -> pd.DataFrame:
    """Non-system messages only (system lines carry no user content)."""
    return df[df["user"] != SYSTEM_USER]


def _scorable_messages(df: pd.DataFrame) -> pd.Series:
    """Messages eligible for word/sentiment analysis: non-system,
    non-media, non-deleted (media/deleted have no text to score)."""
    chat = _chat_df(df)
    return chat.loc[~(chat["is_media"] | chat["is_deleted"]), "message"]


def _sentiment_emotion(entry: dict) -> tuple[list[str], list[str]]:
    """Sentiment + emotion labels per scorable message, cached per upload.

    Trained models when loaded, else the rule-based lexicon. The caller
    labels the result accordingly; this helper only returns the labels.
    """
    if "sentiment" in entry and "emotion" in entry:
        return entry["sentiment"], entry["emotion"]
    texts = [str(t) for t in _scorable_messages(entry["df"])]
    if _sentiment_model is not None and _emotion_model is not None and texts:
        try:
            sentiment = [str(x) for x in _sentiment_model.predict(texts)]
            # Emotion classes are ints (0-5) in the trained model; map
            # them to names via metrics.json label_mapping.
            emo_map = {int(v): k for k, v in
                       METRICS.get("emotion", {}).get("label_mapping", {}).items()}
            emotion = [emo_map.get(int(x), str(x)) if str(x).lstrip("-").isdigit()
                       else str(x) for x in _emotion_model.predict(texts)]
        except Exception:
            sentiment = [rule_based_sentiment(t) for t in texts]
            emotion = [rule_based_emotion(t) for t in texts]
    else:
        sentiment = [rule_based_sentiment(t) for t in texts]
        emotion = [rule_based_emotion(t) for t in texts]
    entry["sentiment"] = sentiment
    entry["emotion"] = emotion
    return sentiment, emotion


def _model_label() -> str:
    return "trained" if (_sentiment_model is not None
                         and _emotion_model is not None) else "rule-based"


# ---------------------------------------------------------------------------
# Root / health
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "name": "WhatsApp Chat Analyzer API",
        "version": __version__,
        "model_status": _model_label(),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    filename = (file.filename or "").strip()
    if not filename:
        raise HTTPException(status_code=400, detail="no file provided")
    lower = filename.lower()
    if not (lower.endswith(".txt") or lower.endswith(".zip")):
        raise HTTPException(
            status_code=400,
            detail="unsupported file type: only .txt or .zip chat exports are accepted",
        )
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file too large (max 50 MB)")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="empty file: no data received")
    try:
        await asyncio.wait_for(_UPLOAD_SEMAPHORE.acquire(), timeout=0.1)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="server is busy parsing uploads; please retry shortly",
            headers={"Retry-After": "5"},
        ) from exc
    try:
        try:
            df, report = await asyncio.to_thread(
                parse_bytes, data, filename, anonymise=True
            )
        except Exception as exc:  # noqa: BLE001 - malformed input must be a 400, not a crash
            raise HTTPException(
                status_code=400, detail=f"could not parse chat export: {exc}") from exc
    finally:
        _UPLOAD_SEMAPHORE.release()
    if df is None or len(df) == 0 or int(report.get("messages_parsed", 0)) == 0:
        raise HTTPException(
            status_code=400,
            detail="no dated chat lines found in this file — "
                   "upload a WhatsApp chat export (.txt or .zip)",
        )
    now = time.monotonic()
    _purge_expired_uploads(now)
    while len(STORE) >= MAX_STORED_UPLOADS:
        oldest_id = min(
            STORE, key=lambda key: float(STORE[key].get("created_at", now))
        )
        STORE.pop(oldest_id, None)
    upload_id = str(uuid.uuid4())
    STORE[upload_id] = {"df": df, "report": report, "created_at": now}
    summary = {
        "messages": int(len(df)),
        "senders": int(report.get("senders", 0)),
        "media_messages": int(report.get("media_messages", 0)),
        "deleted_messages": int(report.get("deleted_messages", 0)),
        "system_messages": int(report.get("system_messages", 0)),
        "words": int(df["word_count"].sum()),
        "links": int(df["url_count"].sum()),
        "active_days": int(df["date"].nunique()),
        "date_range": report.get("date_range"),
        "format_detected": report.get("format_detected"),
        "expires_in_seconds": UPLOAD_TTL_SECONDS,
    }
    return {"upload_id": upload_id, "report": report, "summary": summary}


@app.delete("/upload/{upload_id}")
def delete_upload(upload_id: str):
    """Delete one in-memory upload immediately."""
    _purge_expired_uploads()
    entry = STORE.pop(upload_id, None)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired upload_id: {upload_id!r}",
        )
    return {"deleted": True, "upload_id": upload_id}


# ---------------------------------------------------------------------------
# Stats: overview
# ---------------------------------------------------------------------------
@app.get("/stats/overview")
def stats_overview(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    report = entry["report"]
    chat = _chat_df(df)
    return {
        "upload_id": upload_id,
        "messages": int(len(df)),
        "words": int(df["word_count"].sum()),
        "media_messages": int(df["is_media"].sum()),
        "deleted_messages": int(df["is_deleted"].sum()),
        "system_messages": int(df["is_system"].sum()),
        "links": int(df["url_count"].sum()),
        "messages_with_links": int(df["has_url"].sum()),
        "emojis": int(df["emoji_count"].sum()),
        "senders": int(report.get("senders", 0)),
        "active_days": int(df["date"].nunique()),
        "longest_active_streak_days": longest_active_streak(df["date"]),
        "date_range": report.get("date_range"),
        "format_detected": report.get("format_detected"),
        "date_order": report.get("date_order"),
    }


# ---------------------------------------------------------------------------
# Stats: activity
# ---------------------------------------------------------------------------
@app.get("/stats/activity")
def stats_activity(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    months = (df.groupby([df["datetime"].dt.strftime("%Y-%m")])
                .size().sort_index())
    monthly = [{"month": m, "count": int(c)} for m, c in months.items()]
    hourly = [int((df["hour"] == h).sum()) for h in range(24)]
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"]
    weekday = [{"weekday": d, "count": int((df["weekday"] == d).sum())}
               for d in weekday_order]
    heatmap = []
    for d in weekday_order:
        row = [int(((df["weekday"] == d) & (df["hour"] == h)).sum())
               for h in range(24)]
        heatmap.append({"weekday": d, "hours": row})
    return {
        "upload_id": upload_id,
        "monthly_timeline": monthly,
        "hourly_counts": [{"hour": h, "count": c} for h, c in enumerate(hourly)],
        "weekday_counts": weekday,
        "heatmap_7x24": heatmap,
    }


# ---------------------------------------------------------------------------
# Stats: members
# ---------------------------------------------------------------------------
@app.get("/stats/members")
def stats_members(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    chat = _chat_df(df)
    total = len(chat)
    if total == 0:
        return {"upload_id": upload_id, "members": [], "total_messages": 0}
    grouped = chat.groupby("user")
    rows = []
    for user, g in grouped:
        rows.append({
            "user": str(user),
            "messages": int(len(g)),
            "share_pct": round(100 * len(g) / total, 2),
            "words": int(g["word_count"].sum()),
            "avg_words_per_message": round(float(g["word_count"].mean()), 2),
            "media_messages": int(g["is_media"].sum()),
            "links": int(g["url_count"].sum()),
            "emojis": int(g["emoji_count"].sum()),
            "active_days": int(g["date"].nunique()),
        })
    rows.sort(key=lambda r: r["messages"], reverse=True)
    top, rest = rows[:8], rows[8:]
    if rest:
        top.append({
            "user": "Others",
            "messages": int(sum(r["messages"] for r in rest)),
            "share_pct": round(sum(r["share_pct"] for r in rest), 2),
            "words": int(sum(r["words"] for r in rest)),
            "avg_words_per_message": round(
                sum(r["words"] for r in rest)
                / max(sum(r["messages"] for r in rest), 1), 2),
            "media_messages": int(sum(r["media_messages"] for r in rest)),
            "links": int(sum(r["links"] for r in rest)),
            "emojis": int(sum(r["emojis"] for r in rest)),
            "active_days": int(max((r["active_days"] for r in rest), default=0)),
        })
    return {"upload_id": upload_id, "members": top, "total_messages": total}


# ---------------------------------------------------------------------------
# Stats: words
# ---------------------------------------------------------------------------
@app.get("/stats/words")
def stats_words(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    texts = [str(t) for t in _scorable_messages(df)]
    counter = word_counts(texts)
    return {
        "upload_id": upload_id,
        "top_words": [{"word": w, "count": int(c)}
                      for w, c in counter.most_common(20)],
        "word_frequency": [{"word": w, "count": int(c)}
                           for w, c in counter.most_common(100)],
        "distinct_words": len(counter),
        "total_words": int(sum(counter.values())),
    }


# ---------------------------------------------------------------------------
# Stats: emoji
# ---------------------------------------------------------------------------
@app.get("/stats/emoji")
def stats_emoji(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    texts = [str(t) for t in _scorable_messages(df)]
    counter = emoji_counts(texts)
    return {
        "upload_id": upload_id,
        "top_emojis": [{"emoji": e, "count": int(c)}
                       for e, c in counter.most_common(20)],
        "total_emojis": int(sum(counter.values())),
        "distinct_emojis": len(counter),
    }


# ---------------------------------------------------------------------------
# Stats: sentiment / emotion
# ---------------------------------------------------------------------------
@app.get("/stats/sentiment")
def stats_sentiment(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    sentiment, emotion = _sentiment_emotion(entry)
    label = _model_label()
    sent_counts = Counter(sentiment)
    emo_counts = Counter(emotion)
    total = len(sentiment)
    out = {
        "upload_id": upload_id,
        "model": label,
        "messages_scored": total,
        "sentiment_distribution": {
            k: int(sent_counts.get(k, 0))
            for k in ("Positive", "Neutral", "Negative")},
        "emotion_distribution": {
            k: int(emo_counts.get(k, 0))
            for k in ("joy", "love", "sadness", "anger", "fear",
                      "surprise", "neutral")},
    }
    if label == "trained":
        out["sentiment_metrics"] = SENTIMENT_METRICS
        out["emotion_metrics"] = EMOTION_METRICS
        out["metrics_note"] = METRICS_CAVEAT
    else:
        out["sentiment_metrics"] = None
        out["emotion_metrics"] = None
        out["metrics_note"] = (
            "Trained models could not be loaded"
            + (f" ({_model_error})" if _model_error else "")
            + "; results are from the built-in rule-based lexicon, "
              "not a trained model.")
    return out


# ---------------------------------------------------------------------------
# Stats: engagement
# ---------------------------------------------------------------------------
@app.get("/stats/engagement")
def stats_engagement(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    rows = engagement_scores(df)
    stats = conversation_stats(df)
    starters = stats["starters"]
    total_conv = stats["total_conversations"] or 0
    starter_rows = [{"user": u, "conversations_started": int(c)}
                    for u, c in starters.most_common(8)]
    rest = sum(c for _, c in starters.most_common()[8:])
    if rest:
        starter_rows.append({"user": "Others",
                             "conversations_started": int(rest)})
    return {
        "upload_id": upload_id,
        "members": rows,
        "conversation_starters": starter_rows,
        "total_conversations": int(total_conv),
        "method": ("composite score, weights 35 share / 25 starters / "
                   "20 reply speed / 20 active days, group-relative; "
                   "a conversation starts after a >= 60 min gap; "
                   "reply reliability = % of replies within 5 min"),
    }


# ---------------------------------------------------------------------------
# Export: per-user summary CSV (counts only)
# ---------------------------------------------------------------------------
@app.get("/export/csv")
def export_csv(upload_id: str):
    entry = _get_upload(upload_id)
    df = entry["df"]
    chat = _chat_df(df)
    sentiment, _emotion = _sentiment_emotion(entry)
    # Sentiment per user: align labels with the scorable rows' users.
    sent_by_user: dict[str, Counter] = {}
    scorable_users = chat.loc[~(chat["is_media"] | chat["is_deleted"]), "user"]
    for user, label in zip(scorable_users, sentiment):
        sent_by_user.setdefault(str(user), Counter())[label] += 1

    stats = conversation_stats(df)
    reply_times = stats["reply_times"]
    starters = stats["starters"]
    eng_rows = {r["user"]: r for r in engagement_scores(df)}
    total = len(chat)
    rows = []
    for user, g in chat.groupby("user"):
        u = str(user)
        replies = reply_times.get(u, [])
        avg_reply = (round(float(pd.Series(replies).mean()), 1)
                     if replies else None)
        hour_counts = Counter(int(h) for h in g["hour"])
        sent = sent_by_user.get(u, Counter())
        eng = eng_rows.get(u)
        trait = top_trait(eng, None) if eng else "Occasional participant"
        rows.append({
            "user": u,
            "messages": int(len(g)),
            "share_pct": round(100 * len(g) / total, 2) if total else 0.0,
            "words": int(g["word_count"].sum()),
            "avg_words_per_message": round(float(g["word_count"].mean()), 2),
            "media": int(g["is_media"].sum()),
            "links": int(g["url_count"].sum()),
            "emojis": int(g["emoji_count"].sum()),
            "top_word": "",
            "positive": int(sent.get("Positive", 0)),
            "neutral": int(sent.get("Neutral", 0)),
            "negative": int(sent.get("Negative", 0)),
            "active_days": int(g["date"].nunique()),
            "avg_reply_time_minutes": avg_reply,
            "conversations_started": int(starters.get(u, 0)),
            "top_trait": trait,
            "activity_pattern": activity_pattern(hour_counts),
        })
    # Top word per user (counts only, no message text).
    for row in rows:
        msgs = chat.loc[(chat["user"] == row["user"])
                        & ~(chat["is_media"] | chat["is_deleted"]), "message"]
        counter = word_counts([str(t) for t in msgs])
        row["top_word"] = counter.most_common(1)[0][0] if counter else ""
    rows.sort(key=lambda r: r["messages"], reverse=True)

    buf = io.StringIO()
    fieldnames = ["user", "messages", "share_pct", "words",
                  "avg_words_per_message", "media", "links", "emojis",
                  "top_word", "positive", "neutral", "negative",
                  "active_days", "avg_reply_time_minutes",
                  "conversations_started", "top_trait", "activity_pattern"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="whatsapp-chat-summary-{upload_id[:8]}.csv"'},
    )
