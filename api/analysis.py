"""Analysis helpers for the WhatsApp Chat Analyzer API.

Counts and statistics only — no message text is ever returned from here.
Word handling: URL stripping + a compact built-in English + Roman
Hinglish stopword list. Engagement: composite score, weights
35 share / 25 starters / 20 reply speed / 20 active days, group-relative.
Sentiment/emotion fallback: small built-in rule-based lexicon
(English + Hinglish + Urdu-script words); used only when the trained
models cannot load, and always labelled ``rule-based`` by the caller.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

# ---------------------------------------------------------------------------
# Stopwords (compact built-in list: English + Roman Hinglish)
# ---------------------------------------------------------------------------
STOPWORDS_EN = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "pm", "th", "st", "nd", "rd",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "like", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "yourself", "yourselves", "also", "get",
    "got", "one", "two", "ok", "okay", "yeah", "yes", "nope", "lol",
    "haha", "btw", "pls", "please", "thanks", "thank", "hi", "hello",
    "hey", "good", "morning", "night", "today", "tomorrow", "yesterday",
    "really", "much", "many", "let", "lets", "us", "know", "think",
    "going", "go", "come", "came", "see", "sure", "well", "actually",
    "maybe", "something", "anything", "everything", "nothing", "everyone",
    "someone", "anyone", "way", "time", "day", "days", "thing", "things",
    "im", "dont", "cant", "wont", "thats", "ive", "ill", "youre", "hes",
    "shes", "were", "theyre", "didnt", "doesnt", "isnt", "arent", "wasnt",
    "havent", "hasnt", "couldnt", "wouldnt", "shouldnt",
}

STOPWORDS_HINGLISH = {
    "aur", "hai", "hain", "ka", "ki", "ke", "ko", "se", "me", "mein",
    "main", "nahi", "nahin", "kya", "kyu", "kyun", "kab", "kahan",
    "kaise", "kaun", "yeh", "ye", "woh", "wo", "is", "us", "in", "un",
    "jo", "toh", "to", "bhi", "hi", "na", "ya", "yaar", "bhai", "acha",
    "accha", "theek", "theekh", "hai", "tha", "thi", "the", "hoga",
    "hogi", "honge", "kar", "kara", "karo", "kare", "karta", "karti",
    "karte", "kuch", "sab", "sabhi", "koi", "ek", "do", "teen", "mera",
    "meri", "mere", "tera", "teri", "tere", "uska", "uski", "uske",
    "apna", "apni", "apne", "tum", "tumhara", "tumhari", "aap", "hum",
    "humara", "humari", "hamara", "acha", "bura", "bohat", "bahut",
    "bht", "zyada", "kam", "ab", "abi", "abhi", "phir", "fir", "aur",
    "lekin", "magar", "par", "per", "liye", "saath", "sath", "bina",
    "andar", "bahar", "upar", "neeche", "pehle", "baad", "raha", "rahi",
    "rahe", "gaya", "gayi", "gaye", "aaya", "aayi", "aaye", "bolo",
    "bata", "batao", "sun", "suno", "dekho", "dekha", "lag", "raha",
    "chahiye", "matlab", "shayad", "bilkul", "thoda", "thode", "thodi",
    "aisa", "aisi", "aise", "waisa", "jaisa", "jaise", "itna", "itni",
    "utna", "bas", "sirf", "kuch", "kuchh", "han", "haan", "ji", "are",
    "arre", "oh", "oho", "uff", "hmm", "hmm", "acha", "wah", "wahh",
}

STOPWORDS = STOPWORDS_EN | STOPWORDS_HINGLISH

URL_RE = re.compile(r"https?://\S+")
BARE_URL_RE = re.compile(
    r"(?:www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\."
    r"(?:com|in|org|net|io|co|me|ly|gg|gl|mp|be|ai|dev|app|xyz|info|edu|gov|uk|us)\b\S*",
    re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\[(?:PHONE|EMAIL|NAME|HANDLE)\]")
USER_TOKEN_RE = re.compile(r"^user_\d+$", re.IGNORECASE)
# Word tokens: Latin letters (incl. accents) + Urdu/Arabic-script letters.
TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ\u0600-\u06FF\u0750-\u077F]+")

try:  # reuse the preprocessor's emoji-cluster regex when available
    from src.preprocessor import EMOJI_RE
except Exception:  # pragma: no cover - standalone fallback
    EMOJI_RE = re.compile(
        r"(?:[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        r"\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FAFF"
        r"\u2600-\u26FF\u2700-\u27BF\u2764\u2B50]"
        r"(?:\u200d[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
        r"\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF\u2600-\u26FF"
        r"\u2700-\u27BF\u2764\u2B50])*)")


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def tokenise(text: str) -> list[str]:
    """Lower-cased word tokens with URLs and anonymisation placeholders removed."""
    if not isinstance(text, str):
        return []
    cleaned = URL_RE.sub(" ", text)
    cleaned = BARE_URL_RE.sub(" ", cleaned)
    cleaned = PLACEHOLDER_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'")
    tokens = []
    for tok in TOKEN_RE.findall(cleaned):
        low = tok.lower()
        if low in STOPWORDS:
            continue
        if USER_TOKEN_RE.match(low):
            continue
        if len(low) < 2:
            continue
        tokens.append(low)
    return tokens


def word_counts(messages) -> Counter:
    """Word frequencies over an iterable of message strings (counts only)."""
    counter: Counter = Counter()
    for msg in messages:
        counter.update(tokenise(msg))
    return counter


def top_words(messages, n: int = 20) -> list[dict]:
    """Top ``n`` words as [{word, count}] plus total distinct words."""
    counter = word_counts(messages)
    return [{"word": w, "count": int(c)} for w, c in counter.most_common(n)]


def top_word_for(messages) -> str | None:
    counter = word_counts(messages)
    return counter.most_common(1)[0][0] if counter else None


# ---------------------------------------------------------------------------
# Emojis
# ---------------------------------------------------------------------------
def emoji_counts(messages) -> Counter:
    """Emoji-cluster frequencies over an iterable of message strings."""
    counter: Counter = Counter()
    for msg in messages:
        if isinstance(msg, str):
            counter.update(EMOJI_RE.findall(msg.replace("\ufe0f", "")))
    return counter


# ---------------------------------------------------------------------------
# Activity helpers
# ---------------------------------------------------------------------------
def longest_active_streak(dates) -> int:
    """Longest run of consecutive calendar days with at least one message."""
    uniq = sorted({pd.to_datetime(d).date() for d in dates})
    if not uniq:
        return 0
    best = run = 1
    for prev, cur in zip(uniq, uniq[1:]):
        if (cur - prev).days == 1:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return int(best)


# ---------------------------------------------------------------------------
# Rule-based sentiment / emotion fallback lexicon
# (English + Roman Hinglish + Urdu-script words. Used ONLY when the
# trained models cannot load; the response is labelled "rule-based".)
# ---------------------------------------------------------------------------
POSITIVE_WORDS = {
    "good", "great", "awesome", "amazing", "excellent", "fantastic",
    "wonderful", "nice", "love", "loved", "lovely", "happy", "glad",
    "excited", "fun", "funny", "best", "perfect", "beautiful", "brilliant",
    "congrats", "congratulations", "thanks", "thank", "welcome", "win",
    "won", "success", "cool", "super", "sweet", "cute", "enjoy", "enjoyed",
    "like", "liked", "amazing", "yay", "wow", "mubarak", "shabash",
    "acha", "accha", "bohat", "khush", "khushi", "pyar", "mohabbat",
    "zabardast", "behtareen", "shandaar", "umda", "kamaal",
    "خوش", "خوشی", "پیار", "محبت", "مبارک", "شاباش", "زبردست", "بہترین",
    "اچھا", "شکریہ", "خوب",
}
NEGATIVE_WORDS = {
    "bad", "sad", "angry", "hate", "hated", "terrible", "awful", "worst",
    "horrible", "annoying", "annoyed", "upset", "disappointed", "fail",
    "failed", "failure", "problem", "issue", "wrong", "sorry", "pain",
    "hurt", "cry", "crying", "tired", "boring", "bored", "stupid",
    "dumb", "sick", "ill", "dead", "loss", "lost", "miss", "missed",
    "late", "angry", "mad", "furious", "scared", "afraid", "worried",
    "stress", "stressed", "tension", "bura", "dukhi", "dard", "pareshan",
    "pareshani", "gussa", "naraz", "afsoos", "mushkil", "takleef",
    "برا", "دکھ", "درد", "پریشان", "غصہ", "ناراض", "افسوس", "مشکل", "تکلیف",
}

EMOTION_WORDS: dict[str, set[str]] = {
    "joy": {"happy", "glad", "excited", "fun", "funny", "great", "awesome",
            "amazing", "wonderful", "love", "loved", "lovely", "yay", "wow",
            "congrats", "congratulations", "win", "won", "khush", "khushi",
            "zabardast", "mubarak", "خوش", "خوشی", "مبارک", "زبردست"},
    "love": {"love", "loved", "lovely", "sweet", "cute", "dear", "darling",
             "pyar", "mohabbat", "jaan", "پیار", "محبت", "جان"},
    "sadness": {"sad", "sorry", "cry", "crying", "miss", "missed", "lost",
                "loss", "disappointed", "upset", "hurt", "dukhi", "afsoos",
                "دکھ", "افسوس"},
    "anger": {"angry", "hate", "hated", "mad", "furious", "annoyed",
              "annoying", "stupid", "gussa", "naraz", "غصہ", "ناراض"},
    "fear": {"scared", "afraid", "worried", "stress", "stressed", "fear",
             "pareshan", "pareshani", "پریشان"},
    "surprise": {"wow", "omg", "really", "seriously", "unbelievable",
                 "amazing", "shocking", "kamaal", "کمال"},
}


def rule_based_sentiment(text: str) -> str:
    """Positive / Negative / Neutral from the small built-in lexicon."""
    tokens = set(TOKEN_RE.findall((text or "").lower()))
    pos = len(tokens & POSITIVE_WORDS)
    neg = len(tokens & NEGATIVE_WORDS)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def rule_based_emotion(text: str) -> str:
    """Best-matching emotion label, or 'neutral' when nothing matches."""
    tokens = set(TOKEN_RE.findall((text or "").lower()))
    best, best_n = "neutral", 0
    for label, words in EMOTION_WORDS.items():
        n = len(tokens & words)
        if n > best_n:
            best, best_n = label, n
    return best


# ---------------------------------------------------------------------------
# Engagement
# ---------------------------------------------------------------------------
STARTER_GAP_MINUTES = 60
REPLY_WINDOW_MINUTES = 5


def conversation_stats(df: pd.DataFrame) -> dict:
    """Per-user reply/starters stats from the (file-ordered) DataFrame.

    A conversation starter is the first message after a >= 60 min gap
    (or the very first message). A reply is a message whose sender differs
    from the previous message's sender; its reply time is the gap to that
    previous message. Returns counts only.
    """
    users = sorted(u for u in df["user"].unique() if u != "group_notification")
    starters: Counter = Counter()
    reply_times: dict[str, list[float]] = {u: [] for u in users}
    reply_counts: Counter = Counter()
    if len(df) == 0:
        return {"starters": starters, "reply_times": reply_times,
                "reply_counts": reply_counts, "total_conversations": 0}
    times = pd.to_datetime(df["datetime"])
    senders = df["user"].tolist()
    prev_time = None
    prev_user = None
    total_conversations = 0
    for i, (t, u) in enumerate(zip(times, senders)):
        if u == "group_notification":
            prev_time, prev_user = t, u
            continue
        gap = (t - prev_time).total_seconds() / 60.0 if prev_time is not None else None
        if gap is None or gap >= STARTER_GAP_MINUTES:
            starters[u] += 1
            total_conversations += 1
        elif prev_user is not None and prev_user != u:
            reply_counts[u] += 1
            reply_times[u].append(gap)
        prev_time, prev_user = t, u
    return {"starters": starters, "reply_times": reply_times,
            "reply_counts": reply_counts,
            "total_conversations": total_conversations}


def _group_relative(values: dict[str, float]) -> dict[str, float]:
    """Min-max scale a per-user dict to 0..1 against the group (max=1)."""
    if not values:
        return {}
    mx = max(values.values())
    if mx <= 0:
        return {k: 0.0 for k in values}
    return {k: round(v / mx, 4) for k, v in values.items()}


def engagement_scores(df: pd.DataFrame) -> list[dict]:
    """Per-member engagement: composite score (weights 35 share /
    25 starters / 20 reply speed / 20 active days, group-relative),
    reply reliability (% replies within 5 min), catalyst rate,
    active days and peak response window. Counts only."""
    if len(df) == 0:
        return []
    chat = df[df["user"] != "group_notification"]
    total = len(chat)
    if total == 0:
        return []
    stats = conversation_stats(df)
    starters = stats["starters"]
    reply_times = stats["reply_times"]
    total_conv = stats["total_conversations"] or 1

    per_user = chat.groupby("user")
    share = {u: len(g) / total for u, g in per_user}
    starter_share = {u: starters.get(u, 0) / total_conv
                     for u in share}
    # Reply speed: faster median reply -> higher score (group-relative).
    median_reply = {}
    for u in share:
        ts = reply_times.get(u, [])
        median_reply[u] = float(pd.Series(ts).median()) if ts else None
    finite = [v for v in median_reply.values() if v is not None]
    slowest = max(finite) if finite else 0.0
    speed = {}
    for u in share:
        v = median_reply[u]
        speed[u] = (1.0 - v / slowest) if (v is not None and slowest > 0) else 0.0
    active_days = {u: int(g["date"].nunique()) for u, g in per_user}

    share_n = _group_relative(share)
    starter_n = _group_relative(starter_share)
    speed_n = _group_relative(speed)
    days_n = _group_relative({u: float(d) for u, d in active_days.items()})

    rows = []
    for u in sorted(share, key=lambda x: share[x], reverse=True):
        replies = reply_times.get(u, [])
        within_5 = sum(1 for t in replies if t <= REPLY_WINDOW_MINUTES)
        reliability = round(100.0 * within_5 / len(replies), 1) if replies else 0.0
        avg_reply = round(float(pd.Series(replies).mean()), 1) if replies else None
        median_r = round(median_reply[u], 1) if median_reply[u] is not None else None
        # Peak response window: 2-hour window with the most replies.
        user_hours = chat[chat["user"] == u]["hour"]
        peak_window = None
        if len(user_hours):
            hour_counts = Counter(int(h) for h in user_hours)
            best_hour = max(range(24),
                            key=lambda h: hour_counts.get(h, 0)
                            + hour_counts.get((h + 1) % 24, 0))
            peak_window = f"{best_hour:02d}:00-{(best_hour + 2) % 24:02d}:00"
        score = round(100 * (0.35 * share_n[u] + 0.25 * starter_n[u]
                             + 0.20 * speed_n[u] + 0.20 * days_n[u]), 1)
        rows.append({
            "user": u,
            "messages": int(len(chat[chat["user"] == u])),
            "share": round(100 * share[u], 2),
            "engagement_score": score,
            "reply_reliability_pct_within_5min": reliability,
            "catalyst_rate_pct": round(100 * starters.get(u, 0) / total_conv, 2),
            "conversations_started": int(starters.get(u, 0)),
            "active_days": int(active_days[u]),
            "avg_reply_minutes": avg_reply,
            "median_reply_minutes": median_r,
            "peak_response_window": peak_window,
        })
    rows.sort(key=lambda r: r["engagement_score"], reverse=True)
    return rows


def top_trait(row: dict, median_reply: float | None) -> str:
    """One plain trait label for a member, from their engagement row."""
    if row["share"] >= 25:
        return "Most active"
    if row["conversations_started"] and row["catalyst_rate_pct"] >= 20:
        return "Conversation starter"
    if row["reply_reliability_pct_within_5min"] >= 80:
        return "Quick replier"
    if row["active_days"] >= 30:
        return "Regular participant"
    return "Occasional participant"


def activity_pattern(hour_counts: dict[int, int]) -> str:
    """Morning / Afternoon / Evening / Night / Mixed from hourly counts."""
    if not hour_counts:
        return "No activity"
    total = sum(hour_counts.values())
    buckets = {"Morning": sum(hour_counts.get(h, 0) for h in range(5, 12)),
               "Afternoon": sum(hour_counts.get(h, 0) for h in range(12, 17)),
               "Evening": sum(hour_counts.get(h, 0) for h in range(17, 22)),
               "Night": sum(hour_counts.get(h, 0) for h in list(range(22, 24)) + list(range(0, 5)))}
    top = max(buckets, key=buckets.get)
    return top if buckets[top] / total >= 0.5 else "Mixed"
