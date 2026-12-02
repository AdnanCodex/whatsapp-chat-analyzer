"""WhatsApp Chat Analyzer: Streamlit frontend.

Upload a WhatsApp chat export (.txt or .zip) and explore counts, patterns
and rule based insights. No message text is ever displayed and exports
contain counts only.

Sentiment and emotion use the trained TF-IDF + LogisticRegression models
in models/*.pkl when they load. Loading those files runs the pickled
model code, so the load is lazy (only after a file is uploaded) and any
failure falls back to the small built in word list lexicon, labelled
"Rule based, not a trained model".
"""

import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.preprocessor import EMOJI_RE, URL_RE, parse_bytes  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SENTIMENT_MODEL_SHA256 = "ebd205825cf99aa56e50cf10decbec2f0aca29a9c3c52370546a0da21808f8e0"
EMOTION_MODEL_SHA256 = "dc57e2cccff248a9a8cf7bb02b53c9a7651c1fa23fcb5bf2d84746f0b005998f"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_model_path(path: Path, expected_sha256: str) -> Path:
    if _sha256_file(path) != expected_sha256:
        raise ValueError(f"model hash mismatch for {path.name}")
    return path

GREEN = "#128c7e"
GREEN_LIGHT = "#25a55f"
BLUE = "#3d7ea6"
AMBER = "#e8a33d"
PURPLE = "#7b5ea7"
PINK = "#d95f8b"
RED = "#d95f4b"
PALETTE = [GREEN, BLUE, AMBER, PURPLE, PINK, GREEN_LIGHT, RED, "#5b8c5a",
           "#4a6fa5", "#b08968"]

# ---------------------------------------------------------------------------
# Word lists (same lists as the browser demo: English + Hinglish + Urdu)
# ---------------------------------------------------------------------------
STOP = set(
    ("the a an and or but if then else of at by for with to in on is are was "
     "were be been it its this that these those i you he she we they me him "
     "her us them my your his their our mine yours am do does did have has "
     "had will would can could should not no yes so as from just very really "
     "also than too s t don ll re ve m d hai hain hoon ho tha thi the nahi "
     "nahin bhi aur ya phir to mein ne ko ka ki ke se par ye yeh wo woh kya "
     "kyun kab kahan kaise acha achha theek hai na yar yaar bhai bro kal aaj "
     "abhi boht bohat bht zyada kuch bhi g ggg haan han hmm ok okay "
     "ہے ہیں کا کی کے میں اور نے کو سے پر یہ وہ بھی نہیں تھا تھی تھے ایک ہو جو "
     "اب تک جب یا پھر user phone email name handle").split()
)

POS_WORDS = set(
    ("good great amazing awesome excellent love loved happy best nice perfect "
     "wonderful fantastic brilliant superb enjoy enjoyed fun funny haha "
     "hahaha lol congrats congratulations thanks thank proud success "
     "successful win won beautiful smart helpful kind sweet zabardast "
     "shukriya mubarak khush acha achha "
     "شکریہ اچھا اچھی اچھے مبارک خوش زبردست بہترین خوبصورت کامیاب مزہ مزے "
     "شاندار عمدہ محبت پیار پسند خوشی").split()
)

NEG_WORDS = set(
    ("bad sad angry hate worst terrible awful problem issue error fail failed "
     "boring stupid difficult hard late sorry miss missed upset worried "
     "tension stress gussa dukh bura mushkil galat pareshani nakam "
     "افسوس برا بری مشکل غصہ ناراض غلط دکھ پریشان ناکام خراب تکلیف مایوس "
     "نفرت اداس").split()
)

EMOTION_WORDS = {
    "Joy": ("happy happiness joy enjoy fun funny haha hahaha lol laughing "
            "excited khush mazay hasi خوش مزہ مزے ہنسی خوشی").split(),
    "Love": ("love loved lovely sweetheart dear care miss pyar mohabbat "
             "pasand پیار محبت پسند").split(),
    "Sadness": ("sad cry crying tears upset dukh udaas rona miss missed "
                "alone hurt افسوس دکھ رونا اداس").split(),
    "Anger": ("angry anger hate stupid idiot gussa naraz annoyed furious "
              "nonsense bakwas غصہ ناراض بکواس").split(),
    "Fear": ("afraid fear scared worried tension worry dar darr lagta "
             "anxious nervous khatra ڈر خوف فکر").split(),
    "Surprise": ("wow surprise surprised shocking unbelievable omg really "
                 "achanak hairan حیران واقعی اچانک").split(),
}
EMOTION_SETS = {k: set(v) for k, v in EMOTION_WORDS.items()}
EMOTION_LABELS = ["Joy", "Love", "Sadness", "Anger", "Fear", "Surprise"]
SENTIMENT_LABELS = ["Positive", "Neutral", "Negative"]

TOKEN_RE = re.compile(r"[a-z\u00c0-\u024f\u0600-\u06ff']+")
PLACEHOLDER_RE = re.compile(r"\[[A-Z]+\]")

FORMAT_DISPLAY = {
    "android-12h": "Android 12 hour",
    "android-24h": "Android 24 hour",
    "ios": "iOS",
    "mixed": "Mixed formats",
    "unknown": "Unknown",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def display_name(user: str) -> str:
    """Anonymised ids such as User_01 are shown as User 01."""
    if user == "group_notification":
        return "Group notification"
    return str(user).replace("_", " ")


def clean_text(text: str) -> str:
    """Visible text rule: no underscore and no hyphen characters."""
    return str(text).replace("_", " ").replace("-", " ")


def fmt_num(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def fmt_dur(mins) -> str:
    """Format a gap in minutes the way the demo does: sec, min, hrs, days."""
    if mins is None:
        return "No data"
    mins = float(mins)
    if mins < 1:
        return f"{round(mins * 60)} sec"
    if mins < 60:
        return f"{mins:.1f} min"
    if mins < 1440:
        return f"{mins / 60:.1f} hrs"
    return f"{mins / 1440:.1f} days"


def fmt_hour(h: int) -> str:
    h = int(h) % 24
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


def fmt_date(dt) -> str:
    return pd.Timestamp(dt).strftime("%d %b %Y")


def fmt_range(start, end) -> str:
    return f"{fmt_date(start)} to {fmt_date(end)}"


def median_of(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def clamp(v, low=0, high=100):
    return max(low, min(high, v))


def longest_streak(dates) -> tuple:
    """Most consecutive days with at least one message. Returns (len, start, end)."""
    days = sorted({pd.Timestamp(d).date() for d in dates})
    if not days:
        return 0, None, None
    best_len, best_from, best_to = 1, days[0], days[0]
    run_len, run_from = 1, days[0]
    for prev, cur in zip(days, days[1:]):
        if (cur - prev).days == 1:
            run_len += 1
        else:
            run_len, run_from = 1, cur
        if run_len > best_len:
            best_len, best_from, best_to = run_len, run_from, cur
    return best_len, best_from, best_to


def tokens_of(text: str):
    """Lowercase word tokens, stop words removed, placeholders stripped."""
    clean = PLACEHOLDER_RE.sub(" ", str(text))
    return [t for t in TOKEN_RE.findall(clean.lower())
            if len(t) > 1 and t not in STOP]


def rule_sentiment(tokens):
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def rule_emotions(tokens):
    found = []
    for label in EMOTION_LABELS:
        words = EMOTION_SETS[label]
        if any(t in words for t in tokens):
            found.append(label)
    return found


def cloud_font_path():
    """A font that covers Latin and Arabic script for the word cloud, so
    Urdu words render instead of boxes. Falls back to the default font
    when none of these paths exist (for example on another machine)."""
    import os

    candidates = [
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def bar_chart(values, labels, title, xlabel="", ylabel="Messages",
              horizontal=False, color=GREEN, height=3.2):
    """Simple matplotlib bar chart, returned as a figure for st.pyplot."""
    fig, ax = plt.subplots(figsize=(7.2, height))
    if horizontal:
        y = np.arange(len(labels))
        ax.barh(y, values, color=color, height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel or ylabel, fontsize=10)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.01 + 0.5, i, fmt_num(v),
                    va="center", fontsize=9)
    else:
        x = np.arange(len(labels))
        ax.bar(x, values, color=color, width=0.68)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, rotation=35, ha="right")
        ax.set_ylabel(ylabel, fontsize=10)
        for i, v in enumerate(values):
            ax.text(i, v + max(values) * 0.01 + 0.5, fmt_num(v),
                    ha="center", fontsize=8)
    ax.set_title(title, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Chat statistics (counts only, never message text)
# ---------------------------------------------------------------------------
def build_stats(df: pd.DataFrame) -> dict:
    """Compute every aggregate the dashboard needs from the parsed frame."""
    msgs = df[~df["is_system"]].copy()
    msgs["datetime"] = pd.to_datetime(msgs["datetime"])
    msgs["date"] = pd.to_datetime(msgs["date"])
    msgs = msgs.sort_values("datetime", kind="stable").reset_index(drop=True)
    text_msgs = msgs[(~msgs["is_media"]) & (~msgs["is_deleted"])
                     & (msgs["word_count"] > 0)].copy()

    users = sorted(msgs["user"].unique().tolist())
    total = len(msgs)
    total_days = msgs["date"].nunique()
    streak_len, streak_from, streak_to = longest_streak(msgs["date"])

    # --- time aggregates -------------------------------------------------
    monthly = msgs.groupby([msgs["datetime"].dt.year,
                            msgs["datetime"].dt.month]).size()
    month_labels = [pd.Timestamp(y, m, 1).strftime("%b %Y")
                    for (y, m) in monthly.index]
    hours = msgs["datetime"].dt.hour.value_counts().reindex(
        range(24), fill_value=0)
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekdays = msgs["datetime"].dt.weekday.value_counts().reindex(
        range(7), fill_value=0)
    heat = np.zeros((7, 24), dtype=int)
    for (wd, hr), n in msgs.groupby(
            [msgs["datetime"].dt.weekday, msgs["datetime"].dt.hour]).size().items():
        heat[wd, hr] = n

    # --- per member aggregates -------------------------------------------
    per_user = {}
    for user, grp in msgs.groupby("user"):
        days = grp["date"].nunique()
        hrs = grp["datetime"].dt.hour.value_counts().reindex(
            range(24), fill_value=0).to_numpy(dtype=float)
        wds = grp["datetime"].dt.weekday.value_counts().reindex(
            range(7), fill_value=0).to_numpy(dtype=float)
        tgrp = text_msgs[text_msgs["user"] == user]
        questions = int(tgrp["message"].str.contains(r"\?", regex=True).sum())
        words = int(grp["word_count"].sum())
        n = len(grp)
        per_user[user] = {
            "msgs": n,
            "share": n / total * 100 if total else 0,
            "words": words,
            "avg_words": words / n if n else 0,
            "media": int(grp["is_media"].sum()),
            "links": int(grp["url_count"].sum()),
            "emojis": int(grp["emoji_count"].sum()),
            "active_days": int(days),
            "questions": questions,
            "q_rate": questions / n * 100 if n else 0,
            "hours": hrs,
            "weekdays": wds,
            "days_set": set(grp["date"].dt.date.tolist()),
            "first": grp["datetime"].min(),
            "last": grp["datetime"].max(),
        }
    for user, p in per_user.items():
        p["media_share"] = p["media"] / p["msgs"] * 100 if p["msgs"] else 0
        p["link_share"] = p["links"] / p["msgs"] * 100 if p["msgs"] else 0
        p["emo_per_msg"] = p["emojis"] / p["msgs"] if p["msgs"] else 0
        tgrp = text_msgs[text_msgs["user"] == user]
        wc = tgrp["word_count"].to_numpy(dtype=float)
        p["short_pct"] = float((wc <= 5).mean() * 100) if len(wc) else 0
        p["long_pct"] = float((wc >= 16).mean() * 100) if len(wc) else 0
        top4 = float(np.sort(p["hours"])[-4:].sum())
        p["hour_conc"] = top4 / p["msgs"] * 100 if p["msgs"] else 0
        p["active_ratio"] = p["active_days"] / total_days * 100 if total_days else 0
        p["consistency"] = round(0.6 * p["active_ratio"] + 0.4 * p["hour_conc"])
        p["express"] = round(60 * min(p["emo_per_msg"] / 1.5, 1)
                             + 40 * min(p["media_share"] / 25, 1))

    # --- words, emoji, domains --------------------------------------------
    word_counter: Counter = Counter()
    user_words: dict = {u: Counter() for u in users}
    for row in text_msgs.itertuples():
        toks = tokens_of(row.message)
        word_counter.update(toks)
        user_words[row.user].update(toks)
    emoji_counter: Counter = Counter()
    user_emojis: dict = {u: Counter() for u in users}
    for row in text_msgs.itertuples():
        found = EMOJI_RE.findall(str(row.message).replace("\ufe0f", ""))
        emoji_counter.update(found)
        user_emojis[row.user].update(found)
    domain_counter: Counter = Counter()
    for text in msgs["message"]:
        for url in URL_RE.findall(str(text)):
            host = urlparse(url if "://" in url else "https://" + url).netloc
            host = host.lower().removeprefix("www.")
            if host:
                domain_counter[host] += 1

    # --- message length ----------------------------------------------------
    wc_all = text_msgs["word_count"].to_numpy(dtype=float)
    len_buckets = [int(((wc_all >= 1) & (wc_all <= 5)).sum()),
                   int(((wc_all >= 6) & (wc_all <= 15)).sum()),
                   int(((wc_all >= 16) & (wc_all <= 40)).sum()),
                   int((wc_all > 40).sum())]

    # --- reply times, starters, catalyst, interaction ----------------------
    reply_gaps: dict = {u: [] for u in users}
    reply_hours: dict = {u: [[] for _ in range(24)] for u in users}
    starters: dict = {u: 0 for u in users}
    catalyst: dict = {u: {"got": 0, "tot": 0} for u in users}
    interact: dict = {u: Counter() for u in users}
    prev = None
    for row in msgs.itertuples():
        if prev is not None:
            gap = (row.datetime - prev.datetime).total_seconds() / 60.0
            if gap >= 360:
                starters[row.user] += 1
            if row.user != prev.user:
                interact[prev.user][row.user] += 1
                interact[row.user][prev.user] += 1
                if 0 < gap <= 720:
                    reply_gaps[row.user].append(gap)
                    reply_hours[row.user][row.datetime.hour].append(gap)
        prev = row
    if len(msgs):
        starters[msgs.iloc[0]["user"]] += 1
    stream_users = msgs["user"].tolist()
    stream_times = msgs["datetime"].tolist()
    for i, (me_user, me_time) in enumerate(zip(stream_users, stream_times)):
        for j in range(i + 1, min(i + 61, len(stream_users))):
            if stream_users[j] != me_user:
                catalyst[me_user]["tot"] += 1
                gap = (stream_times[j] - me_time).total_seconds() / 60.0
                if gap <= 10:
                    catalyst[me_user]["got"] += 1
                break

    for user, p in per_user.items():
        gaps = reply_gaps[user]
        p["reps"] = len(gaps)
        p["rep_med"] = median_of(gaps)
        p["rep_avg"] = float(np.mean(gaps)) if gaps else None
        p["fast_pct"] = (sum(1 for g in gaps if g < 5) / len(gaps) * 100
                         if gaps else None)
        p["slow_pct"] = (sum(1 for g in gaps if g > 60) / len(gaps) * 100
                         if gaps else None)
        p["starters"] = starters[user]
        cat = catalyst[user]
        p["catalyst_pct"] = (round(cat["got"] / cat["tot"] * 100)
                             if cat["tot"] else None)
        p["catalyst"] = cat
        p["partners"] = len(interact[user])
        p["reply_reliability"] = p["fast_pct"]
        # peak response window: 2 hour window with the lowest median gap
        best = None
        for h in range(24):
            arr = reply_hours[user][h] + reply_hours[user][(h + 1) % 24]
            if len(arr) >= 3:
                med = median_of(arr)
                if med is not None and (best is None or med < best[1]):
                    best = (h, med, len(arr))
        p["peak_window"] = best

    # --- engagement score 0 to 100 (same formula as the browser demo) -----
    start_tot = sum(starters.values()) or 1
    max_share = max((p["share"] for p in per_user.values()), default=0)
    max_start = max((starters[u] / start_tot * 100 for u in users), default=0)
    for user, p in per_user.items():
        p_share = clamp(p["share"] / max_share * 100) if max_share else 0
        starter_share = starters[user] / start_tot * 100
        p_start = clamp(starter_share / max_start * 100) if max_start else 0
        p_reply = 40 if p["rep_med"] is None else clamp(100 - p["rep_med"] / 2)
        p_active = clamp(p["active_days"] / total_days * 100) if total_days else 0
        p["engagement"] = round(0.35 * p_share + 0.25 * p_start
                                + 0.20 * p_reply + 0.20 * p_active)
        p["starter_share"] = starter_share

    # --- rule based sentiment and emotion (always computed) ----------------
    sent_counts = Counter()
    sent_user = {u: Counter() for u in users}
    emo_counts = Counter()
    emo_user = {u: Counter() for u in users}
    user_month_sent = {u: defaultdict(Counter) for u in users}
    text_msgs = text_msgs.copy()
    text_msgs["tokens"] = text_msgs["message"].apply(tokens_of)
    text_msgs["sentiment_rule"] = text_msgs["tokens"].apply(rule_sentiment)
    text_msgs["emotions_rule"] = text_msgs["tokens"].apply(rule_emotions)
    for row in text_msgs.itertuples():
        sent_counts[row.sentiment_rule] += 1
        sent_user[row.user][row.sentiment_rule] += 1
        for emo in row.emotions_rule:
            emo_counts[emo] += 1
            emo_user[row.user][emo] += 1
        month_key = row.datetime.strftime("%Y %m")
        user_month_sent[row.user][month_key][row.sentiment_rule] += 1
    for user, p in per_user.items():
        su = sent_user[user]
        tot = sum(su.values()) or 1
        p["pos_share"] = su["Positive"] / tot * 100
        p["neu_share"] = su["Neutral"] / tot * 100
        p["neg_share"] = su["Negative"] / tot * 100
        p["pos_ratio"] = (round(su["Positive"] / (su["Positive"] + su["Negative"]) * 100)
                          if (su["Positive"] + su["Negative"]) else None)
        # mood stability: spread of monthly positive share
        shares = []
        for month, c in user_month_sent[user].items():
            mtot = sum(c.values())
            if mtot >= 3:
                shares.append(c["Positive"] / mtot)
        if len(shares) >= 2:
            mean = float(np.mean(shares))
            sd = float(np.sqrt(np.mean([(s - mean) ** 2 for s in shares])))
            p["stability_score"] = clamp(round(100 - sd * 220))
            p["stability"] = ("Steady" if sd <= 0.12 else
                              "Fairly steady" if sd <= 0.28 else "Variable")
        else:
            p["stability_score"] = None
            p["stability"] = "No data"

    # --- active hour windows per member ------------------------------------
    windows = {
        "night": ([21, 22, 23, 0, 1, 2, 3], "Night Person", "9 PM to 4 AM"),
        "early": ([5, 6, 7, 8], "Early Riser", "5 AM to 9 AM"),
        "day": ([9, 10, 11, 12, 13, 14, 15, 16], "Mostly daytime",
                "9 AM to 5 PM"),
        "eve": ([17, 18, 19, 20], "Mostly evening", "5 PM to 9 PM"),
    }
    for user, p in per_user.items():
        win_shares = {}
        for key, (hrs_list, _label, _rng) in windows.items():
            win_shares[key] = (sum(p["hours"][h] for h in hrs_list)
                               / p["msgs"] * 100 if p["msgs"] else 0)
        p["night_share"] = win_shares["night"]
        p["early_share"] = win_shares["early"]
        p["day_share"] = win_shares["day"]
        p["after_mid_share"] = (sum(p["hours"][h] for h in [0, 1, 2, 3])
                                / p["msgs"] * 100 if p["msgs"] else 0)
        peak_key = max(win_shares, key=win_shares.get)
        p["peak_win"] = {
            "key": peak_key,
            "label": windows[peak_key][1],
            "range": windows[peak_key][2],
            "share": win_shares[peak_key],
        }
        p["peak_hour"] = int(np.argmax(p["hours"]))
        p["busy_day"] = weekday_names[int(np.argmax(p["weekdays"]))]
        p["top_emojis"] = user_emojis[user].most_common(3)

    return {
        "total": total,
        "total_words": int(msgs["word_count"].sum()),
        "media": int(msgs["is_media"].sum()),
        "links": int(msgs["url_count"].sum()),
        "senders": len(users),
        "active_days": int(total_days),
        "streak_len": streak_len,
        "streak_from": streak_from,
        "streak_to": streak_to,
        "date_min": msgs["datetime"].min() if total else None,
        "date_max": msgs["datetime"].max() if total else None,
        "monthly_values": monthly.tolist(),
        "month_labels": month_labels,
        "hour_values": hours.tolist(),
        "weekday_values": weekdays.tolist(),
        "weekday_names": weekday_names,
        "heat": heat,
        "per_user": per_user,
        "users": users,
        "word_counter": word_counter,
        "user_words": user_words,
        "emoji_counter": emoji_counter,
        "user_emojis": user_emojis,
        "domain_counter": domain_counter,
        "len_buckets": len_buckets,
        "len_avg": float(wc_all.mean()) if len(wc_all) else 0,
        "len_med": float(np.median(wc_all)) if len(wc_all) else 0,
        "starters": starters,
        "start_tot": start_tot,
        "reply_gaps": reply_gaps,
        "sent_counts": sent_counts,
        "sent_user": sent_user,
        "emo_counts": emo_counts,
        "emo_user": emo_user,
        "text_msgs": text_msgs,
    }


# ---------------------------------------------------------------------------
# Person Psychology Insights (rule based, simplified port of the demo)
# ---------------------------------------------------------------------------
def _percentile(values, v):
    """Midrank percentile of v against the other members (demo formula)."""
    vals = [x for x in values if x is not None]
    if len(vals) <= 1 or v is None:
        return 50
    below = sum(1 for x in vals if x < v)
    eq = sum(1 for x in vals if x == v)
    return clamp(round((below + 0.5 * max(eq - 1, 0)) / (len(vals) - 1) * 100))


def psych_features(stats: dict) -> dict:
    """Per member feature dict used by the archetype scorer."""
    per_user = stats["per_user"]
    users = stats["users"]
    total_days = stats["active_days"] or 1
    feats = {}
    for user, p in per_user.items():
        feats[user] = {
            "share": p["share"],
            "starter_share": p["starter_share"],
            "starters": p["starters"],
            "q_rate": p["q_rate"],
            "questions": p["questions"],
            "links": p["links"],
            "link_share": p["link_share"],
            "media": p["media"],
            "emo_per_msg": p["emo_per_msg"],
            "media_share": p["media_share"],
            "avg_words": p["avg_words"],
            "short_pct": p["short_pct"],
            "long_pct": p["long_pct"],
            "pos_share": p["pos_share"],
            "neu_share": p["neu_share"],
            "neg_share": p["neg_share"],
            "pos_ratio": p["pos_ratio"],
            "night_share": p["night_share"],
            "early_share": p["early_share"],
            "day_share": p["day_share"],
            "after_mid_share": p["after_mid_share"],
            "active_ratio": p["active_ratio"],
            "hour_conc": p["hour_conc"],
            "consistency": p["consistency"],
            "express": p["express"],
            "reps": p["reps"],
            "rep_med": p["rep_med"],
            "fast_pct": p["fast_pct"],
            "slow_pct": p["slow_pct"],
            "catalyst_pct": p["catalyst_pct"],
            "partners": p["partners"],
            "active_days": p["active_days"],
            "msgs": p["msgs"],
            "peak_hour": p["peak_hour"],
            "peak_win": p["peak_win"],
            "top_emojis": p["top_emojis"],
            "stability_score": p["stability_score"],
        }
    return feats


def _sg(weight, ok, text):
    """One weighted signal. ``text`` may be a callable: it is only built
    when the signal matches, so a why line never touches a missing value
    (a member with no replies has no median reply time to quote)."""
    if callable(text):
        return {"w": weight, "ok": bool(ok), "text": text() if ok else ""}
    return {"w": weight, "ok": bool(ok), "text": text}


def archetype_signals(title, F, P, M, prof, flags):
    """Four weighted signals per archetype (simplified from the demo).

    Returns a list of signal dicts. ``flags`` carries the guardrail facts
    (top sender, top starter, most night active, most early, fastest).
    """
    msgs = F["msgs"]
    if title == "The Social Person":
        return [
            _sg(3, P["share"] >= 80,
                f"One of the most talkative people here: {F['share']:.1f}% of "
                f"all messages, more than {P['share']}% of members"),
            _sg(3, P["starter"] >= 75 and F["starters"] >= 2,
                f"Starts chats more than {P['starter']}% of members: "
                f"{fmt_num(F['starters'])} starts"),
            _sg(2, P["reps"] >= 60,
                f"Replies more than {P['reps']}% of members: "
                f"{fmt_num(F['reps'])} replies"),
            _sg(1, P["pos"] >= 40,
                f"Sounds positive: {round(F['pos_share'])}% of messages read "
                f"as positive"),
        ]
    if title == "The Funny Person":
        laugh = bool(F["top_emojis"] and F["top_emojis"][0][0] in ("😂", "🤣"))
        return [
            _sg(3, laugh,
                "Their favourite emoji is the laughing face"),
            _sg(3, F["pos_ratio"] is not None and F["pos_ratio"] >= 65
                and P["pos"] >= 70,
                lambda: f"Far more positive than most: {F['pos_ratio']}% of "
                        f"their up or down messages are positive"),
            _sg(2, P["emo"] >= 75,
                f"Loves emojis: {F['emo_per_msg']:.2f} per message, more "
                f"than {P['emo']}% of members"),
            _sg(1, P["neg"] <= 25,
                f"Hardly ever negative: only {round(F['neg_share'])}% of "
                f"messages read as negative"),
        ]
    if title == "The Curious Person":
        return [
            _sg(3, P["q"] >= 80,
                f"Asks more than {P['q']}% of members: a question in "
                f"{round(F['q_rate'])}% of messages"),
            _sg(3, F["questions"] >= 5 and F["questions"] >= F["reps"] * 1.5,
                f"Asks far more than they answer: {fmt_num(F['questions'])} "
                f"questions vs {fmt_num(F['reps'])} replies"),
            _sg(2, P["link_share"] >= 75 and F["links"] >= 3,
                f"Shares finds more than {P['link_share']}% of members: "
                f"{fmt_num(F['links'])} links"),
            _sg(1, P["avg_words"] >= 40,
                f"Explains properly: averages {F['avg_words']:.1f} words "
                f"per message"),
        ]
    if title == "The Night Person":
        return [
            _sg(3, flags["most_night"],
                f"The most night active person in this chat: "
                f"{round(F['night_share'])}% of their messages land between "
                f"9 PM and 4 AM"),
            _sg(3, P["night"] >= 80
                and F["night_share"] >= max(20, M["night"] * 1.6),
                f"Sends far more messages at night than the group: "
                f"{round(F['night_share'])}% of messages at night vs a group "
                f"median of {round(M['night'])}%"),
            _sg(2, F["peak_hour"] >= 21 or F["peak_hour"] <= 3,
                f"Their busiest hour is {fmt_hour(F['peak_hour'])}"),
            _sg(1, P["day"] <= 40,
                f"Quiet in the daytime instead: only {round(F['day_share'])}% "
                f"of messages between 9 AM and 5 PM"),
        ]
    if title == "The Deep Thinker":
        return [
            _sg(3, P["avg_words"] >= 80,
                f"Writes longer messages than {P['avg_words']}% of members: "
                f"{F['avg_words']:.1f} words on average"),
            _sg(3, P["long"] >= 75,
                f"Long messages are their style: {round(F['long_pct'])}% are "
                f"16 or more words"),
            _sg(2, P["speed"] <= 40 and F["rep_med"] is not None,
                f"Takes time before replying: usually "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["share"] <= 45,
                f"Talks less than most: only {F['share']:.1f}% of all "
                f"messages"),
        ]
    if title == "The Practical Person":
        return [
            _sg(3, P["short"] >= 80,
                f"Shorter messages than {P['short']}% of members: "
                f"{round(F['short_pct'])}% are 5 words or fewer"),
            _sg(3, P["avg_words"] <= 20,
                f"Among the briefest writers here: just "
                f"{F['avg_words']:.1f} words per message"),
            _sg(2, P["day"] >= 60,
                f"Mostly daytime: {round(F['day_share'])}% of messages "
                f"between 9 AM and 5 PM"),
            _sg(1, P["speed"] >= 60 and F["rep_med"] is not None,
                f"Replies quickly and gets to the point: usually within "
                f"{fmt_dur(F['rep_med'])}"),
        ]
    if title == "The Helpful Person":
        return [
            _sg(3, F["reps"] >= 10 and F["questions"] * 3 <= F["reps"],
                f"Answers far more than they ask: {fmt_num(F['reps'])} "
                f"replies vs {fmt_num(F['questions'])} questions"),
            _sg(3, P["reps"] >= 85 and F["reps"] >= 10,
                f"Replies more than {P['reps']}% of members: "
                f"{fmt_num(F['reps'])} replies"),
            _sg(2, P["partners"] >= 70 and F["partners"] >= 3,
                f"Helps lots of different people: chats alongside "
                f"{fmt_num(F['partners'])} members"),
            _sg(1, P["active"] >= 55,
                f"Around most days, ready to help: active on "
                f"{round(F['active_ratio'])}% of chat days"),
        ]
    if title == "The Motivator":
        return [
            _sg(3, F["pos_ratio"] is not None and F["pos_ratio"] >= 75,
                lambda: f"Strongly positive: {F['pos_ratio']}% of their up "
                        f"or down messages are positive"),
            _sg(3, P["pos"] >= 85,
                f"More positive than {P['pos']}% of members: "
                f"{round(F['pos_share'])}% of messages read as positive"),
            _sg(2, P["starter"] >= 60 and F["starters"] >= 2,
                f"Starts chats in a positive way: {fmt_num(F['starters'])} "
                f"starts"),
            _sg(1, F["stability_score"] is not None
                and F["stability_score"] >= 55,
                lambda: f"Consistently positive: stability score "
                        f"{F['stability_score']} of 100"),
        ]
    if title == "The Planner":
        return [
            _sg(3, P["consistency"] >= 85,
                f"More regular than {P['consistency']}% of members: "
                f"consistency score {F['consistency']} of 100"),
            _sg(3, P["hour_conc"] >= 70,
                f"Talks at predictable times: {round(F['hour_conc'])}% of "
                f"messages land in just their top 4 hours"),
            _sg(2, P["day"] >= 65,
                f"Daytime routine: {round(F['day_share'])}% of messages "
                f"between 9 AM and 5 PM"),
            _sg(1, P["active"] >= 70,
                f"Here most days: active on {round(F['active_ratio'])}% of "
                f"chat days"),
        ]
    if title == "The Good Listener":
        return [
            _sg(3, P["reps"] >= 70 and P["share"] <= 50,
                f"Replies a lot but talks less than most: "
                f"{fmt_num(F['reps'])} replies with only {F['share']:.1f}% "
                f"of all messages"),
            _sg(3, P["starter"] <= 25,
                f"Almost never starts chats: only "
                f"{round(F['starter_share'])}% of conversation starts"),
            _sg(2, P["slow"] >= 55 and F["slow_pct"] is not None,
                lambda: f"Often replies after thinking: "
                        f"{round(F['slow_pct'])}% of replies come after an "
                        f"hour"),
            _sg(1, P["avg_words"] >= 40,
                f"Replies are proper messages: averages "
                f"{F['avg_words']:.1f} words"),
        ]
    if title == "The Early Riser":
        return [
            _sg(3, P["early"] >= 85 and F["early_share"] >= 15,
                f"Earlier than {P['early']}% of members: "
                f"{round(F['early_share'])}% of messages between 5 AM and "
                f"9 AM"),
            _sg(3, flags["most_early"],
                f"The earliest riser in this chat: "
                f"{round(F['early_share'])}% of messages land before 9 AM"),
            _sg(2, P["night"] <= 30,
                f"Not active late at night: only {round(F['night_share'])}% "
                f"of messages late at night"),
            _sg(1, P["day"] >= 55,
                f"Mostly a daytime talker: {round(F['day_share'])}% of "
                f"messages in daytime hours"),
        ]
    if title == "The Reliable Person":
        return [
            _sg(3, P["active"] >= 90,
                f"Shows up more than {P['active']}% of members: active on "
                f"{fmt_num(F['active_days'])} days"),
            _sg(3, P["consistency"] >= 80,
                f"Super regular: consistency score {F['consistency']} of "
                f"100"),
            _sg(2, F["fast_pct"] is not None and P["fast"] >= 70,
                lambda: f"Replies land fast: {round(F['fast_pct'])}% of "
                        f"replies within 5 minutes"),
            _sg(1, P["share"] >= 40,
                f"A constant presence: {F['share']:.1f}% of all messages"),
        ]
    if title == "The Entertainer":
        return [
            _sg(3, P["media"] >= 85,
                f"Shares more media than {P['media']}% of members: "
                f"{round(F['media_share'])}% of messages are photos, videos "
                f"or stickers"),
            _sg(3, P["emo"] >= 85,
                f"Emoji heavy: {F['emo_per_msg']:.2f} per message, more than "
                f"{P['emo']}% of members"),
            _sg(2, P["express"] >= 80,
                f"Among the most expressive here: expressiveness "
                f"{F['express']} of 100"),
            _sg(1, P["pos"] >= 55,
                f"Keeps it light: {round(F['pos_share'])}% of messages read "
                f"as positive"),
        ]
    if title == "The Problem Solver":
        return [
            _sg(3, P["links"] >= 85 and F["links"] >= 5,
                f"Shares more links than {P['links']}% of members: "
                f"{fmt_num(F['links'])} links"),
            _sg(3, P["link_share"] >= 80,
                f"Links are a real part of how they help: "
                f"{F['link_share']:.1f}% of their messages carry one"),
            _sg(2, P["avg_words"] >= 60,
                f"Explains properly: averages {F['avg_words']:.1f} words "
                f"per message"),
            _sg(1, P["partners"] >= 50,
                f"Helps across the group: chats alongside "
                f"{fmt_num(F['partners'])} members"),
        ]
    if title == "The Quiet Person":
        return [
            _sg(3, P["share"] <= 15,
                f"Among the quietest here: only {F['share']:.1f}% of all "
                f"messages"),
            _sg(3, P["starter"] <= 15,
                f"Almost never starts a chat: {fmt_num(F['starters'])} "
                f"starts"),
            _sg(2, P["reps"] <= 30,
                f"Replies rarely too: only {fmt_num(F['reps'])} measured "
                f"replies"),
            _sg(1, P["neu"] >= 55,
                f"Mostly matter of fact: {round(F['neu_share'])}% of "
                f"messages read as neutral"),
        ]
    if title == "The Energetic Person":
        return [
            _sg(3, P["hour_conc"] >= 85,
                f"Sends messages in a short time more than "
                f"{P['hour_conc']}% of members: {round(F['hour_conc'])}% of "
                f"messages land in just their top 4 hours"),
            _sg(3, F["fast_pct"] is not None and P["fast"] >= 80,
                lambda: f"Replies in a rush: {round(F['fast_pct'])}% of "
                        f"replies within 5 minutes"),
            _sg(2, P["share"] >= 70,
                f"Lots of energy: {F['share']:.1f}% of all messages"),
            _sg(1, P["emo"] >= 50,
                f"Expressive bursts: averages {F['emo_per_msg']:.2f} emojis "
                f"per message"),
        ]
    if title == "The Storyteller":
        return [
            _sg(3, P["long"] >= 80,
                f"Long messages are their style: {round(F['long_pct'])}% are "
                f"16 or more words"),
            _sg(3, P["avg_words"] >= 75,
                f"Writes more per message than {P['avg_words']}% of members: "
                f"{F['avg_words']:.1f} words on average"),
            _sg(2, F["peak_win"]["key"] == "eve",
                f"Evenings are their main time: "
                f"{round(F['peak_win']['share'])}% of messages land in their "
                f"evening window"),
            _sg(1, P["active"] >= 45,
                f"Around often enough to keep the story going: active on "
                f"{round(F['active_ratio'])}% of days"),
        ]
    if title == "The Debater":
        return [
            _sg(3, P["q"] >= 75,
                f"Questions everything: a question in {round(F['q_rate'])}% "
                f"of messages"),
            _sg(3, P["reps"] >= 75 and F["reps"] >= 8,
                f"Always answers back: {fmt_num(F['reps'])} replies"),
            _sg(2, P["avg_words"] >= 70,
                f"Argues in full sentences: {F['avg_words']:.1f} words per "
                f"message on average"),
            _sg(1, P["long"] >= 60,
                f"Makes long points: {round(F['long_pct'])}% of messages are "
                f"16 or more words"),
        ]
    if title == "The Sharer":
        return [
            _sg(3, P["media"] >= 80,
                f"Shares more media than {P['media']}% of members: "
                f"{round(F['media_share'])}% of messages are photos, videos "
                f"or stickers"),
            _sg(3, P["link_share"] >= 75 and F["links"] >= 3,
                f"Shares more links than {P['link_share']}% of members: "
                f"{fmt_num(F['links'])} links"),
            _sg(2, P["express"] >= 60,
                f"Shares with feeling: expressiveness {F['express']} of 100"),
            _sg(1, P["active"] >= 45,
                f"Shares most days: active on {round(F['active_ratio'])}% of "
                f"chat days"),
        ]
    if title == "The Emoji Person":
        return [
            _sg(3, P["emo"] >= 85,
                f"Uses more emojis than {P['emo']}% of members: "
                f"{F['emo_per_msg']:.2f} in every message"),
            _sg(3, F["emo_per_msg"] >= 1,
                f"Averages at least one emoji per message: "
                f"{F['emo_per_msg']:.2f} per message"),
            _sg(2, P["express"] >= 80,
                f"Among the most expressive here: expressiveness "
                f"{F['express']} of 100"),
            _sg(1, P["short"] >= 55,
                f"Short and emoji led: {round(F['short_pct'])}% of messages "
                f"are 5 words or fewer"),
        ]
    if title == "The Group's Main Person":
        return [
            _sg(3, flags["top_sender"],
                f"Sends the most messages here: {F['share']:.1f}% of all "
                f"messages, the most of anyone"),
            _sg(3, flags["top_starter"],
                f"Starts more chats than anyone: {fmt_num(F['starters'])} "
                f"starts"),
            _sg(2, P["catalyst"] >= 80 and F["catalyst_pct"] is not None,
                lambda: f"Everyone responds to them: {F['catalyst_pct']}% "
                        f"of messages get a reply within 10 minutes"),
            _sg(1, P["active"] >= 70,
                f"Present almost every day: active on "
                f"{fmt_num(F['active_days'])} days"),
        ]
    if title == "The Question Asker":
        return [
            _sg(3, P["q"] >= 90,
                f"Asks at a higher rate than {P['q']}% of members: a "
                f"question in {round(F['q_rate'])}% of messages"),
            _sg(3, F["q_rate"] >= 30,
                f"Nearly one in three messages is a question: "
                f"{round(F['q_rate'])}% of all their messages"),
            _sg(2, F["questions"] >= 8 and F["questions"] >= F["reps"],
                f"Asks at least as much as they answer: "
                f"{fmt_num(F['questions'])} questions vs "
                f"{fmt_num(F['reps'])} replies"),
            _sg(1, P["avg_words"] >= 40,
                f"Questions come with context: {F['avg_words']:.1f} words "
                f"per message"),
        ]
    if title == "The Long Writer":
        return [
            _sg(3, P["avg_words"] >= 90,
                f"Writes longer than {P['avg_words']}% of members: "
                f"{F['avg_words']:.1f} words per message on average"),
            _sg(3, F["avg_words"] >= 14,
                f"Proper paragraphs: averages {F['avg_words']:.1f} words "
                f"every message"),
            _sg(2, P["long"] >= 85,
                f"Most messages are long: {round(F['long_pct'])}% are 16 or "
                f"more words"),
            _sg(1, P["short"] <= 20 or F["short_pct"] <= 8,
                f"Almost never sends a short reply: only "
                f"{round(F['short_pct'])}% are 5 words or fewer"),
        ]
    if title == "The Short Texter":
        return [
            _sg(3, P["short"] >= 85,
                f"Shorter than {P['short']}% of members: "
                f"{round(F['short_pct'])}% of messages are 5 words or fewer"),
            _sg(3, P["avg_words"] <= 15,
                f"Among the briefest here: just {F['avg_words']:.1f} words "
                f"per message"),
            _sg(2, P["speed"] >= 70 and F["rep_med"] is not None,
                f"Replies almost instantly: usually within "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["reps"] >= 60,
                f"Always in the flow: {fmt_num(F['reps'])} replies"),
        ]
    if title == "The Peacemaker":
        return [
            _sg(3, P["pos"] >= 75 and F["pos_ratio"] is not None
                and F["pos_ratio"] >= 60,
                lambda: f"Kind tone: {F['pos_ratio']}% of up or down "
                        f"messages are positive"),
            _sg(3, P["partners"] >= 75 and F["partners"] >= 3,
                f"Talks with everyone, not just a few: chats alongside "
                f"{fmt_num(F['partners'])} different members"),
            _sg(2, P["neg"] <= 25,
                f"Rarely negative: only {round(F['neg_share'])}% of messages "
                f"read as negative"),
            _sg(1, P["reps"] >= 60,
                f"Answers across the group: {fmt_num(F['reps'])} replies"),
        ]
    if title == "The Observer":
        return [
            _sg(3, P["share"] <= 20,
                f"Talks far less than most: only {F['share']:.1f}% of all "
                f"messages"),
            _sg(3, P["active"] >= 65,
                f"But here most days: active on {round(F['active_ratio'])}% "
                f"of chat days"),
            _sg(2, P["starter"] <= 25,
                f"Watches conversations rather than starting them: "
                f"{round(F['starter_share'])}% of starts"),
            _sg(1, P["neu"] >= 55,
                f"Matter of fact when they do speak: "
                f"{round(F['neu_share'])}% of messages read as neutral"),
        ]
    return []


ARCHETYPES = [
    ("The Social Person", "Talks with many people in the group and takes "
     "part in most chats."),
    ("The Funny Person", "Keeps the chat in a good mood with light and "
     "positive messages."),
    ("The Curious Person", "Asks a lot of questions and wants to know more "
     "about things."),
    ("The Night Person", "Sends most messages late at night."),
    ("The Deep Thinker", "Sends fewer messages but writes them in full "
     "detail."),
    ("The Practical Person", "Sends short and useful messages that get to "
     "the point."),
    ("The Helpful Person", "Replies to others and helps when someone asks a "
     "question."),
    ("The Motivator", "Sends positive messages and encourages other people."),
    ("The Planner", "Organized, regular, daytime."),
    ("The Good Listener", "Reads a lot, replies thoughtfully."),
    ("The Early Riser", "Sends most messages early in the morning."),
    ("The Reliable Person", "Active on most days and replies to others on a "
     "regular basis."),
    ("The Entertainer", "Shares media and keeps the chat in a good mood."),
    ("The Problem Solver", "Shares links and answers."),
    ("The Quiet Person", "Sends few messages compared to other people in "
     "the group."),
    ("The Energetic Person", "Sends many messages in a short time and joins "
     "chats quickly."),
    ("The Storyteller", "Sends long messages with full details about "
     "things."),
    ("The Debater", "Asks questions and gives detailed replies in "
     "discussions."),
    ("The Sharer", "Shares media and links with the group on a regular "
     "basis."),
    ("The Emoji Person", "Uses a lot of emojis in most messages."),
    ("The Group's Main Person", "Sends the most messages and starts many "
     "chats in this group."),
    ("The Question Asker", "Asks more questions than most people in the "
     "group."),
    ("The Long Writer", "Writes long messages most of the time."),
    ("The Short Texter", "Fast, brief and always in the chat."),
    ("The Peacemaker", "Keeps the chat tone positive and speaks in a "
     "friendly way."),
    ("The Observer", "Active on many days but sends few messages."),
]

ARCHETYPE_AFFINITY = {
    "The Social Person": lambda F, P: round(0.45 * P["share"]
                                            + 0.3 * P["starter"]
                                            + 0.25 * P["speed"]),
    "The Funny Person": lambda F, P: round(0.4 * (F["pos_ratio"] or 50)
                                           + 0.3 * P["emo"] + 0.3 * P["express"]),
    "The Curious Person": lambda F, P: round(0.55 * P["q"]
                                             + 0.45 * P["link_share"]),
    "The Night Person": lambda F, P: round(0.6 * P["night"]
                                           + 0.4 * P["after_mid"]),
    "The Deep Thinker": lambda F, P: round(0.5 * P["avg_words"]
                                           + 0.3 * P["long"]
                                           + 0.2 * (100 - P["short"])),
    "The Practical Person": lambda F, P: round(0.45 * P["short"]
                                               + 0.3 * (100 - P["avg_words"])
                                               + 0.25 * P["day"]),
    "The Helpful Person": lambda F, P: round(0.35 * P["reps"]
                                             + 0.25 * P["link_share"]
                                             + 0.2 * P["partners"]
                                             + 0.2 * P["speed"]),
    "The Motivator": lambda F, P: round(0.5 * (F["pos_ratio"] or 50)
                                        + 0.3 * P["pos"] + 0.2 * P["catalyst"]),
    "The Planner": lambda F, P: round(0.45 * P["consistency"]
                                      + 0.3 * P["day"] + 0.25 * P["active"]),
    "The Good Listener": lambda F, P: round(0.4 * P["reps"]
                                            + 0.3 * (100 - P["share"])
                                            + 0.3 * P["slow"]),
    "The Early Riser": lambda F, P: round(0.6 * P["early"]
                                          + 0.4 * P["active"]),
    "The Reliable Person": lambda F, P: round(0.45 * P["active"]
                                              + 0.3 * P["consistency"]
                                              + 0.25 * P["fast"]),
    "The Entertainer": lambda F, P: round(0.35 * P["media"] + 0.3 * P["emo"]
                                          + 0.35 * P["express"]),
    "The Problem Solver": lambda F, P: round(0.4 * P["link_share"]
                                             + 0.3 * P["reps"]
                                             + 0.3 * P["avg_words"]),
    "The Quiet Person": lambda F, P: round(0.5 * (100 - P["share"])
                                           + 0.3 * (100 - P["starter"])
                                           + 0.2 * P["neu"]),
    "The Energetic Person": lambda F, P: round(0.45 * P["hour_conc"]
                                               + 0.3 * P["share"]
                                               + 0.25 * P["fast"]),
    "The Storyteller": lambda F, P: round(0.4 * P["long"]
                                          + 0.3 * P["avg_words"]
                                          + 0.3 * P["media"]),
    "The Debater": lambda F, P: round(0.35 * P["q"] + 0.3 * P["reps"]
                                      + 0.35 * P["avg_words"]),
    "The Sharer": lambda F, P: round(0.4 * P["media"]
                                     + 0.4 * P["link_share"]
                                     + 0.2 * P["express"]),
    "The Emoji Person": lambda F, P: round(0.6 * P["emo"]
                                           + 0.4 * P["express"]),
    "The Group's Main Person": lambda F, P: round(0.35 * P["share"]
                                                  + 0.3 * P["starter"]
                                                  + 0.35 * P["catalyst"]),
    "The Question Asker": lambda F, P: round(0.65 * P["q"]
                                             + 0.35 * P["questions"]),
    "The Long Writer": lambda F, P: round(0.6 * P["avg_words"]
                                          + 0.4 * P["long"]),
    "The Short Texter": lambda F, P: round(0.45 * P["short"]
                                           + 0.3 * (100 - P["avg_words"])
                                           + 0.25 * P["speed"]),
    "The Peacemaker": lambda F, P: round(0.35 * P["pos"]
                                         + 0.35 * P["partners"]
                                         + 0.3 * P["reps"]),
    "The Observer": lambda F, P: round(0.4 * (100 - P["share"])
                                       + 0.4 * P["active"] + 0.2 * P["neu"]),
}


def predict_type(user, stats, feats):
    """Score the 26 archetypes against this group and return the top 3.

    Same guardrails as the demo: the top sender who also starts the most
    chats cannot land on a low social type, the fastest short replier
    cannot be a Deep Thinker, and the most night active member ranks
    Night Person first. Weak matches return No clear type yet.
    """
    per_user = stats["per_user"]
    users = stats["users"]
    F = feats[user]
    p = per_user[user]

    def arr(key):
        return [feats[u][key] for u in users
                if feats[u].get(key) is not None]

    def med(key):
        vals = sorted(arr(key))
        return vals[len(vals) // 2] if vals else 0

    def pct(key, v):
        return _percentile(arr(key), v)

    # reply speed percentile: a lower median gap means a faster replier
    speed_vals = [feats[u]["rep_med"] for u in users
                  if feats[u]["reps"] >= 3 and feats[u]["rep_med"] is not None]
    speed_pct = 50
    if F["rep_med"] is not None and F["reps"] >= 3 and len(speed_vals) > 1:
        slower = sum(1 for x in speed_vals if x > F["rep_med"])
        eq = sum(1 for x in speed_vals if x == F["rep_med"])
        speed_pct = clamp(round((slower + 0.5 * max(eq - 1, 0))
                                / (len(speed_vals) - 1) * 100))

    P = {
        "share": pct("share", F["share"]),
        "starter": pct("starter_share", F["starter_share"]),
        "q": pct("q_rate", F["q_rate"]),
        "questions": pct("questions", F["questions"]),
        "links": pct("links", F["links"]),
        "link_share": pct("link_share", F["link_share"]),
        "emo": pct("emo_per_msg", F["emo_per_msg"]),
        "media": pct("media_share", F["media_share"]),
        "avg_words": pct("avg_words", F["avg_words"]),
        "short": pct("short_pct", F["short_pct"]),
        "long": pct("long_pct", F["long_pct"]),
        "pos": pct("pos_share", F["pos_share"]),
        "neg": pct("neg_share", F["neg_share"]),
        "neu": pct("neu_share", F["neu_share"]),
        "night": pct("night_share", F["night_share"]),
        "early": pct("early_share", F["early_share"]),
        "day": pct("day_share", F["day_share"]),
        "after_mid": pct("after_mid_share", F["after_mid_share"]),
        "active": pct("active_ratio", F["active_ratio"]),
        "hour_conc": pct("hour_conc", F["hour_conc"]),
        "consistency": pct("consistency", F["consistency"]),
        "express": pct("express", F["express"]),
        "reps": pct("reps", F["reps"]),
        "catalyst": pct("catalyst_pct", F["catalyst_pct"]),
        "partners": pct("partners", F["partners"]),
        "fast": pct("fast_pct", F["fast_pct"]),
        "slow": pct("slow_pct", F["slow_pct"]),
        "speed": speed_pct,
    }
    M = {
        "share": med("share"),
        "q": med("q_rate"),
        "avg_words": med("avg_words"),
        "night": med("night_share"),
        "short": med("short_pct"),
        "emo": med("emo_per_msg"),
    }
    flags = {
        "top_sender": F["share"] > 0
            and F["share"] >= max(arr("share"), default=0),
        "top_starter": F["starters"] >= 2
            and F["starter_share"] >= max(arr("starter_share"), default=0),
        "most_night": F["night_share"] >= 25
            and F["night_share"] >= max(arr("night_share"), default=0),
        "most_early": F["early_share"] >= 15
            and F["early_share"] >= max(arr("early_share"), default=0),
        "fastest": F["rep_med"] is not None and F["reps"] >= 5
            and speed_pct >= 90,
    }
    stab = F["stability_score"] if F["stability_score"] is not None else 50
    dims = [
        ("Social", clamp(round(0.5 * P["share"] + 0.3 * P["starter"]
                               + 0.2 * P["speed"])),
         "How much they talk and start, vs the group"),
        ("Expressive", clamp(round(0.6 * P["emo"] + 0.4 * P["media"])),
         "Emojis and media, vs the group"),
        ("Positive", F["pos_ratio"] if F["pos_ratio"] is not None
         else clamp(round(F["pos_share"] * 2)),
         "Positive vs negative tone in their messages"),
        ("Curious", clamp(round(0.6 * P["q"] + 0.4 * P["link_share"])),
         "Questions and links, vs the group"),
        ("Detailed", clamp(round(0.6 * P["avg_words"] + 0.4 * P["long"])),
         "Message length, vs the group"),
        ("Regular", clamp(round(0.7 * P["active"] + 0.3 * stab)),
         "Active days and steady mood"),
    ]

    if F["msgs"] < 10:
        return {
            "insufficient": True,
            "title": "Not enough data yet",
            "desc": (f"Only {fmt_num(F['msgs'])} messages from this person "
                     "in this chat. A person type needs at least 10 messages "
                     "to read reply speed, timing and tone fairly."),
            "matched": 0, "total": 0, "dims": dims, "top3": [],
            "why": [f"Only {fmt_num(F['msgs'])} messages in this chat: too "
                    "few to tell how fast they reply, when they are active, "
                    "or what mood they are usually in."],
        }

    scored = []
    for title, desc in ARCHETYPES:
        signals = (archetype_signals(title, F, P, M, p, flags)
                   + extra_signals(title, F, P, M, flags))
        matched = sum(1 for s in signals if s["ok"])
        uniq = sum(1 for s in signals if s["ok"] and s["w"] >= 3)
        score = sum(s["w"] for s in signals if s["ok"])
        if not uniq:
            score *= 0.5
        elif uniq == 1:
            score *= 0.85
        scored.append({
            "title": title, "desc": desc, "signals": signals,
            "matched": matched, "total": len(signals), "uniq": uniq,
            "score": score,
            "affinity": ARCHETYPE_AFFINITY[title](F, P),
        })
    by_title = {t["title"]: t for t in scored}
    if flags["top_sender"] and flags["top_starter"]:
        for name in ("The Quiet Person", "The Good Listener",
                     "The Deep Thinker", "The Observer"):
            by_title[name]["score"] *= 0.25
        by_title["The Social Person"]["score"] += 3
    elif flags["top_sender"]:
        by_title["The Quiet Person"]["score"] *= 0.3
    if flags["fastest"] and F["short_pct"] >= M["short"]:
        by_title["The Deep Thinker"]["score"] *= 0.25
        by_title["The Long Writer"]["score"] *= 0.25
    ranked = sorted(scored, key=lambda t: (t["score"], t["matched"],
                                           t["affinity"]), reverse=True)
    if flags["most_night"]:
        night = by_title["The Night Person"]
        ranked.remove(night)
        ranked.insert(0, night)
    best = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    top3 = [{"title": t["title"], "matched": t["matched"],
             "total": t["total"]} for t in ranked[:3]]
    weak = (best["matched"] < 3 or best["uniq"] < 1
            or (runner_up is not None
                and (best["score"] - runner_up["score"]) <= 1
                and best["matched"] <= 4))
    why = [s["text"] for s in sorted(
        [s for s in best["signals"] if s["ok"]],
        key=lambda s: -s["w"])]
    if weak:
        if len(why) < 2:
            why.append(f"Share of all messages: {F['share']:.1f}% "
                       f"({fmt_num(F['msgs'])} messages), vs a group median "
                       f"of {M['share']:.1f}%")
            why.append(f"Average message length: {F['avg_words']:.1f} words, "
                       f"vs a group median of {M['avg_words']:.1f}")
        return {
            "weak": True,
            "title": "No clear type yet",
            "desc": (f"Only {best['matched']} of {best['total']} signs "
                     "matched clearly for the closest type, and the top "
                     "matches sit close together, so no single type stands "
                     "out for this person yet."),
            "matched": best["matched"], "total": best["total"],
            "dims": dims, "top3": top3, "why": why[:4],
        }
    return {
        "title": best["title"], "desc": best["desc"],
        "matched": best["matched"], "total": best["total"],
        "dims": dims, "top3": top3, "why": why,
    }


def trait_badges(user, stats, feats):
    """Trait badges with a one line, data backed explanation each."""
    F = feats[user]
    p = stats["per_user"][user]
    traits = []

    def add(prio, title, why):
        traits.append({"prio": prio, "title": title, "why": why})

    peak = F["peak_win"]
    if peak["key"] == "night" and peak["share"] >= 28:
        add(95, "Night Person",
            f"Most active late at night: {round(peak['share'])}% of their "
            f"messages are between {peak['range']}")
    if peak["key"] == "early" and peak["share"] >= 28:
        add(90, "Early Riser",
            f"Sends most messages early in the morning: "
            f"{round(peak['share'])}% of their messages are between "
            f"{peak['range']}")
    if F["active_ratio"] >= 60:
        add(88, "Reliable Person",
            f"Shows up almost every day: active on "
            f"{round(F['active_ratio'])}% of chat days")
    if F["share"] >= 25:
        add(86, "Social Person",
            f"Talks with many people in the group: {F['share']:.1f}% of all "
            f"messages in this chat are theirs")
    if (F["rep_med"] is not None and F["reps"] >= 5
            and F["rep_med"] <= 5):
        add(85, "Fast Replier",
            f"Replies very fast: usually within {fmt_dur(F['rep_med'])}")
    if F["hour_conc"] >= 55:
        add(84, "Energetic Person",
            f"Sends many messages in a short time: {round(F['hour_conc'])}% "
            f"of their messages land in just their top 4 hours")
    if F["starters"] >= 3 and F["starter_share"] >= 20:
        add(82, "Conversation Starter",
            f"Usually the one who starts the chat: started "
            f"{fmt_num(F['starters'])} conversations")
    if (F["pos_ratio"] is not None and F["pos_ratio"] >= 70
            and stats["sent_user"][user]["Positive"] >= 8):
        add(80, "Motivator",
            f"Sends positive messages to others: {F['pos_ratio']}% of their "
            f"up or down messages are positive")
    if F["emo_per_msg"] >= 0.6:
        add(78, "Funny Person",
            f"Keeps the chat in a good mood: averages "
            f"{F['emo_per_msg']:.1f} emojis in every message")
    if F["reps"] >= 10 and F["starter_share"] < 25:
        add(76, "Helpful Person",
            f"Replies to others when they ask for help: "
            f"{fmt_num(F['reps'])} replies to other people")
    if F["media_share"] >= 15 and p["media"] >= 5:
        add(74, "Entertainer",
            f"Shares media with the group: {round(F['media_share'])}% of "
            f"their messages are photos, videos or stickers")
    if F["reps"] >= 8 and F["share"] < 20:
        add(72, "Good Listener",
            f"Listens more than they talk: {fmt_num(F['reps'])} replies, "
            f"but only {F['share']:.1f}% of all messages")
    if F["q_rate"] >= 20 and F["msgs"] >= 10:
        add(70, "Curious Person",
            f"Asks many questions: a question in {round(F['q_rate'])}% of "
            f"their messages")
    if F["links"] >= 8 and F["reps"] >= 8:
        add(68, "Problem Solver",
            f"Shares useful answers and links: {fmt_num(F['links'])} links "
            f"shared")
    if F["consistency"] >= 65:
        add(66, "Planner",
            f"Organized and regular: shows up in a steady routine, active "
            f"on {round(F['active_ratio'])}% of days")
    if F["avg_words"] <= 5.5 and F["short_pct"] >= 45 and F["msgs"] >= 10:
        add(64, "Practical Person",
            f"Short, useful, to the point: averages just "
            f"{F['avg_words']:.1f} words per message")
    if F["share"] >= 30 and F["starter_share"] >= 20:
        add(92, "Group's Main Person",
            f"Sends the most messages in this chat: {F['share']:.1f}% of "
            f"all messages and {round(F['starter_share'])}% of conversation "
            f"starts")
    if F["long_pct"] >= 30 and F["avg_words"] >= 10:
        add(81, "Storyteller",
            f"Writes in full detail: {round(F['long_pct'])}% of messages "
            f"are long ones, averaging {F['avg_words']:.1f} words each")
    if F["q_rate"] >= 15 and F["avg_words"] >= 8 and F["reps"] >= 8:
        add(79, "Debater",
            f"Asks and answers in full: a question in "
            f"{round(F['q_rate'])}% of messages and {fmt_num(F['reps'])} "
            f"replies")
    if F["emo_per_msg"] >= 1.2:
        add(77, "Emoji Person",
            f"Uses many emojis: averages {F['emo_per_msg']:.1f} emojis in "
            f"every message")
    if F["media_share"] >= 18 and F["links"] >= 4:
        add(75, "Sharer",
            f"Shares media and links with the group: "
            f"{round(F['media_share'])}% of messages are media and "
            f"{fmt_num(F['links'])} links shared")
    if (F["pos_ratio"] is not None and F["pos_ratio"] >= 65
            and F["reps"] >= 8):
        add(73, "Peacemaker",
            f"Keeps the tone kind: {F['pos_ratio']}% of up or down messages "
            f"are positive, with {fmt_num(F['reps'])} replies across the "
            f"group")
    if F["q_rate"] >= 30 and F["msgs"] >= 10:
        add(71, "Question Asker",
            f"Asks many questions: a question in {round(F['q_rate'])}% of "
            f"messages")
    if F["avg_words"] >= 16:
        add(67, "Long Writer",
            f"Writes proper long messages: averages "
            f"{F['avg_words']:.1f} words each")
    if F["share"] <= 8 and F["active_ratio"] >= 50 and F["msgs"] >= 10:
        add(58, "Observer",
            f"Here most days but talks little: active on "
            f"{round(F['active_ratio'])}% of days with only "
            f"{F['share']:.1f}% of messages")
    if F["avg_words"] <= 4.5 and F["short_pct"] >= 60 and F["msgs"] >= 10:
        add(56, "Short Texter",
            f"Fast and brief: averages just {F['avg_words']:.1f} words per "
            f"message")
    if F["avg_words"] >= 12:
        add(60, "Deep Thinker",
            f"Writes proper, thought out messages: averages "
            f"{F['avg_words']:.1f} words each")
    if peak["key"] == "eve" and peak["share"] >= 28:
        add(45, "Social",
            f"Most social in the evening: {round(peak['share'])}% of "
            f"messages between {peak['range']}")
    if peak["key"] == "day" and peak["share"] >= 28:
        add(42, "Regular",
            f"A daytime regular: {round(peak['share'])}% of messages "
            f"between {peak['range']}")
    if F["share"] <= 6 and F["msgs"] >= 10:
        add(38, "Quiet Person",
            f"Sends few messages: only {F['share']:.1f}% of messages in "
            f"this chat")
    traits.sort(key=lambda t: -t["prio"])
    return traits


def psych_profile(user, stats, feats):
    """Full psychology profile for one member (counts and timing only)."""
    F = feats[user]
    p = stats["per_user"][user]
    prediction = predict_type(user, stats, feats)
    traits = trait_badges(user, stats, feats)
    top_trait = traits[0] if traits else {
        "title": "Easy going",
        "why": f"Shows up and joins in: {F['share']:.1f}% of all messages",
    }
    if F["starters"] >= 3 and F["starter_share"] >= 25:
        role, role_why = "Conversation Starter", (
            f"Usually the one who starts the chat: started "
            f"{round(F['starter_share'])}% of conversations "
            f"({fmt_num(F['starters'])} starts), everyone else joins in")
    elif F["short_pct"] >= 55 and F["reps"] >= 5:
        role, role_why = "Quick with short replies", (
            f"{round(F['short_pct'])}% of their messages are short (5 words "
            f"or fewer): quick reactions more than long posts")
    elif F["reps"] >= 8:
        role, role_why = "Good Listener", (
            f"Does not start much, but always replies: "
            f"{fmt_num(F['reps'])} replies to other people")
    else:
        role, role_why = "Easy going", (
            "A bit of everything: no one habit stands out")
    if F["questions"] >= 5 and F["questions"] >= F["reps"] * 1.5:
        decision = "Curious: asks a lot"
    elif F["reps"] >= 5 and F["questions"] >= F["reps"] * 1.5:
        decision = "Good Listener: answers a lot"
    else:
        decision = "Easy to talk to"
    speed_w = "" if F["rep_med"] is None else (
        "fast replying" if F["rep_med"] <= 5 else
        "quick to reply" if F["rep_med"] <= 30 else
        "slow and thoughtful" if F["rep_med"] >= 120 else "steady")
    tone_w = ("positive and cheerful" if F["pos_ratio"] is not None
              and F["pos_ratio"] >= 60 else
              "serious and practical" if F["pos_ratio"] is not None
              and F["pos_ratio"] <= 35 else "calm and easy going")
    time_w = ("all day" if F["peak_win"]["share"] < 28 else
              "late night" if F["peak_win"]["key"] == "night" else
              "early morning" if F["peak_win"]["key"] == "early" else
              "daytime" if F["peak_win"]["key"] == "day" else "evening")
    kind_w = "deep thinker" if F["avg_words"] >= 11 else "person"
    role_clause = ("who usually starts the conversation"
                   if role == "Conversation Starter" else
                   "who listens a lot and replies thoughtfully"
                   if role == "Good Listener" else
                   "who mostly jumps in with quick, short replies"
                   if role == "Quick with short replies" else
                   "who joins in whenever they can")
    summary = (f"a {(speed_w + ', ') if speed_w else ''}{tone_w} {time_w} "
               f"{kind_w} {role_clause}")
    return {
        "user": user, "prediction": prediction, "traits": traits,
        "top_trait": top_trait, "role": role, "role_why": role_why,
        "decision": decision, "summary": summary,
        "stability": p["stability"],
    }


# ---------------------------------------------------------------------------
# Trained models (lazy: only after a file is uploaded)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    """Load the trained sentiment and emotion pipelines.

    Returns (sentiment_model, emotion_model, metrics) or (None, None, None)
    when the files are missing or fail to load. Loading a pickled model
    runs its stored code, so any failure falls back to the rule based
    lexicon instead of stopping the app.
    """
    try:
        import joblib

        sent = joblib.load(
            _verified_model_path(
                MODELS_DIR / "sentiment_model.pkl", SENTIMENT_MODEL_SHA256
            )
        )
        emo = joblib.load(
            _verified_model_path(
                MODELS_DIR / "emotion_model.pkl", EMOTION_MODEL_SHA256
            )
        )
        with open(MODELS_DIR / "metrics.json", encoding="utf-8") as fh:
            metrics = json.load(fh)
        return sent, emo, metrics
    except Exception:
        return None, None, None


def score_with_models(text_msgs, sent_model, emo_model, metrics):
    """Score messages with the trained models. Returns (sent, emo) dicts.

    sent: {"counts": Counter, "by_user": {user: Counter}}
    emo:  {"counts": Counter, "by_user": {user: Counter}}
    """
    texts = text_msgs["message"].astype(str).tolist()
    users = text_msgs["user"].tolist()
    sent_pred = list(sent_model.predict(texts))
    emo_pred = list(emo_model.predict(texts))
    emo_labels = metrics["emotion"]["labels"]
    sent_counts: Counter = Counter()
    sent_user: dict = defaultdict(Counter)
    emo_counts: Counter = Counter()
    emo_user: dict = defaultdict(Counter)
    for user, s, e in zip(users, sent_pred, emo_pred):
        s = str(s).capitalize()
        if s not in SENTIMENT_LABELS:
            s = "Neutral"
        e_label = emo_labels[int(e)].capitalize()
        sent_counts[s] += 1
        sent_user[user][s] += 1
        emo_counts[e_label] += 1
        emo_user[user][e_label] += 1
    return ({"counts": sent_counts, "by_user": dict(sent_user)},
            {"counts": emo_counts, "by_user": dict(emo_user)})


# ---------------------------------------------------------------------------
# PDF export (fpdf2; counts only, no message text)
# ---------------------------------------------------------------------------
def _pdf_text(text) -> str:
    """Keep only Latin 1 characters for the built in PDF font."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def build_pdf(stats, psych_titles, sent_source, sent_counts, emo_counts):
    """Overall report PDF as bytes. Raises if fpdf2 is unavailable."""
    from fpdf import FPDF

    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _pdf_text("WhatsApp Chat Analyzer report"), new_x="LMARGIN",
            new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _pdf_text("Counts and statistics only. No message text is "
                            "included in this report."), new_x="LMARGIN",
            new_y="NEXT")
    pdf.cell(0, 6, _pdf_text("Report date: "
                            + datetime.now().strftime("%d %b %Y")),
            new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    def heading(text):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, _pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)

    def line(label, value):
        pdf.cell(0, 6, _pdf_text(f"{label}: {value}"), new_x="LMARGIN",
                new_y="NEXT")

    heading("Overview")
    line("Total messages", fmt_num(stats["total"]))
    line("Total words", fmt_num(stats["total_words"]))
    line("Media shared", fmt_num(stats["media"]))
    line("Links shared", fmt_num(stats["links"]))
    line("Members", fmt_num(stats["senders"]))
    line("Active days", fmt_num(stats["active_days"]))
    streak_txt = f"{stats['streak_len']} days"
    if stats["streak_len"] > 1 and stats["streak_from"] is not None:
        streak_txt += (f" ({fmt_date(stats['streak_from'])} to "
                       f"{fmt_date(stats['streak_to'])})")
    line("Longest active streak", streak_txt)
    if stats["date_min"] is not None:
        line("Date range", fmt_range(stats["date_min"], stats["date_max"]))
    pdf.ln(4)

    heading("Members")
    widths = [30, 22, 16, 20, 16, 16, 24, 26]
    headers = ["Member", "Messages", "Share", "Words", "Media", "Links",
               "Active days", "Engagement"]
    pdf.set_font("Helvetica", "B", 9)
    for w, h in zip(widths, headers):
        pdf.cell(w, 6, _pdf_text(h), border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for user in stats["users"]:
        p = stats["per_user"][user]
        if pdf.get_y() > 260:
            pdf.add_page()
        row = [display_name(user), fmt_num(p["msgs"]),
               f"{p['share']:.1f}%", fmt_num(p["words"]),
               fmt_num(p["media"]), fmt_num(p["links"]),
               fmt_num(p["active_days"]), str(p["engagement"])]
        for w, v in zip(widths, row):
            pdf.cell(w, 6, _pdf_text(v), border=1)
        pdf.ln()
    pdf.ln(4)

    heading("Most common words (top 20)")
    latin_words = [(w, c) for w, c in stats["word_counter"].most_common(20)
                   if w.encode("latin-1", "ignore").decode("latin-1") == w]
    for i, (w, c) in enumerate(latin_words, start=1):
        line(f"{i}. {w}", fmt_num(c))
    pdf.ln(4)

    heading(f"Sentiment ({sent_source})")
    for label in SENTIMENT_LABELS:
        line(label, fmt_num(sent_counts.get(label, 0)))
    pdf.ln(4)

    heading("Emotion")
    for label in EMOTION_LABELS:
        line(label, fmt_num(emo_counts.get(label, 0)))
    pdf.ln(4)

    real_type_rows = []
    for user in stats["users"]:
        title = psych_titles.get(user, "")
        if title and title not in {"No data", "Not enough data yet",
                                   "No clear type yet"}:
            real_type_rows.append((display_name(user), title))
    if real_type_rows:
        heading("Predicted person type")
        for name, title in real_type_rows:
            line(name, title)
        pdf.ln(4)
        pdf.set_font("Helvetica", "I", 9)
        pdf.multi_cell(0, 6, _pdf_text(
            "Person types are rule based predictions from chat counts and "
            "timing only. This is not a clinical psychological assessment or a "
            "personality test."))
    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="WhatsApp Chat Analyzer", layout="wide")
st.title("WhatsApp Chat Analyzer")
st.caption("Upload a WhatsApp chat export to see counts, patterns and "
           "insights. All analysis runs locally and no message text is "
           "shown.")


@st.cache_data(show_spinner=False)
def get_analysis(data: bytes, filename: str):
    df, report = parse_bytes(data, filename, anonymise=True)
    stats = build_stats(df)
    feats = psych_features(stats)
    return df, report, stats, feats


def show_kpis(stats):
    st.header("Overview")
    row1 = st.columns(4)
    row1[0].metric("Total messages", fmt_num(stats["total"]))
    row1[1].metric("Total words", fmt_num(stats["total_words"]))
    row1[2].metric("Media shared", fmt_num(stats["media"]))
    row1[3].metric("Links shared", fmt_num(stats["links"]))
    row2 = st.columns(4)
    row2[0].metric("Active days", fmt_num(stats["active_days"]))
    streak = f"{stats['streak_len']} days"
    streak_range = ""
    if stats["streak_len"] > 1 and stats["streak_from"] is not None:
        streak_range = fmt_range(stats["streak_from"], stats["streak_to"])
    row2[1].metric("Longest active streak", streak, streak_range or None)
    row2[2].metric("Members", fmt_num(stats["senders"]))
    date_range = ""
    if stats["date_min"] is not None:
        date_range = fmt_range(stats["date_min"], stats["date_max"])
    row2[3].metric("Date range", date_range or "No data")


def show_activity(stats):
    st.header("Activity")
    st.subheader("Messages per month")
    if stats["monthly_values"]:
        fig = bar_chart(stats["monthly_values"], stats["month_labels"],
                        "Messages per month")
        st.pyplot(fig)
        plt.close(fig)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Messages by hour of day")
        fig = bar_chart(stats["hour_values"],
                        [str(h) for h in range(24)],
                        "Messages by hour of day")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Messages by weekday")
        fig = bar_chart(stats["weekday_values"], stats["weekday_names"],
                        "Messages by weekday")
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Activity heatmap (7 by 24)")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    img = ax.imshow(stats["heat"], cmap="Greens", aspect="auto")
    ax.set_xticks(range(24))
    ax.set_xticklabels([str(h) for h in range(24)], fontsize=8)
    ax.set_yticks(range(7))
    ax.set_yticklabels(stats["weekday_names"], fontsize=9)
    ax.set_xlabel("Hour of day", fontsize=10)
    ax.set_title("Activity heatmap (7 by 24)", fontsize=11, loc="left")
    fig.colorbar(img, ax=ax, shrink=0.85)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_members(stats):
    st.header("Members")
    counts = sorted(((p["msgs"], u) for u, p in stats["per_user"].items()),
                    reverse=True)
    top = counts[:8]
    rest = counts[8:]
    labels = [display_name(u) for _, u in top]
    values = [n for n, _ in top]
    if rest:
        labels.append(f"Others ({len(rest)} more)")
        values.append(sum(n for n, _ in rest))
    st.subheader("Messages by member (top 8 and others)")
    fig = bar_chart(values, labels, "Messages by member", horizontal=True,
                    height=3.4)
    st.pyplot(fig)
    plt.close(fig)
    query = st.text_input("Search members", "",
                          placeholder="Type a member name")
    rows = []
    for user in stats["users"]:
        p = stats["per_user"][user]
        top_words = ", ".join(
            w for w, _ in stats["user_words"][user].most_common(5))
        rows.append({
            "Member": display_name(user),
            "Messages": p["msgs"],
            "Share": round(p["share"], 1),
            "Words": p["words"],
            "Media": p["media"],
            "Links": p["links"],
            "Emojis": p["emojis"],
            "Active days": p["active_days"],
            "Top words": top_words,
        })
    table = pd.DataFrame(rows).sort_values("Messages", ascending=False)
    if query.strip():
        q = query.strip().lower()
        table = table[table["Member"].str.lower().str.contains(q, regex=False)]
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.caption("Every member is listed: messages, share, words, media, "
               "links, emojis, and each member's top 5 words.")


def show_words(stats):
    st.header("Words")
    st.subheader("Word cloud")
    cloud_ok = False
    if stats["word_counter"]:
        try:
            from wordcloud import WordCloud

            wc = WordCloud(width=900, height=420,
                           background_color="white", colormap="Greens",
                           max_words=100, random_state=42,
                           font_path=cloud_font_path())
            wc.generate_from_frequencies(
                dict(stats["word_counter"].most_common(100)))
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            cloud_ok = True
        except Exception:
            cloud_ok = False
    if not cloud_ok:
        st.caption("Word cloud unavailable, showing the top 20 words as a "
                   "chart instead.")
        top = stats["word_counter"].most_common(20)
        if top:
            fig = bar_chart([c for _, c in top], [w for w, _ in top],
                            "Most common words (top 20)", horizontal=True,
                            height=4.5)
            st.pyplot(fig)
            plt.close(fig)
    st.subheader("Most common words (top 20)")
    top20 = stats["word_counter"].most_common(20)
    table = pd.DataFrame(
        [{"Rank": i + 1, "Word": w, "Count": c}
         for i, (w, c) in enumerate(top20)])
    st.dataframe(table, use_container_width=True, hide_index=True)


def show_emoji(stats):
    st.header("Emoji")
    st.subheader("Top emojis")
    top = stats["emoji_counter"].most_common(10)
    if top:
        # Rank numbers, not emoji glyphs, label the bars: matplotlib has
        # no colour emoji font, so glyphs would render as boxes. The
        # table below shows each emoji with its count.
        ranks = [str(i + 1) for i in range(len(top))]
        fig = bar_chart([c for _, c in top], ranks,
                        "Top emojis (rank order)", horizontal=True,
                        height=3.4)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Emoji in rank order. The table below shows each emoji "
                   "with its count.")
        table = pd.DataFrame(
            [{"Rank": i + 1, "Emoji": e, "Count": c} for i, (e, c) in
             enumerate(stats["emoji_counter"].most_common(20))])
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.caption("No emojis found in this chat.")


def show_sentiment(stats):
    st.header("Sentiment and Emotion")
    text_msgs = stats["text_msgs"]
    sent_model, emo_model, metrics = load_models()
    sent_counts = stats["sent_counts"]
    sent_by_user = stats["sent_user"]
    emo_counts = stats["emo_counts"]
    emo_by_user = stats["emo_user"]
    if sent_model is not None and emo_model is not None and metrics:
        try:
            model_sent, model_emo = score_with_models(
                text_msgs, sent_model, emo_model, metrics)
            sent_counts = model_sent["counts"]
            sent_by_user = model_sent["by_user"]
            emo_counts = model_emo["counts"]
            emo_by_user = model_emo["by_user"]
            source = "Trained model"
            s_acc = metrics["sentiment"]["accuracy"]
            s_f1 = metrics["sentiment"]["macro_f1"]
            e_acc = metrics["emotion"]["accuracy"]
            e_f1 = metrics["emotion"]["macro_f1"]
            st.caption(
                f"{source}: sentiment model accuracy {s_acc:.3f}, macro F1 "
                f"{s_f1:.4f} on its held out test set. Emotion model test "
                f"accuracy {e_acc:.4f}, macro F1 {e_f1:.4f}.")
            st.caption("These models were trained on YouTube comments and "
                       "social media text, not on WhatsApp chat, so accuracy "
                       "on WhatsApp messages will differ.")
        except Exception:
            source = "Rule based, not a trained model"
            st.caption(f"{source}: the trained models could not score this "
                       "chat, so a small word list is used instead.")
    else:
        source = "Rule based, not a trained model"
        st.caption(f"{source}: each message is scored with a small English "
                   "and Hinglish word list. No trained model is used.")
    st.subheader("Sentiment")
    values = [sent_counts.get(label, 0) for label in SENTIMENT_LABELS]
    fig = bar_chart(values, SENTIMENT_LABELS, "Sentiment")
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Sentiment by member (share of their messages)")
    rows = []
    for user in stats["users"]:
        su = sent_by_user.get(user, Counter())
        tot = sum(su.values()) or 1
        rows.append({
            "Member": display_name(user),
            "Positive": round(su.get("Positive", 0) / tot * 100, 1),
            "Neutral": round(su.get("Neutral", 0) / tot * 100, 1),
            "Negative": round(su.get("Negative", 0) / tot * 100, 1),
            "Messages": int(tot),
        })
    table = pd.DataFrame(rows).sort_values("Messages", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.subheader("Emotion")
    st.caption("Messages are matched against small word lists for six "
               "emotions. A message can match more than one emotion, or "
               "none." if source.startswith("Rule") else
               "Each message gets one emotion label from the trained model.")
    values = [emo_counts.get(label, 0) for label in EMOTION_LABELS]
    fig = bar_chart(values, EMOTION_LABELS, "Emotion")
    st.pyplot(fig)
    plt.close(fig)
    return source, sent_counts, emo_counts


def show_links(stats):
    st.header("Links and message length")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top shared domains")
        top = stats["domain_counter"].most_common(10)
        if top:
            fig = bar_chart([c for _, c in top], [d for d, _ in top],
                            "Top shared domains", horizontal=True, height=3.4)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.caption("No links found in this chat.")
    with col2:
        st.subheader("Message length distribution")
        labels = ["1 to 5 words", "6 to 15 words", "16 to 40 words",
                  "41 or more words"]
        fig = bar_chart(stats["len_buckets"], labels,
                        "Message length distribution")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Average message length: "
                   f"{stats['len_avg']:.1f} words. Median message length: "
                   f"{stats['len_med']:.0f} words.")


def show_engagement(stats):
    st.header("Member engagement and conversation starters")
    st.caption("Engagement score 0 to 100 combines talk share, starts, "
               "reply speed and active days. Reliability is replies within "
               "5 minutes. Catalyst is messages answered within 10 minutes.")
    rows = []
    for user in stats["users"]:
        p = stats["per_user"][user]
        peak = p["peak_window"]
        if peak is None:
            peak_txt = "No data"
        else:
            peak_txt = (f"{fmt_hour(peak[0])} to "
                        f"{fmt_hour((peak[0] + 2) % 24)}, median "
                        f"{fmt_dur(peak[1])}")
        rows.append({
            "Member": display_name(user),
            "Engagement": p["engagement"],
            "Reply reliability": ("No data" if p["reply_reliability"] is None
                                  else f"{round(p['reply_reliability'])}% of "
                                  f"{fmt_num(p['reps'])} replies"),
            "Catalyst rate": ("No data" if p["catalyst_pct"] is None
                              else f"{p['catalyst_pct']}%"),
            "Active days": p["active_days"],
            "Peak window": peak_txt,
        })
    table = pd.DataFrame(rows).sort_values("Engagement", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.subheader("Conversation starters (after 6 or more hours of silence)")
    items = sorted(stats["starters"].items(), key=lambda kv: -kv[1])
    top = items[:8]
    rest = items[8:]
    labels = [display_name(u) for u, _ in top]
    values = [n for _, n in top]
    if rest:
        labels.append(f"Others ({len(rest)} more)")
        values.append(sum(n for _, n in rest))
    if values and sum(values) > 0:
        fig = bar_chart(values, labels, "Conversation starters",
                        horizontal=True, height=3.4)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.caption("No conversation starters in this chat.")


def show_psychology(stats, feats):
    st.header("Person Psychology Insights")
    st.caption("Rule based from chat counts and timing only. This is not a "
               "clinical psychological assessment or a personality test. "
               "Profiles are based on the full chat.")
    options = stats["users"]
    selected = st.selectbox("Choose a member", options,
                            format_func=display_name)
    prof = psych_profile(selected, stats, feats)
    pred = prof["prediction"]
    st.subheader(f"Predicted type: {pred['title']}")
    st.write(pred["desc"])
    st.caption(f"Matched {pred['matched']} of {pred['total']} signs.")
    if pred.get("top3"):
        st.write("Top 3 closest types:")
        for t in pred["top3"]:
            st.write(f"{t['title']}: {t['matched']} of {t['total']} signs "
                     f"matched")
    st.write("Why this type:")
    for line in pred.get("why", [])[:4]:
        st.write(f"Because {line[0].lower()}{line[1:]}")
    st.subheader("Dimensions (vs the group)")
    for label, value, _src in pred["dims"]:
        st.write(label)
        st.progress(int(value))
    st.subheader("In short")
    st.write(prof["summary"])
    st.subheader("Conversation role")
    st.write(f"{prof['role']}: {prof['role_why']}")
    st.write(f"Decision style: {prof['decision']}")
    st.write(f"Mood stability: {prof['stability']}")
    st.subheader("Top trait")
    st.write(f"{prof['top_trait']['title']}: {prof['top_trait']['why']}")
    st.subheader("Trait badges")
    for trait in prof["traits"][:8]:
        st.write(f"{trait['title']}: {trait['why']}")
    st.subheader("All members at a glance")
    rows = []
    titles = {}
    for user in stats["users"]:
        p2 = predict_type(user, stats, feats)
        titles[user] = p2["title"]
        tr = trait_badges(user, stats, feats)
        rows.append({
            "Member": display_name(user),
            "Predicted type": p2["title"],
            "Top trait": tr[0]["title"] if tr else "Easy going",
            "Messages": stats["per_user"][user]["msgs"],
            "Share": round(stats["per_user"][user]["share"], 1),
        })
    table = pd.DataFrame(rows).sort_values("Messages", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)
    return titles


def show_export(stats, psych_titles, sent_source, sent_counts, emo_counts):
    st.header("Export")
    st.caption("Downloads contain counts only. No message text is included.")
    rows = []
    for user in stats["users"]:
        p = stats["per_user"][user]
        rows.append({
            "Member": display_name(user),
            "Messages": p["msgs"],
            "Share": round(p["share"], 1),
            "Words": p["words"],
            "Avg words": round(p["avg_words"], 1),
            "Media": p["media"],
            "Links": p["links"],
            "Emojis": p["emojis"],
            "Active days": p["active_days"],
            "First message": fmt_date(p["first"]),
            "Last message": fmt_date(p["last"]),
            "Questions": p["questions"],
            "Starters": p["starters"],
            "Replies": p["reps"],
            "Median reply": fmt_dur(p["rep_med"]),
            "Engagement": p["engagement"],
            "Predicted type": psych_titles.get(user, "No data"),
        })
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    st.download_button("Download per user CSV", csv_bytes,
                       file_name="per user summary.csv", mime="text/csv")
    try:
        pdf_bytes = build_pdf(stats, psych_titles, sent_source,
                              sent_counts, emo_counts)
        st.download_button("Download overall report (PDF)", pdf_bytes,
                           file_name="chat report.pdf",
                           mime="application/pdf")
    except Exception:
        st.caption("PDF export is unavailable because fpdf2 is not "
                   "installed.")


def main():
    uploaded = st.file_uploader(
        "Upload a WhatsApp chat export (.txt or .zip)", type=["txt", "zip"])
    if uploaded is None:
        st.info("Upload a WhatsApp .txt export, or a .zip file containing "
                "one, to begin.")
        return
    data = uploaded.getvalue()
    with st.spinner("Parsing your chat export..."):
        df, report, stats, feats = get_analysis(data, uploaded.name)
    if stats["total"] == 0:
        st.error("No messages could be parsed from this file. Check that "
                 "it is a WhatsApp chat export.")
        return
    fmt = FORMAT_DISPLAY.get(report["format_detected"],
                             clean_text(report["format_detected"]))
    st.caption(f"Export format: {fmt}. Date order: "
               f"{clean_text(report['date_order'])}. "
               f"{fmt_num(report['messages_parsed'])} messages from "
               f"{fmt_num(report['senders'])} members.")
    if report["warnings"]:
        with st.expander("Parse notes"):
            for w in report["warnings"]:
                st.write(clean_text(w))
    show_kpis(stats)
    show_activity(stats)
    show_members(stats)
    show_words(stats)
    show_emoji(stats)
    sent_source, sent_counts, emo_counts = show_sentiment(stats)
    show_links(stats)
    show_engagement(stats)
    psych_titles = show_psychology(stats, feats)
    show_export(stats, psych_titles, sent_source, sent_counts, emo_counts)


main()


def extra_signals(title, F, P, M, flags):
    """The remaining four signals per archetype from the demo, so each
    type is scored on eight signals like the browser demo. Merged with
    the four in archetype_signals by predict_type."""
    if title == "The Social Person":
        return [
            _sg(3, P["partners"] >= 75 and F["partners"] >= 3,
                f"Talks with almost everyone: chats alongside "
                f"{fmt_num(F['partners'])} different members"),
            _sg(2, P["speed"] >= 60 and F["rep_med"] is not None,
                f"Replies fast: usually within {fmt_dur(F['rep_med'])}"),
            _sg(2, P["active"] >= 60,
                f"Shows up more than {P['active']}% of members: active on "
                f"{fmt_num(F['active_days'])} days"),
            _sg(1, P["emo"] >= 50,
                f"Friendly tone: {F['emo_per_msg']:.2f} emojis per message"),
        ]
    if title == "The Funny Person":
        return [
            _sg(3, P["express"] >= 75,
                f"More expressive than {P['express']}% of members: "
                f"expressiveness {F['express']} of 100"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 55,
                lambda: f"People reply after their messages: "
                        f"{F['catalyst_pct']}% get a reply within 10 minutes"),
            _sg(1, F["starters"] >= 2,
                f"Starts chats in a good mood too: started "
                f"{fmt_num(F['starters'])} conversations"),
            _sg(1, F["stability_score"] is not None
                and F["stability_score"] >= 55,
                lambda: f"Good mood is steady: stability score "
                        f"{F['stability_score']} of 100"),
        ]
    if title == "The Curious Person":
        return [
            _sg(2, P["questions"] >= 75,
                f"Has asked {fmt_num(F['questions'])} questions in total, "
                f"more than {P['questions']}% of members"),
            _sg(2, P["links"] >= 70 and F["links"] >= 3,
                f"Shares new things: {fmt_num(F['links'])} links shared"),
            _sg(2, P["starter"] >= 50 and F["starters"] >= 2,
                f"Starts chats by bringing something new: "
                f"{fmt_num(F['starters'])} starts"),
            _sg(1, P["active"] >= 40,
                f"Around enough to explore: active on "
                f"{round(F['active_ratio'])}% of days"),
        ]
    if title == "The Night Person":
        return [
            _sg(3, P["after_mid"] >= 75 and F["after_mid_share"] >= 5,
                f"Often up past midnight: {round(F['after_mid_share'])}% of "
                f"messages after midnight"),
            _sg(2, F["peak_win"]["key"] == "night",
                f"Their favourite window is the night: "
                f"{round(F['peak_win']['share'])}% of messages between "
                f"{F['peak_win']['range']}"),
            _sg(1, P["q"] >= 50,
                f"Asks plenty: a question in {round(F['q_rate'])}% of "
                f"messages"),
            _sg(1, F["links"] >= 3,
                f"Shares links worth reading: {fmt_num(F['links'])} links"),
        ]
    if title == "The Deep Thinker":
        return [
            _sg(3, P["short"] <= 25
                or (F["short_pct"] <= 10 and P["short"] <= 50),
                f"Rarely fires off short replies: only "
                f"{round(F['short_pct'])}% of messages are 5 words or fewer"),
            _sg(2, P["emo"] <= 40,
                f"Restrained style: {F['emo_per_msg']:.2f} emojis per "
                f"message"),
            _sg(1, F["links"] >= 3 or P["q"] >= 55,
                (f"Shares useful things: {fmt_num(F['links'])} links shared"
                 if F["links"] >= 3 else
                 f"Asks thoughtful questions: a question in "
                 f"{round(F['q_rate'])}% of messages")),
            _sg(1, P["neu"] >= 50,
                f"Mostly measured tone: {round(F['neu_share'])}% of messages "
                f"read as neutral"),
        ]
    if title == "The Practical Person":
        return [
            _sg(3, P["emo"] <= 30,
                f"Plain style: hardly uses emojis "
                f"({F['emo_per_msg']:.2f} per message)"),
            _sg(2, P["q"] <= 45,
                f"Asks little: a question in only {round(F['q_rate'])}% of "
                f"messages"),
            _sg(1, P["active"] >= 45,
                f"A regular here: active on {round(F['active_ratio'])}% of "
                f"chat days"),
            _sg(1, P["link_share"] <= 50,
                f"Rarely shares links: {F['link_share']:.1f}% of messages"),
        ]
    if title == "The Helpful Person":
        return [
            _sg(3, F["links"] >= 5 and P["link_share"] >= 65,
                f"Shares useful links and resources: {fmt_num(F['links'])} "
                f"links"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 60,
                lambda: f"People respond to their help: "
                        f"{F['catalyst_pct']}% of their messages get a reply "
                        f"within 10 minutes"),
            _sg(2, P["speed"] >= 65 and F["rep_med"] is not None,
                f"Quick to answer when someone needs them: usually within "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["starter"] <= 60,
                f"Helps inside conversations rather than starting them: "
                f"started {round(F['starter_share'])}% of chats"),
        ]
    if title == "The Motivator":
        return [
            _sg(3, P["neg"] <= 15,
                f"Almost never brings the mood down: only "
                f"{round(F['neg_share'])}% of messages read as negative"),
            _sg(2, P["emo"] >= 60,
                f"Expressive tone: averages {F['emo_per_msg']:.2f} emojis "
                f"per message"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 55,
                lambda: f"People reply to their messages: "
                        f"{F['catalyst_pct']}% of their messages get a reply "
                        f"within 10 minutes"),
            _sg(1, P["consistency"] >= 50,
                f"Shows up regularly with good energy: consistency score "
                f"{F['consistency']} of 100"),
        ]
    if title == "The Planner":
        return [
            _sg(2, F["stability_score"] is not None
                and F["stability_score"] >= 60,
                lambda: f"Steady month to month: stability score "
                        f"{F['stability_score']} of 100"),
            _sg(2, 4 <= F["avg_words"] <= 10,
                f"Balanced messages: {F['avg_words']:.1f} words on average, "
                f"neither terse nor long"),
            _sg(1, 40 <= P["speed"] <= 80 and F["rep_med"] is not None,
                f"Replies in good time: usually within "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["short"] >= 45,
                f"Clear and to the point: {round(F['short_pct'])}% of "
                f"messages are short"),
        ]
    if title == "The Good Listener":
        return [
            _sg(3, F["questions"] < F["reps"] and F["reps"] >= 5
                and P["questions"] <= 50,
                f"Answers more than they ask: {fmt_num(F['reps'])} replies "
                f"vs {fmt_num(F['questions'])} questions"),
            _sg(2, P["active"] >= 40,
                f"Around regularly: active on {round(F['active_ratio'])}% "
                f"of chat days"),
            _sg(1, P["speed"] >= 35 and F["rep_med"] is not None,
                f"Replies thoughtfully but not slowly: usually within "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["emo"] <= 55,
                f"Calm presence: {F['emo_per_msg']:.2f} emojis per message"),
        ]
    if title == "The Early Riser":
        return [
            _sg(3, 5 <= F["peak_hour"] <= 8,
                f"Their busiest hour is {fmt_hour(F['peak_hour'])}, before "
                f"most people are up"),
            _sg(2, P["consistency"] >= 55,
                f"Has a regular morning routine: consistency score "
                f"{F['consistency']} of 100"),
            _sg(1, F["starters"] >= 2,
                f"Often the first voice of the day: "
                f"{fmt_num(F['starters'])} conversation starts"),
            _sg(1, P["active"] >= 45,
                f"Starts most days in the chat: active on "
                f"{round(F['active_ratio'])}% of days"),
        ]
    if title == "The Reliable Person":
        return [
            _sg(2, P["slow"] <= 30 and F["slow_pct"] is not None,
                lambda: f"Rarely leaves people waiting: only "
                        f"{round(F['slow_pct'])}% of replies take over an "
                        f"hour"),
            _sg(2, P["reps"] >= 60,
                f"Replies every time: {fmt_num(F['reps'])} replies, more "
                f"than {P['reps']}% of members"),
            _sg(2, F["stability_score"] is not None
                and F["stability_score"] >= 60,
                lambda: f"Steady mood, month to month: stability score "
                        f"{F['stability_score']} of 100"),
            _sg(1, F["starters"] >= 2,
                f"Can be counted on to restart the chat too: "
                f"{fmt_num(F['starters'])} starts"),
        ]
    if title == "The Entertainer":
        return [
            _sg(2, F["top_emojis"] and len(F["top_emojis"]) >= 2,
                lambda: f"Has most used emojis: the top two are used "
                        f"{fmt_num(F['top_emojis'][0][1])} and "
                        f"{fmt_num(F['top_emojis'][1][1])} times"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 55,
                lambda: f"People join in when they post: "
                        f"{F['catalyst_pct']}% of their messages get a reply "
                        f"within 10 minutes"),
            _sg(1, F["starters"] >= 2,
                f"Starts chats: {fmt_num(F['starters'])} conversation "
                f"starts"),
            _sg(1, P["share"] >= 50,
                f"A big presence in the chat: {F['share']:.1f}% of all "
                f"messages"),
        ]
    if title == "The Problem Solver":
        return [
            _sg(3, F["questions"] < F["reps"] and F["reps"] >= 8
                and P["reps"] >= 65,
                f"Answers far more than they ask: {fmt_num(F['reps'])} "
                f"replies vs {fmt_num(F['questions'])} questions"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 50,
                lambda: f"Their answers get responses: "
                        f"{F['catalyst_pct']}% replied to within 10 minutes"),
            _sg(2, P["active"] >= 50,
                f"Around when needed: active on "
                f"{round(F['active_ratio'])}% of chat days"),
            _sg(1, P["q"] <= 40,
                f"Does not ask much: questions in only {round(F['q_rate'])}% "
                f"of messages"),
        ]
    if title == "The Quiet Person":
        return [
            _sg(3, P["active"] <= 35,
                f"Not around often: active on only "
                f"{round(F['active_ratio'])}% of days"),
            _sg(2, P["emo"] <= 30,
                f"Very plain style: hardly any emojis "
                f"({F['emo_per_msg']:.2f} per message)"),
            _sg(1, F["links"] <= 2,
                f"Does not share links: {fmt_num(F['links'])} in total"),
            _sg(1, P["avg_words"] >= 30,
                f"But when they do talk, it is a proper message: "
                f"{F['avg_words']:.1f} words on average"),
        ]
    if title == "The Energetic Person":
        return [
            _sg(3, F["peak_win"]["share"] >= 35,
                f"Has a busiest time window: "
                f"{round(F['peak_win']['share'])}% of messages in their "
                f"busiest window ({F['peak_win']['range']})"),
            _sg(2, P["starter"] >= 60 and F["starters"] >= 3,
                f"Starts new chats: {fmt_num(F['starters'])} starts"),
            _sg(2, P["reps"] >= 60,
                f"Jumps into conversations: {fmt_num(F['reps'])} replies"),
            _sg(1, P["pos"] >= 45,
                f"Positive messages: {round(F['pos_share'])}% of messages "
                f"read as positive"),
        ]
    if title == "The Storyteller":
        return [
            _sg(3, P["media"] >= 65 and F["media"] >= 4,
                f"Shares media with messages: {fmt_num(F['media'])} photos, "
                f"videos or stickers shared"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 55,
                lambda: f"People reply to their long messages: "
                        f"{F['catalyst_pct']}% of their messages get a reply "
                        f"within 10 minutes"),
            _sg(2, P["starter"] >= 55 and F["starters"] >= 2,
                f"Starts new chats too: {fmt_num(F['starters'])} "
                f"conversation starts"),
            _sg(1, P["express"] >= 50,
                f"Writes with full detail: expressiveness {F['express']} of "
                f"100"),
        ]
    if title == "The Debater":
        return [
            _sg(2, F["questions"] >= 5 and F["reps"] >= 5,
                f"Asks and answers in equal measure: "
                f"{fmt_num(F['questions'])} questions and "
                f"{fmt_num(F['reps'])} replies"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 50,
                lambda: f"Their points get responses: "
                        f"{F['catalyst_pct']}% replied to within 10 minutes"),
            _sg(1, P["partners"] >= 55,
                f"Debates with many people: chats alongside "
                f"{fmt_num(F['partners'])} members"),
            _sg(1, P["speed"] >= 45 and F["rep_med"] is not None,
                f"Comes back quickly: usually replies within "
                f"{fmt_dur(F['rep_med'])}"),
        ]
    if title == "The Sharer":
        return [
            _sg(3, P["links"] >= 75 and F["links"] >= 4,
                f"Shares things with the group: {fmt_num(F['links'])} links "
                f"shared in total"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 50,
                lambda: f"People look at what they share: "
                        f"{F['catalyst_pct']}% of messages get a reply "
                        f"within 10 minutes"),
            _sg(2, P["starter"] >= 50 and F["starters"] >= 2,
                f"Often shares first: {fmt_num(F['starters'])} conversation "
                f"starts"),
            _sg(1, P["emo"] >= 45,
                f"Adds emojis to what they share: {F['emo_per_msg']:.2f} "
                f"per message"),
        ]
    if title == "The Emoji Person":
        return [
            _sg(2, F["top_emojis"] and len(F["top_emojis"]) >= 2,
                lambda: f"Has favourite emojis: the top two are used "
                        f"{fmt_num(F['top_emojis'][0][1])} and "
                        f"{fmt_num(F['top_emojis'][1][1])} times"),
            _sg(2, P["pos"] >= 55,
                f"Emojis keep it cheerful: {round(F['pos_share'])}% of "
                f"messages read as positive"),
            _sg(1, P["media"] >= 45,
                f"Mixes media in too: {round(F['media_share'])}% of "
                f"messages are media"),
            _sg(1, F["catalyst_pct"] is not None and P["catalyst"] >= 45,
                lambda: f"People react to them: {F['catalyst_pct']}% of "
                        f"messages get a reply within 10 minutes"),
        ]
    if title == "The Group's Main Person":
        return [
            _sg(2, P["share"] >= 85,
                f"Talks more than {P['share']}% of members"),
            _sg(2, P["partners"] >= 75 and F["partners"] >= 3,
                f"Talks with many people: chats alongside "
                f"{fmt_num(F['partners'])} different members"),
            _sg(1, P["speed"] >= 55 and F["rep_med"] is not None,
                f"Replies to others on a regular basis: usually within "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, P["emo"] >= 45,
                f"Friendly tone: {F['emo_per_msg']:.2f} emojis per message"),
        ]
    if title == "The Question Asker":
        return [
            _sg(3, P["questions"] >= 85,
                f"Has asked {fmt_num(F['questions'])} questions in total, "
                f"more than {P['questions']}% of members"),
            _sg(2, P["starter"] >= 55 and F["starters"] >= 2,
                f"Starts chats with a question: "
                f"{fmt_num(F['starters'])} conversation starts"),
            _sg(2, P["link_share"] >= 50,
                f"Shares finds to ask about: {fmt_num(F['links'])} links "
                f"shared"),
            _sg(1, P["active"] >= 40,
                f"Around asking most days: active on "
                f"{round(F['active_ratio'])}% of days"),
        ]
    if title == "The Long Writer":
        return [
            _sg(2, P["neu"] >= 50,
                f"Measured and detailed tone: {round(F['neu_share'])}% of "
                f"messages read as neutral"),
            _sg(2, P["speed"] <= 45 and F["rep_med"] is not None,
                f"Writes at their own pace: usually replies in "
                f"{fmt_dur(F['rep_med'])}"),
            _sg(1, F["links"] >= 3 or P["q"] >= 50,
                (f"Backs it up with links: {fmt_num(F['links'])} shared"
                 if F["links"] >= 3 else
                 f"Asks considered questions: a question in "
                 f"{round(F['q_rate'])}% of messages")),
            _sg(1, P["emo"] <= 45,
                f"Words over emojis: only {F['emo_per_msg']:.2f} emojis per "
                f"message"),
        ]
    if title == "The Short Texter":
        return [
            _sg(2, F["fast_pct"] is not None and P["fast"] >= 65,
                lambda: f"Most replies land within minutes: "
                        f"{round(F['fast_pct'])}% within 5 minutes"),
            _sg(2, P["long"] <= 25,
                f"Long messages are rare: only {round(F['long_pct'])}% are "
                f"16 or more words"),
            _sg(1, P["day"] >= 50,
                f"Mostly a daytime texter: {round(F['day_share'])}% of "
                f"messages between 9 AM and 5 PM"),
            _sg(1, P["active"] >= 45,
                f"Texts most days: active on {round(F['active_ratio'])}% of "
                f"chat days"),
        ]
    if title == "The Peacemaker":
        return [
            _sg(2, F["stability_score"] is not None
                and F["stability_score"] >= 55,
                lambda: f"Steady and calming presence: stability score "
                        f"{F['stability_score']} of 100"),
            _sg(2, F["catalyst_pct"] is not None and P["catalyst"] >= 50,
                lambda: f"People reply to their messages: "
                        f"{F['catalyst_pct']}% get a reply within 10 minutes"),
            _sg(1, 35 <= P["q"] <= 75,
                f"Asks and answers in balance: a question in "
                f"{round(F['q_rate'])}% of messages"),
            _sg(1, P["active"] >= 50,
                f"A regular calming presence: active on "
                f"{round(F['active_ratio'])}% of days"),
        ]
    if title == "The Observer":
        return [
            _sg(2, P["consistency"] >= 55,
                f"A quiet regular: consistency score {F['consistency']} of "
                f"100"),
            _sg(2, P["avg_words"] >= 40,
                f"When they speak it is a proper message: "
                f"{F['avg_words']:.1f} words on average"),
            _sg(1, P["emo"] <= 40,
                f"Plain style: {F['emo_per_msg']:.2f} emojis per message"),
            _sg(1, 25 <= P["reps"] <= 60,
                f"Joins in sometimes: {fmt_num(F['reps'])} measured replies"),
        ]
    return []
