"""Phase 3 EDA — WhatsApp Chat Analyzer (primary dataset: Tusharnankani export).

Reads data/raw/whatsapp-chat-data.txt, parses it with regex, anonymises
senders, computes descriptive statistics and saves charts + processed CSV.
No code is taken from any reference repo; this parser is written from
scratch for this project.
"""
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW_FILE = BASE / "data" / "raw" / "whatsapp-chat-data.txt"
OUT_DIR = BASE / "data" / "processed"
CHART_DIR = BASE / "reports" / "eda"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- parsing
DATE_RE = re.compile(r"^(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2} [ap]m) - (.*)$")
SENDER_RE = re.compile(r"^([^:\n]+?): (.*)$", re.DOTALL)
MEDIA_RE = re.compile(r"<[^>\n]{0,60}omitted[^>\n]*>", re.IGNORECASE)
URL_RE = re.compile(r"https?://\S+")
BARE_URL_RE = re.compile(
    r"(?:www\.)\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|in|org|net|io|co|me|ly|gg|gl|mp|be|ai|dev|app|xyz|info|edu|gov|uk|us)\b\S*",
    re.IGNORECASE)
PHONE_RE = re.compile(r"\+\d[\d\s\-()]{6,}\d")
BARE_PHONE_RE = re.compile(r"(?<!\d)[6-9]\d{4}[\s\-]?\d{5}(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LABEL_COLON_RE = re.compile(r"(?m)^([ \t]*)([A-Z][A-Za-z.'\-]{1,20}(?: [A-Z][A-Za-z.'\-]{1,20}){0,2})[:\uff1a](?=[ \t]*\[PHONE\])")
LABEL_DASH_RE = re.compile(r"([A-Z][A-Za-z]{1,20})-(?=[ \t]*\[PHONE\])")
NAME_FIELD_RE = re.compile(r"\[Name\][^\n;\]]{1,40}")
PLACEHOLDER_RE = re.compile(r"\[(?:PHONE|EMAIL|NAME|HANDLE)\]")
HANDLE_RE = re.compile(r"(?<![\w/:.@])@[A-Za-z0-9_]{3,}(?![.(])")  # not code decorators like @app.route
GREETING_NAME_RE = re.compile(
    r"\b(Thanks|Thank you|Hello|Hey|Hi|Welcome|Congrats|Congratulations|Happy Birthday|Sorry|Hope)"
    r" ([A-Z][a-z]{2,15})\b")
# Third-party private individuals observed in forwarded/event text (not senders).
# Public figures/authors/YouTubers mentioned in passing are left as-is (see summary).
THIRD_PARTY_NAMES = [
    "Pratik Kundnani", "Chirag Nayyar", "Gaurav Raj", "Archana Kale",
    "Aashna Shah", "Abdullah Aslam", "Abhishek Sharma", "Ajay Kumar",
    "Akhil Narang", "Ali Mustufa", "Aman Dhattarwal", "Amrit Kaul",
    "Aneri Shah", "Aniket Kadam", "Anirudh Kamath", "Ankit Choudhary",
    "Anukrit Jain", "Anurag Goel", "Ashish Gupta", "Bharti Khemani",
    "Bhavesh Makhija", "Chaitanya Sharma", "Dipak Shetty", "Eshanika Mehta",
    "Gaurav Mittal", "Harsh Mody", "Harsha Suryanarayana", "Jay Chaudhry",
    "Karan Chawla", "Karan Gujar", "Kartik Sonegi", "Kavish Shah",
    "Lalit Kumar", "Madhav Bahl", "Mohd Haris", "Nidhi Hemrajani",
    "Piyush Hingorani", "Poonam Soni", "Prachi Tejwani", "Prakash Pathak",
    "Pranav Chudgar", "Prasad Sawant", "Prashasti Agarwal", "Rachana Phadke",
    "Rahul Dugar", "Rakesh Wagh", "Riddhi Shah", "Rishika Lulla",
    "Sahil Sedana", "Saket Thota", "Satbir Singh", "Saurav Uppor",
    "Sayak Paul", "Sayan Sengupta", "Sonal Shroff", "Sumeet Verlekar",
    "Tathagat Thapliyal", "Uday Samant", "Varun Jhaveri", "Virendra Bhojwani",
    "Yukta Sethi",
]
# Emoji "cluster" regex: a base emoji + optional skin-tone modifier, joined by
# ZWJ into one visual emoji (e.g. man-technologist). Counting clusters avoids
# counting skin-tone modifiers (U+1F3FB..) or gender signs as standalone emojis.
_EMOJI_BASE = (
    "\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF\U00002700-\U000027BF\U0001F1E6-\U0001F1FF"
    "\u203C\u2049\u00A9\u00AE\u3030\u303D\u3297\u3299"
    "\u2640\u2642\u2695\u2696\u2708\u2764\u2B50\u2B55"
)
_EMOJI_MOD = "\U0001F3FB-\U0001F3FF"
EMOJI_RE = re.compile(
    f"(?:[{_EMOJI_BASE}][{_EMOJI_MOD}]?"
    f"(?:\u200d[{_EMOJI_BASE}][{_EMOJI_MOD}]?)*|[0-9#*]\u20e3)"
)
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

text = RAW_FILE.read_text(encoding="utf-8")
lines = text.splitlines()
total_lines = len(lines)

messages = []          # dicts: raw_dt_str, body
continuation_lines = 0
unparseable_lines = 0  # lines before the first dated line
cur = None
formats_seen = Counter()
for ln in lines:
    m = DATE_RE.match(ln)
    if m:
        if cur is not None:
            messages.append(cur)
        cur = {"dt_str": f"{m.group(1)}, {m.group(2)}", "body": m.group(3)}
        yr = m.group(1).split("/")[2]
        formats_seen[f"DD/MM/{'YYYY' if len(yr) == 4 else 'YY'}, H:MM {m.group(2)[-2:]}"] += 1
    else:
        if cur is None:
            unparseable_lines += 1
        else:
            cur["body"] += "\n" + ln
            continuation_lines += 1
if cur is not None:
    messages.append(cur)

parsed, parse_failures = [], 0
multiline_msgs = 0
for msg in messages:
    try:
        dt = datetime.strptime(msg["dt_str"], "%d/%m/%Y, %I:%M %p")
    except ValueError:
        try:
            dt = datetime.strptime(msg["dt_str"], "%d/%m/%y, %I:%M %p")
        except ValueError:
            parse_failures += 1
            continue
    body = msg["body"]
    if "\n" in body:
        multiline_msgs += 1
    sm = SENDER_RE.match(body)
    if sm:
        user, message = sm.group(1).strip(), sm.group(2)
        is_system = False
    else:
        user, message = "group_notification", body
        is_system = True
    parsed.append({
        "datetime": dt, "user_raw": user, "message_raw": message,
        "is_system": is_system,
    })

df = pd.DataFrame(parsed)
df["date"] = df["datetime"].dt.date
df["year"] = df["datetime"].dt.year
df["month"] = df["datetime"].dt.month
df["month_name"] = df["datetime"].dt.month_name()
df["day"] = df["datetime"].dt.day
df["weekday"] = df["datetime"].dt.day_name()
df["hour"] = df["datetime"].dt.hour
df["minute"] = df["datetime"].dt.minute
df["period"] = df["hour"].apply(lambda h: f"{h:02d}-{(h + 1) % 24:02d}")
df["is_media"] = df["message_raw"].str.contains(MEDIA_RE, regex=True)
df["is_deleted"] = df["message_raw"].str.strip().str.lower().eq("this message was deleted")
df["urls"] = df["message_raw"].apply(lambda s: URL_RE.findall(s))
df["url_count"] = df["urls"].apply(len)
df["has_url"] = df["url_count"] > 0
df["emoji_count"] = df["message_raw"].apply(
    lambda s: len(EMOJI_RE.findall(s.replace("\ufe0f", ""))))
df["has_emoji"] = df["emoji_count"] > 0
df["char_count"] = df["message_raw"].str.len()
df["word_count"] = df.apply(
    lambda r: 0 if (r["is_media"] or r["is_deleted"]) else len(r["message_raw"].split()), axis=1)

# ---------------------------------------------------------------- anonymise
senders = df.loc[~df["is_system"], "user_raw"].value_counts()
anon_map = {name: f"User_{i + 1:02d}" for i, name in enumerate(senders.index)}
df["user"] = df["user_raw"].map(lambda u: anon_map.get(u, "group_notification"))


def _base_name(display: str) -> str:
    """Display name minus a trailing '(...)' suffix, e.g. 'Alex Morgan (CS, SE)'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", display).strip()


def scrub(s: str) -> str:
    # sender display names AND their base names (suffix stripped) -> User_XX
    for name in sorted(anon_map, key=len, reverse=True):
        s = s.replace(name, anon_map[name])
        b = _base_name(name)
        if b and b != name:
            s = re.sub(rf"(?<!\w){re.escape(b)}(?!\w)", anon_map[name], s)
    # third-party private individuals named in forwarded/event text
    for name in sorted(THIRD_PARTY_NAMES, key=len, reverse=True):
        s = s.replace(name, "[NAME]")
    # emails (incl. UPI-style handles) and phone numbers -> placeholders
    s = EMAIL_RE.sub("[EMAIL]", s)
    s = PHONE_RE.sub("[PHONE]", s)
    s = BARE_PHONE_RE.sub("[PHONE]", s)
    # names printed next to a phone number in forwarded contact lists
    s = LABEL_COLON_RE.sub(r"\1[NAME]:", s)
    s = LABEL_DASH_RE.sub("[NAME]-", s)
    s = NAME_FIELD_RE.sub("[Name][NAME]", s)
    # first-name mentions after greetings, and @handles
    s = GREETING_NAME_RE.sub(r"\1 [NAME]", s)
    s = HANDLE_RE.sub("@[HANDLE]", s)
    return s


df["message"] = df["message_raw"].apply(scrub)

# residual check: no original sender name (full or base form) or phone may survive
leaks = []
for name in anon_map:
    if df["message"].str.contains(re.escape(name), regex=True).any():
        leaks.append(name)
    b = _base_name(name)
    if b and b != name and df["message"].str.contains(rf"(?<!\w){re.escape(b)}(?!\w)", regex=True).any():
        leaks.append(f"base:{b}")
for name in THIRD_PARTY_NAMES:
    if df["message"].str.contains(re.escape(name), regex=True).any():
        leaks.append(f"third-party:{name}")
phone_left = int(df["message"].str.contains(PHONE_RE, regex=True).sum())
bare_left = int(df["message"].str.contains(BARE_PHONE_RE, regex=True).sum())
email_left = int(df["message"].str.contains(EMAIL_RE, regex=True).sum())
assert not leaks, f"anonymisation leak: {leaks}"
assert phone_left == 0, f"phone numbers left: {phone_left}"
assert bare_left == 0, f"bare 10-digit numbers left: {bare_left}"
assert email_left == 0, f"emails left: {email_left}"

# ---------------------------------------------------------------- stats
stats = {}
stats["total_lines_in_file"] = total_lines
stats["parsed_messages"] = int(len(df))
stats["continuation_lines_multiline"] = int(continuation_lines)
stats["multiline_messages"] = int(multiline_msgs)
stats["unparseable_lines_before_first_message"] = int(unparseable_lines)
stats["datetime_parse_failures"] = int(parse_failures)
stats["date_formats_seen"] = dict(formats_seen)
stats["date_range"] = [str(df["datetime"].min()), str(df["datetime"].max())]
stats["span_days"] = int((df["datetime"].max() - df["datetime"].min()).days)
stats["shape_rows_cols"] = [int(df.shape[0]), int(df.shape[1])]
stats["missing_values"] = {c: int(df[c].isna().sum()) for c in df.columns if int(df[c].isna().sum()) > 0}
stats["exact_duplicate_rows"] = int(df.duplicated(subset=["datetime", "user", "message"]).sum())
stats["duplicate_message_texts"] = int(df.duplicated(subset=["message"]).sum())
stats["total_senders_excl_system"] = int(len(senders))
stats["system_notifications"] = int(df["is_system"].sum())
user_counts = df.loc[~df["is_system"], "user"].value_counts()
stats["top_users"] = [
    {"user": u, "messages": int(c), "pct": round(100 * c / len(df), 2)}
    for u, c in user_counts.head(10).items()
]
stats["users_with_1_message"] = int((user_counts == 1).sum())
stats["users_with_0_messages_note"] = "237 participants reported in source README; only senders appear in export"
stats["media_messages"] = int(df["is_media"].sum())
stats["deleted_messages"] = int(df["is_deleted"].sum())
stats["messages_with_url"] = int(df["has_url"].sum())
stats["total_urls"] = int(df["url_count"].sum())
domains = Counter()
for us in df["urls"]:
    for u in us:
        try:
            domains[urlparse(u).netloc.lower()] += 1
        except Exception:
            pass
stats["top_domains"] = domains.most_common(10)
stats["messages_with_emoji"] = int(df["has_emoji"].sum())
stats["total_emojis"] = int(df["emoji_count"].sum())

text_df = df[~df["is_system"] & ~df["is_media"] & ~df["is_deleted"]].copy()
stats["word_stats_text_messages"] = {
    "n_text_messages": int(len(text_df)),
    "total_words": int(text_df["word_count"].sum()),
    "mean_words_per_message": round(float(text_df["word_count"].mean()), 2),
    "median_words_per_message": float(text_df["word_count"].median()),
    "max_words_in_message": int(text_df["word_count"].max()),
    "mean_chars_per_message": round(float(text_df["char_count"].mean()), 2),
    "median_chars_per_message": float(text_df["char_count"].median()),
    "max_chars_in_message": int(text_df["char_count"].max()),
}
longest = text_df.sort_values("char_count", ascending=False).head(5)
stats["longest_messages_no_text"] = [
    {"user": r["user"], "datetime": str(r["datetime"]), "chars": int(r["char_count"]),
     "words": int(r["word_count"])} for _, r in longest.iterrows()
]

daily = df.groupby("date").size()
stats["daily"] = {
    "mean_per_day": round(float(daily.mean()), 2),
    "median_per_day": float(daily.median()),
    "max_per_day": int(daily.max()),
    "max_day": str(daily.idxmax()),
    "days_with_messages": int(len(daily)),
    "top_5_days": [(str(d), int(c)) for d, c in daily.sort_values(ascending=False).head(5).items()],
}
monthly = df.groupby(df["datetime"].dt.to_period("M")).size()
stats["monthly"] = {str(k): int(v) for k, v in monthly.items()}
hourly = df.groupby("hour").size()
stats["hourly"] = {int(k): int(v) for k, v in hourly.items()}
stats["peak_hour"] = int(hourly.idxmax())
wd_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
wd = df.groupby("weekday").size().reindex(wd_order, fill_value=0)
stats["weekday"] = {d: int(wd[d]) for d in wd_order}
stats["peak_weekday"] = str(wd.idxmax())

# word frequency ------------------------------------------------------------
EN_STOP = set("""a about above after again against all am an and any are as at be because been
before being below between both but by could did do does doing down during each few for from
further had has have having he her here hers herself him himself his how i if in into is it its
itself let's me more most my myself nor of on once only or other ought our ours ourselves out
over own same shan't she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were what when where
which while who whom why will with you your yours yourself yourselves i'm you're he's she's
it's we're they're i've we've they've i'd you'd he'd she'd we'll you'll isn't aren't wasn't
weren't hasn't haven't hadn't doesn't don't didn't won't wouldn't can't cannot couldn't
shouldn't i'm ok okay yes no yeah yup lol omg btw im dont cant wont isnt arent wasnt werent
weren't havent hasnt hadnt doesnt didnt couldnt shouldnt wouldnt ive ill id youre hes shes
its weve theyre thats theres heres lets whats pm am th st nd rd""".split())
HINGLISH_STOP = set("""hai hain ho hoga hogi honge tha thi the theen hua hui hue raha rahe rahi
kar karta karti karte karo karna kiya kiye ki ka ke ko se mein me ne pe par tak bhi hi to
aur ya ye yeh wo woh jo so jab tab kya kyu kyun kaisa kaisi kaise kahan kab kaun kis
mera meri mere tera teri tere apna apni apne hamara hamari tumhara tumhari aapka aapki
nahi nhi na mat nahi chahiye theek acha accha achha bahut bohot boht bura bhai yaar arre
abhi aaj kal phir bhi lekin magar agar mujhe tujhe use usse isse inhe unhe sab kuch
kuch bhi wala wali wale de di do jaa jao gaya gayi gaye aaya aayi aaye batao dekho suno
chal chalo arey haan han theek hai kya baat bhaiya didi sir mam ji please thanks shukriya
ek do teen char paanch bahut saara zara thoda bahot bilkul bilkul sahi galat""".split())
STOP = EN_STOP | HINGLISH_STOP
WORD_RE = re.compile(r"[A-Za-z\u0900-\u097F]+")
words = Counter()
for s in text_df["message"]:
    s = URL_RE.sub(" ", s)
    s = BARE_URL_RE.sub(" ", s)
    s = MEDIA_RE.sub(" ", s)
    s = PLACEHOLDER_RE.sub(" ", s)
    s = s.replace("'", "").replace("\u2019", "")
    for w in WORD_RE.findall(s.lower()):
        if w not in STOP and len(w) > 1:
            words[w] += 1
stats["top_20_words"] = words.most_common(20)
stats["unique_words_after_stopword_removal"] = len(words)

emoji_counter = Counter()
for s in df["message"]:
    emoji_counter.update(EMOJI_RE.findall(s.replace("\ufe0f", "")))
stats["top_10_emojis"] = emoji_counter.most_common(10)

HINGLISH_MARKERS = set("""hai hain kya nahi nhi acha accha bhai yaar karo raha rahe rahi mera
meri mere tera teri mein bhi tha thi hoga chahiye matlab kyunki kyun kaisa kahan kaun batao
dekho theek bohot bahut bilkul abhi aaj arre chal chalo ka ki ke ko se ne""".split())
lang = {"devanagari_script": 0, "roman_hinglish_marker": 0, "english_ascii_no_marker": 0, "other_mixed": 0}
for s in text_df["message"]:
    toks = set(WORD_RE.findall(s.lower()))
    if DEVANAGARI_RE.search(s):
        lang["devanagari_script"] += 1
    elif toks & HINGLISH_MARKERS:
        lang["roman_hinglish_marker"] += 1
    elif all(ord(c) < 128 for c in s):
        lang["english_ascii_no_marker"] += 1
    else:
        lang["other_mixed"] += 1
stats["language_mix_heuristic_text_messages"] = {
    k: {"count": v, "pct": round(100 * v / max(len(text_df), 1), 2)} for k, v in lang.items()
}

# ---------------------------------------------------------------- save CSV
keep = ["datetime", "date", "year", "month", "month_name", "day", "weekday", "hour",
        "minute", "period", "user", "is_system", "is_media", "is_deleted", "has_url",
        "url_count", "emoji_count", "word_count", "char_count", "message"]
out_df = df[keep].copy()
out_df["datetime"] = out_df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
out_df.to_csv(OUT_DIR / "chat_parsed_anonymised.csv", index=False)

with open(CHART_DIR / "eda_stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

# ---------------------------------------------------------------- charts
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 12, "axes.labelsize": 10})

monthly_s = pd.Series(stats["monthly"])
fig, ax = plt.subplots(figsize=(10, 4))
monthly_s.index = pd.PeriodIndex(monthly_s.index, freq="M").strftime("%Y-%m")
monthly_s.plot(kind="bar", ax=ax, color="#2E86AB")
ax.set_title("Messages per month"); ax.set_xlabel("Month"); ax.set_ylabel("Messages")
plt.xticks(rotation=45, ha="right"); plt.tight_layout()
plt.savefig(CHART_DIR / "monthly_timeline.png"); plt.close()

daily_s = daily.copy()
daily_s.index = pd.to_datetime(daily_s.index)
fig, ax = plt.subplots(figsize=(10, 4))
daily_s.plot(ax=ax, color="#2E86AB", linewidth=0.8)
ax.set_title("Messages per day"); ax.set_xlabel("Date"); ax.set_ylabel("Messages")
plt.tight_layout(); plt.savefig(CHART_DIR / "daily_timeline.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
user_counts.head(10).sort_values().plot(kind="barh", ax=ax, color="#2E86AB")
ax.set_title("Top 10 most active users (anonymised)"); ax.set_xlabel("Messages")
plt.tight_layout(); plt.savefig(CHART_DIR / "top_users.png"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
pd.Series(stats["hourly"]).sort_index().plot(kind="bar", ax=ax, color="#F18F01")
ax.set_title("Messages by hour of day"); ax.set_xlabel("Hour (24h)"); ax.set_ylabel("Messages")
plt.tight_layout(); plt.savefig(CHART_DIR / "hourly_activity.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
pd.Series(stats["weekday"]).plot(kind="bar", ax=ax, color="#6A994E")
ax.set_title("Messages by weekday"); ax.set_xlabel("Weekday"); ax.set_ylabel("Messages")
plt.xticks(rotation=30, ha="right"); plt.tight_layout()
plt.savefig(CHART_DIR / "weekday_activity.png"); plt.close()

heat = df.pivot_table(index="weekday", columns="hour", values="message",
                      aggfunc="count").reindex(wd_order).fillna(0)
fig, ax = plt.subplots(figsize=(10, 4.5))
im = ax.imshow(heat.values, aspect="auto", cmap="Blues")
ax.set_xticks(range(24)); ax.set_xticklabels(range(24))
ax.set_yticks(range(7)); ax.set_yticklabels(wd_order)
ax.set_title("Activity heatmap: weekday x hour"); ax.set_xlabel("Hour")
plt.colorbar(im, ax=ax, label="Messages"); plt.tight_layout()
plt.savefig(CHART_DIR / "activity_heatmap.png"); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
text_df["word_count"].clip(upper=100).plot(kind="hist", bins=30, ax=ax, color="#6A994E")
ax.set_title("Distribution of message length (words, clipped at 100)")
ax.set_xlabel("Words per message"); ax.set_ylabel("Messages")
plt.tight_layout(); plt.savefig(CHART_DIR / "message_length_hist.png"); plt.close()

w20 = pd.Series(dict(words.most_common(20))).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
w20.plot(kind="barh", ax=ax, color="#2E86AB")
ax.set_title("Top 20 words (stopwords removed)"); ax.set_xlabel("Count")
plt.tight_layout(); plt.savefig(CHART_DIR / "top_words.png"); plt.close()

e10 = pd.Series(dict(emoji_counter.most_common(10))).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
e10.plot(kind="barh", ax=ax, color="#F18F01")
ax.set_title("Top 10 emojis"); ax.set_xlabel("Count")
plt.tight_layout(); plt.savefig(CHART_DIR / "top_emojis.png"); plt.close()

cats = pd.Series({
    "Text messages": int(((~df["is_system"]) & (~df["is_media"]) & (~df["is_deleted"])).sum()),
    "Media omitted": int(df["is_media"].sum()),
    "Deleted": int(df["is_deleted"].sum()),
    "System notifications": int(df["is_system"].sum()),
})
fig, ax = plt.subplots(figsize=(8, 4))
cats.plot(kind="bar", ax=ax, color=["#2E86AB", "#F18F01", "#BC4B51", "#6A994E"])
ax.set_title("Message types"); ax.set_ylabel("Messages")
plt.xticks(rotation=15, ha="right"); plt.tight_layout()
plt.savefig(CHART_DIR / "message_types.png"); plt.close()

print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))
print("\nANONYMISATION CHECK PASSED: no sender name / phone number in processed text.")
print(f"Saved CSV: {OUT_DIR / 'chat_parsed_anonymised.csv'}")
