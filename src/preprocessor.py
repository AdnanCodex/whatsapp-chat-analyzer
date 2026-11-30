"""Phase 4 preprocessing pipeline — WhatsApp Chat Analyzer.

Parses raw WhatsApp chat exports (Android 12h / Android 24h / iOS bracket)
into a clean, anonymised pandas DataFrame with the same 20 columns as the
Phase 3 EDA output (``data/processed/chat_parsed_anonymised.csv``).

Public interface (used by downstream FastAPI / Streamlit / tests)::

    parse_file(path, anonymise=True) -> tuple[pd.DataFrame, dict]
    parse_text(text, anonymise=True) -> tuple[pd.DataFrame, dict]
    parse_bytes(data: bytes, filename: str, anonymise=True)
        -> tuple[pd.DataFrame, dict]

CLI::

    python -m src.preprocessor <file> [--no-anonymise] [--out-dir DIR]

Design notes (see ``reports/eda/EDA_SUMMARY.md`` sections 7-9):

* Date formats: Android ``DD/MM/YYYY, H:MM am/pm`` (12h, optional seconds,
  case-insensitive am/pm), Android 24h (no am/pm), iOS bracket
  ``[DD/MM/YY, H:MM:SS AM/PM]``. 2-digit years map to 2000-2099.
* DD/MM vs MM/DD is DETECTED from unambiguous dates in the file (a date
  part > 12 can only be the day). It is never silently guessed: the report
  states the detected order, and when the file is fully ambiguous the
  day-first fallback is used and flagged in ``warnings`` with low
  confidence.
* Invisible Unicode (U+200E LRM, U+202F narrow nbsp, U+00A0 nbsp, other
  directional marks) is normalised before parsing. This matters: 357 lines
  of the Kamya iOS export start with U+200E and were missed by the Phase 3
  summary count for exactly that reason. Normalisation is for parsing
  only — the stored message keeps the original characters (mapped back
  by character index), so a U+00A0 inside a phone number cannot make a
  sender-name replacement match it.
* Multiline messages: continuation lines are appended to the previous
  message. Out-of-order timestamps are kept in file order (counted and
  warned about, never silently sorted).
* System messages: lines with no ``Sender:`` prefix are system messages
  (Android style). Lines WITH a sender are system messages only when the
  body matches a full WhatsApp template AND the sender is the affected
  participant (the subject for "created/changed/left/joined" lines, the
  object for "added/removed" lines) or the group name (iOS style, where
  WhatsApp puts the group name / affected person in the sender field).
  Ordinary messages such as "I added sugar" or "I left early today" never
  match: they are not full-template matches and their sender is neither
  the subject nor the object.
* Media / deleted markers in all observed variants (see ``MEDIA_*`` and
  ``DELETED_RE`` below). "You deleted this message" is a self-deletion
  marker, not the same as "This message was deleted": it is counted
  separately (``self_deleted_messages``) because the Phase 3 EDA ground
  truth counts only "This message was deleted" (311 on Android).
* Dedupe policy: exact-duplicate rows and duplicate message texts are
  REPORTED (``exact_duplicate_rows``, ``duplicate_message_texts``) and
  never silently dropped.
* Anonymisation follows EDA section 7 exactly (same regexes, same
  third-party list, same scrub order): senders ranked by message count
  become ``User_01``..., phone numbers -> ``[PHONE]``, emails -> ``[EMAIL]``,
  @handles -> ``[HANDLE]``, third-party names -> ``[NAME]``. A residual
  scan then asserts that no sender display name, phone number or email
  survives in the anonymised text.
* Emoji are counted as visual clusters (base + skin tone + ZWJ joins),
  the same approach as ``eda.py``. Word counts strip http(s) URLs and
  bare domains first and normalise curly apostrophes; media and deleted
  messages have a word count of 0 (as in the EDA).

Only pandas + the standard library are used. No message content is ever
printed or logged — reports contain counts and statistics only.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

__all__ = ["parse_file", "parse_text", "parse_bytes", "COLUMNS"]

# --------------------------------------------------------------------------
# Output schema: identical to data/processed/chat_parsed_anonymised.csv
# --------------------------------------------------------------------------
COLUMNS = [
    "datetime", "date", "year", "month", "month_name", "day", "weekday",
    "hour", "minute", "period", "user", "is_system", "is_media",
    "is_deleted", "has_url", "url_count", "emoji_count", "word_count",
    "char_count", "message",
]

SYSTEM_USER = "group_notification"

# --------------------------------------------------------------------------
# Parsing regexes
# --------------------------------------------------------------------------
# iOS: [DD/MM/YY, H:MM:SS AM/PM] Sender: message  (seconds + AM/PM optional,
# so 24h iOS exports also match; the brackets are what make it iOS).
IOS_RE = re.compile(
    r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}), "
    r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s+([AP]M))?\] (.*)$",
    re.IGNORECASE,
)
# Android: DD/MM/YYYY, H:MM am/pm - Sender: message  (12h, 24h, seconds
# and am/pm all optional; the " - " separator is what makes it Android).
ANDROID_RE = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{2,4}), "
    r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s+([AP]M))? - (.*)$",
    re.IGNORECASE,
)
# Sender split: first ": " after the date (eda.py behaviour). A name may
# itself contain ":" — splitting on the FIRST ": " is the documented rule.
SENDER_RE = re.compile(r"^([^:\n]+?): (.*)$", re.DOTALL)

# Invisible / directional Unicode, normalised before parsing.
_INVISIBLE_REMOVE = (
    "\u200e"  # LEFT-TO-RIGHT MARK — prefixes 357 Kamya lines
    "\u200f"  # RIGHT-TO-LEFT MARK
    "\u202a"  # LTR EMBEDDING (wraps phone-number senders in iOS exports)
    "\u202b"  # RTL EMBEDDING
    "\u202c"  # POP DIRECTIONAL FORMATTING
    "\u202d"  # LTR OVERRIDE
    "\u202e"  # RTL OVERRIDE
    "\ufeff"  # ZERO WIDTH NO-BREAK SPACE / BOM
)
_INVISIBLE_SPACE = (
    "\u202f"  # NARROW NO-BREAK SPACE (before AM/PM in iOS exports)
    "\u00a0"  # NO-BREAK SPACE
)

# --------------------------------------------------------------------------
# Content regexes — copied from eda.py (proven on the Android export)
# --------------------------------------------------------------------------
MEDIA_RE = re.compile(r"<[^>\n]{0,60}omitted[^>\n]*>", re.IGNORECASE)
# Bare media markers used by iOS exports (no angle brackets there).
BARE_MEDIA = {
    "image omitted", "video omitted", "gif omitted",
    "sticker omitted", "audio omitted", "media omitted",
}
DOCUMENT_OMITTED_RE = re.compile(r"\bdocument omitted\s*$", re.IGNORECASE)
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
HANDLE_RE = re.compile(r"(?<![\w/:.@])@[A-Za-z0-9_]{3,}(?![.(])")
GREETING_NAME_RE = re.compile(
    r"\b(Thanks|Thank you|Hello|Hey|Hi|Welcome|Congrats|Congratulations|Happy Birthday|Sorry|Hope)"
    r" ([A-Z][a-z]{2,15})\b")
# Third-party private individuals observed in forwarded/event text (not
# senders). Copied verbatim from eda.py.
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
# Emoji "cluster" regex (eda.py): a base emoji + optional skin-tone
# modifier, joined by ZWJ into one visual emoji. Counting clusters avoids
# counting skin-tone modifiers or gender signs as standalone emojis.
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

# Deleted-message markers. "This message was deleted" covers the Android
# exact form, the iOS trailing-period form and the "by admin <name>" form.
# "You deleted this message" is a *self*-deletion marker: it is counted
# separately (see DELETED_SELF_RE) so the EDA ground truth (311, Android)
# is reproduced exactly.
DELETED_RE = re.compile(
    r"^this message was deleted(\.| by admin .+?\.?)?$", re.IGNORECASE)
DELETED_SELF_RE = re.compile(
    r"^you deleted this message\.?$", re.IGNORECASE)

# Polls and calls: counted, not treated as media/system.
POLL_PREFIX = "poll:"
CALL_RE = re.compile(
    r"^(missed (voice|video) call|voice call|video call|missed call)\b",
    re.IGNORECASE)

# --------------------------------------------------------------------------
# System-message templates (full-body, anchored)
# --------------------------------------------------------------------------
# Lines with no "Sender:" prefix are system messages outright (Android).
# For lines WITH a sender (iOS style), a body is a system message only
# when it matches one of these templates AND the sender is the affected
# participant or the group name — see _is_system_message().
ENCRYPTED_PREFIX = "messages and calls are end-to-end encrypted"
ENCRYPTED_PREFIX_ALT = "messages to this group are now secured with end-to-end encryption"
SECURITY_CODE_RE = re.compile(
    r"^your security code with .+ changed\.?$", re.IGNORECASE)
# Subject-verb templates: the body must start with the sender's own name
# followed by one of these verb phrases (the actor is the sender).
# "left"/"joined"/"was added" are NOT in this prefix list on purpose:
# "Tanay left early today" is a plausible user message, while the real
# WhatsApp notices are exactly "X left" / "X joined ..." — those are
# checked exactly below.
_SUBJECT_VERBS = (
    "created this group",
    "created group ",
    "changed the group ",
    "changed this group's ",
    "changed the settings ",
    "changed the subject ",
    "changed their phone number to ",
    "changed to ",
    "is now an admin",
    "is no longer an admin",
)
_ADDED_RE = re.compile(r"^(.+) added (.+)$", re.IGNORECASE)
_REMOVED_RE = re.compile(r"^(.+) removed (.+)$", re.IGNORECASE)
_CHANGED_TO_RE = re.compile(r"^(.+) changed to (.+)$", re.IGNORECASE)
_LEFT_RE = re.compile(r"^(.+) left$", re.IGNORECASE)
_JOINED_RE = re.compile(r"^(.+) joined( using this group's invite link)?$", re.IGNORECASE)
_WAS_ADDED_RE = re.compile(r"^(.+) was added$", re.IGNORECASE)

ENCODING_CHAIN = ("utf-8-sig", "utf-8", "latin-1")


# --------------------------------------------------------------------------
# Line normalisation
# --------------------------------------------------------------------------
def _normalise_with_map(line: str):
    """Normalise invisible Unicode, returning (normalised, index_map).

    U+200E/U+202A-U+202E/U+FEFF are removed (a leading U+200E is what hid
    357 Kamya lines from the Phase 3 count); U+202F/U+00A0 become plain
    spaces so the time separator before AM/PM parses. ``index_map[i]``
    is the index in the original line of normalised character ``i``, so
    a span found in the normalised line can be mapped back to the
    original text. This matters because normalisation is for *parsing*
    only: the stored message text keeps the original characters (a
    U+00A0 inside a phone number, for example, must stay a U+00A0, or a
    sender-name replacement would wrongly match it).
    """
    norm_chars = []
    index_map = []
    for i, ch in enumerate(line):
        if ch in _INVISIBLE_REMOVE:
            continue
        if ch in _INVISIBLE_SPACE:
            norm_chars.append(" ")
        else:
            norm_chars.append(ch)
        index_map.append(i)
    return "".join(norm_chars), index_map


def _strip_leading_invisible(s: str) -> str:
    """Drop leading directional marks (e.g. the U+200E iOS puts before a
    message body) from stored text. Interior invisible characters are
    kept as they appear in the file."""
    i = 0
    while i < len(s) and s[i] in _INVISIBLE_REMOVE:
        i += 1
    return s[i:]


def _match_dated_line(line: str):
    """Match a (normalised) dated line. Returns
    ((format, first, second, year, hour, minute, second, ampm, body),
    body_start, body_end) where the span locates the body inside
    ``line``, or None. ``first``/``second`` are the raw date parts,
    still in file order — DD/MM vs MM/DD is decided later, from all
    dated lines together, never per line."""
    for rx in (IOS_RE, ANDROID_RE):
        m = rx.match(line)
        if m:
            g = m.groups()
            fmt = "ios" if rx is IOS_RE else (
                "android-12h" if g[6] else "android-24h")
            info = (fmt, int(g[0]), int(g[1]), int(g[2]), int(g[3]),
                    int(g[4]), int(g[5]) if g[5] else 0,
                    (g[6] or "").lower(), g[7])
            return info, m.start(8), m.end(8)
    return None


def _build_datetime(first: int, second: int, year: int, hour: int,
                    minute: int, second_: int, ampm: str,
                    date_order: str):
    """Build a naive datetime from parsed parts.

    ``date_order`` is "DD/MM" or "MM/DD". Two-digit years map to
    2000-2099 (WhatsApp exports are post-2009; this avoids strptime's
    1969/2069 pivot). Returns None for impossible values (e.g. 31 Feb,
    hour 25, or 13 pm), which the caller counts as a parse failure.
    """
    if date_order == "DD/MM":
        day, month = first, second
    else:
        day, month = second, first
    if year < 100:
        year += 2000
    if ampm in ("am", "pm"):
        if hour < 1 or hour > 12:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    try:
        return datetime(year, month, day, hour, minute, second_)
    except ValueError:
        return None


def _detect_date_order(samples):
    """Detect DD/MM vs MM/DD from (first, second) date-part pairs.

    A part > 12 can only be the day. Returns (order, confidence, evidence)
    where confidence is "high" when unambiguous evidence exists and "low"
    when the file is fully ambiguous and the day-first fallback is used.
    """
    day_first = sum(1 for a, _ in samples if a > 12)
    month_first = sum(1 for _, b in samples if b > 12)
    evidence = {"day_first_evidence": day_first,
                "month_first_evidence": month_first}
    if day_first and not month_first:
        return "DD/MM", "high", evidence
    if month_first and not day_first:
        return "MM/DD", "high", evidence
    if day_first and month_first:
        # Contradictory evidence (mixed-format file): majority wins, and
        # the caller records a warning. Never silently pick one.
        order = "DD/MM" if day_first >= month_first else "MM/DD"
        return order, "low", evidence
    return "DD/MM", "low", evidence  # fully ambiguous: day-first fallback


# --------------------------------------------------------------------------
# System-message classification
# --------------------------------------------------------------------------
def _strip_tilde(name: str) -> str:
    """iOS marks not-in-contacts senders with a leading '~' — ignore it
    when comparing a sender with a name mentioned in a system body."""
    return name.strip().lstrip("~").strip()


def _person_like(text: str, known_senders) -> bool:
    """Is ``text`` plausibly a person (the object of an added/removed
    notice)? Used only when the sender is the *actor*, to keep ordinary
    sentences such as "I added sugar" from ever matching: "sugar" is not
    a person, not "you", has no '~' and is not a known sender."""
    t = text.strip()
    if not t:
        return False
    low = t.lower()
    if low == "you" or low.startswith("you "):
        return True
    if t.startswith("~"):
        return True
    if PHONE_RE.search(t) or BARE_PHONE_RE.search(t):
        return True
    if t in known_senders or _strip_tilde(t) in {
            _strip_tilde(s) for s in known_senders}:
        return True
    # Multi-person objects ("~ A and ~ B") or a capitalised full name.
    if " and " in t and any(_person_like(p, known_senders)
                            for p in t.split(" and ")):
        return True
    return bool(re.match(r"^[A-Z][\w.'\-]+(?: [A-Z][\w.'\-]+)+$", t))


def _is_system_message(sender, first_line: str, group_names,
                       known_senders) -> bool:
    """Full-template system check for a message WITH a sender.

    ``sender`` is the raw sender string, ``first_line`` the first line of
    the (stripped) body. Returns True only for genuine WhatsApp system
    notices; ordinary messages — including ones that merely contain a
    system verb ("I added sugar", "I left early today") — return False.
    """
    body = first_line.strip()
    low = body.lower()
    if low.startswith(ENCRYPTED_PREFIX) or low.startswith(ENCRYPTED_PREFIX_ALT):
        return True
    if SECURITY_CODE_RE.match(body):
        return True
    if sender is None:
        return False  # no-sender lines are handled by the caller
    s = _strip_tilde(sender)
    is_group_sender = sender.strip() in group_names

    # Actor templates: body starts with the sender's own name + verb.
    if body.startswith(sender.strip() + " "):
        rest = body[len(sender.strip()) + 1:]
        rest_low = rest.lower()
        if rest_low.startswith(_SUBJECT_VERBS):
            return True
        # Exact-only notices (a user message starting with their own
        # name + "left early ..." must NOT match).
        if rest_low == "left" or rest_low == "was added" \
                or rest_low == "joined" \
                or rest_low.startswith("joined using this group's invite link"):
            return True
        m = _ADDED_RE.match(body)
        if m and _person_like(m.group(2), known_senders):
            return True
        m = _REMOVED_RE.match(body)
        if m and _person_like(m.group(2), known_senders):
            return True

    # Affected-person templates: the sender IS the person added/removed,
    # or the sender is the group name (iOS puts the group name / affected
    # person in the sender field of system lines).
    m = _ADDED_RE.match(body)
    if m and (_strip_tilde(m.group(2)) == s or is_group_sender):
        return True
    m = _REMOVED_RE.match(body)
    if m and (_strip_tilde(m.group(2)) == s or is_group_sender):
        return True
    m = _WAS_ADDED_RE.match(body)
    if m and (_strip_tilde(m.group(1)) == s or is_group_sender):
        return True
    m = _LEFT_RE.match(body)
    if m and (_strip_tilde(m.group(1)) == s or is_group_sender):
        return True
    m = _JOINED_RE.match(body)
    if m and (_strip_tilde(m.group(1)) == s or is_group_sender):
        return True
    m = _CHANGED_TO_RE.match(body)
    if m and (_strip_tilde(m.group(1)) == s
              or _strip_tilde(m.group(2)) == s or is_group_sender):
        return True
    return False


# --------------------------------------------------------------------------
# Anonymisation (EDA section 7, verbatim logic)
# --------------------------------------------------------------------------
def _base_name(display: str) -> str:
    """Display name minus a trailing '(...)' suffix, e.g. 'Alex (CS, SE)'."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", display).strip()


def _make_scrub(anon_map):
    def scrub(s: str) -> str:
        # sender display names AND their base names (suffix stripped)
        for name in sorted(anon_map, key=len, reverse=True):
            s = s.replace(name, anon_map[name])
            b = _base_name(name)
            if b and b != name:
                s = re.sub(rf"(?<!\w){re.escape(b)}(?!\w)", anon_map[name], s)
        # third-party private individuals named in forwarded/event text
        for name in sorted(THIRD_PARTY_NAMES, key=len, reverse=True):
            s = s.replace(name, "[NAME]")
        # emails (incl. UPI-style handles) and phone numbers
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
    return scrub


def _residual_leaks(df_messages, anon_map):
    """Pipeline check: no sender display/base name, third-party name,
    phone number or email may survive in the anonymised text. Returns a
    list of leak *kinds* (counts only — no content is ever reported)."""
    leaks = []
    msgs = df_messages
    for name in anon_map:
        if msgs.str.contains(re.escape(name), regex=True).any():
            leaks.append("sender display name")
        b = _base_name(name)
        if b and b != name and msgs.str.contains(
                rf"(?<!\w){re.escape(b)}(?!\w)", regex=True).any():
            leaks.append("sender base name")
    for name in THIRD_PARTY_NAMES:
        if msgs.str.contains(re.escape(name), regex=True).any():
            leaks.append("third-party name")
    if msgs.str.contains(PHONE_RE, regex=True).any():
        leaks.append("phone number")
    if msgs.str.contains(BARE_PHONE_RE, regex=True).any():
        leaks.append("bare phone number")
    if msgs.str.contains(EMAIL_RE, regex=True).any():
        leaks.append("email")
    return leaks


# --------------------------------------------------------------------------
# Core parsing (works on any iterable of lines — streaming friendly)
# --------------------------------------------------------------------------
def _parse_lines(lines, *, anonymise=True, source_name=""):
    """Parse an iterable of text lines. Returns (DataFrame, report dict).

    The file is consumed line by line; only the parsed messages are held
    in memory (needed to build the DataFrame). No message content is
    included in the report.
    """
    warnings = []
    total_lines = 0
    unparseable_lines = 0
    continuation_lines = 0
    formats_seen = Counter()
    date_samples = []

    raw_messages = []  # dicts: fmt, first, second, year, hour, minute,
    #   sec, ampm, body (normalised, for parsing) and body_orig (original
    #   characters, for storage/scrubbing). Continuation lines extend both.
    cur = None
    for raw_line in lines:
        total_lines += 1
        stripped = raw_line.rstrip("\r\n")
        norm_line, idx_map = _normalise_with_map(stripped)
        m = _match_dated_line(norm_line)
        if m is not None:
            if cur is not None:
                raw_messages.append(cur)
            info, bstart, bend = m
            fmt, first, second, year, hour, minute, sec, ampm, body = info
            if bend > bstart:
                body_orig = _strip_leading_invisible(
                    stripped[idx_map[bstart]:idx_map[bend - 1] + 1])
            else:
                body_orig = ""
            formats_seen[fmt] += 1
            date_samples.append((first, second))
            cur = {"fmt": fmt, "first": first, "second": second,
                   "year": year, "hour": hour, "minute": minute,
                   "sec": sec, "ampm": ampm, "body": body,
                   "body_orig": body_orig}
        else:
            if cur is None:
                unparseable_lines += 1
            else:
                cur["body"] += "\n" + norm_line
                cur["body_orig"] += "\n" + _strip_leading_invisible(stripped)
                continuation_lines += 1
    if cur is not None:
        raw_messages.append(cur)

    if not raw_messages:
        report = _empty_report(
            warnings=["no dated lines found in input"]
            + (["input is empty"] if total_lines == 0 else []),
            total_lines=total_lines,
            unparseable_lines=unparseable_lines,
            source_name=source_name, anonymise=anonymise)
        return _empty_df(), report

    # Date order: detected once, from all dated lines, never guessed
    # silently (see _detect_date_order).
    date_order, confidence, evidence = _detect_date_order(date_samples)
    if confidence == "low" and not (evidence["day_first_evidence"]
                                    or evidence["month_first_evidence"]):
        warnings.append(
            "date order is fully ambiguous (no date part > 12 in the "
            "file); day-first (DD/MM) fallback used")
    elif confidence == "low":
        warnings.append(
            "conflicting date-order evidence "
            f"(day-first={evidence['day_first_evidence']}, "
            f"month-first={evidence['month_first_evidence']}); "
            f"majority order {date_order} used")

    if len(formats_seen) == 1:
        format_detected = next(iter(formats_seen))
    elif formats_seen:
        format_detected = "mixed"
        warnings.append(
            "mixed export formats in one file: "
            + ", ".join(f"{f} ({n})" for f, n in formats_seen.items()))
    else:
        format_detected = "unknown"

    # Datetimes (file order is kept — never sorted).
    parsed = []
    datetime_failures = 0
    for msg in raw_messages:
        dt = _build_datetime(msg["first"], msg["second"], msg["year"],
                             msg["hour"], msg["minute"], msg["sec"],
                             msg["ampm"], date_order)
        if dt is None:
            datetime_failures += 1
            continue
        parsed.append({**msg, "datetime": dt})
    if datetime_failures:
        warnings.append(
            f"{datetime_failures} dated line(s) had an impossible "
            "date/time and were skipped")

    # Sender split + group-name detection (the sender of the encryption
    # notice is the group name in iOS exports). Each body is split twice:
    # the normalised spelling drives classification/templates, while the
    # original spelling is the anonymisation key — it must match the
    # stored text character for character (see _normalise_with_map).
    split = []
    all_senders = Counter()       # original spellings (anonymisation)
    all_senders_norm = Counter()  # normalised spellings (templates)
    group_names = set()
    for msg in parsed:
        sm = SENDER_RE.match(msg["body"])
        if sm:
            sender, text = sm.group(1).strip(), sm.group(2)
        else:
            sender, text = None, msg["body"]
        sm_orig = SENDER_RE.match(msg["body_orig"])
        if sm_orig:
            sender_orig, text_orig = sm_orig.group(1).strip(), sm_orig.group(2)
        else:
            sender_orig, text_orig = None, msg["body_orig"]
        if sender:
            all_senders_norm[sender] += 1
        if sender_orig:
            all_senders[sender_orig] += 1
        first_line = text.strip().split("\n", 1)[0]
        if first_line.lower().startswith(ENCRYPTED_PREFIX) and sender:
            group_names.add(sender.strip())
        split.append({**msg, "sender": sender, "text": text,
                      "sender_orig": sender_orig, "text_orig": text_orig,
                      "first_line": first_line})
    known_senders = set(all_senders_norm)

    # System classification (full templates + affected-participant rule).
    for msg in split:
        if msg["sender"] is None:
            msg["is_system"] = True
        else:
            msg["is_system"] = _is_system_message(
                msg["sender"], msg["first_line"], group_names,
                known_senders)

    # Per-message flags (from the normalised text, so a leading U+200E
    # cannot hide a media/deleted marker) and counts (from the original
    # text, as in eda.py, so lengths match the stored message).
    for msg in split:
        text = msg["text"]
        stripped = text.strip()
        first = stripped.split("\n", 1)[0].strip()
        msg["is_media"] = bool(MEDIA_RE.search(text)) or \
            first.lower() in BARE_MEDIA or \
            bool(DOCUMENT_OMITTED_RE.search(first))
        msg["is_deleted"] = bool(DELETED_RE.match(stripped))
        msg["is_self_deleted"] = bool(DELETED_SELF_RE.match(stripped))
        msg["is_poll"] = first.lower().startswith(POLL_PREFIX)
        msg["is_call"] = bool(CALL_RE.match(first))
        text_orig = msg["text_orig"]
        urls = URL_RE.findall(text_orig)
        msg["url_count"] = len(urls)
        msg["has_url"] = len(urls) > 0
        msg["emoji_count"] = len(
            EMOJI_RE.findall(text_orig.replace("\ufe0f", "")))
        msg["char_count"] = len(text_orig)
        if msg["is_media"] or msg["is_deleted"]:
            msg["word_count"] = 0
        else:
            # URL stripping (http(s) + bare domains) + curly-apostrophe
            # normalisation before word counting (EDA section 9).
            cleaned = text_orig.replace("\u2019", "'").replace("\u2018", "'")
            cleaned = URL_RE.sub(" ", cleaned)
            cleaned = BARE_URL_RE.sub(" ", cleaned)
            msg["word_count"] = len(cleaned.split())

    # Anonymisation: senders ranked by (non-system) message count, using
    # pandas value_counts exactly as eda.py does — including its tie
    # order — so User_XX numbering matches the Phase 3 output exactly.
    # Keys are the original sender spellings, so scrubbing matches the
    # stored text character for character.
    user_counts = Counter()
    sender_sequence = []
    for msg in split:
        if not msg["is_system"] and msg["sender_orig"]:
            user_counts[msg["sender_orig"]] += 1
            sender_sequence.append(msg["sender_orig"])
    ranked = list(pd.Series(sender_sequence).value_counts().index)
    anon_map = {name: f"User_{i + 1:02d}"
                for i, name in enumerate(ranked)}
    # Senders that only ever appear in system lines (e.g. people who were
    # added but never spoke) get numbers after the real senders, so their
    # names are still scrubbed from system bodies. This adds no names on
    # Android (its system lines have no sender field), so EDA numbering
    # there is unchanged.
    for name in all_senders:
        if name not in anon_map:
            anon_map[name] = f"User_{len(anon_map) + 1:02d}"

    scrub = _make_scrub(anon_map) if anonymise else (lambda s: s)
    for msg in split:
        if msg["is_system"]:
            msg["user"] = SYSTEM_USER
        elif anonymise:
            msg["user"] = anon_map.get(msg["sender_orig"], SYSTEM_USER)
        else:
            msg["user"] = msg["sender_orig"]
        msg["message"] = scrub(msg["text_orig"]) if anonymise else msg["text_orig"]

    rows = []
    out_of_order = 0
    max_dt = None
    for msg in split:
        dt = msg["datetime"]
        if max_dt is not None and dt < max_dt:
            out_of_order += 1
        max_dt = dt if max_dt is None or dt > max_dt else max_dt
        rows.append({
            "datetime": dt,
            "date": dt.date(),
            "year": dt.year,
            "month": dt.month,
            "month_name": dt.strftime("%B"),
            "day": dt.day,
            "weekday": dt.strftime("%A"),
            "hour": dt.hour,
            "minute": dt.minute,
            "period": f"{dt.hour:02d}-{(dt.hour + 1) % 24:02d}",
            "user": msg["user"],
            "is_system": bool(msg["is_system"]),
            "is_media": bool(msg["is_media"]),
            "is_deleted": bool(msg["is_deleted"]),
            "has_url": bool(msg["has_url"]),
            "url_count": int(msg["url_count"]),
            "emoji_count": int(msg["emoji_count"]),
            "word_count": int(msg["word_count"]),
            "char_count": int(msg["char_count"]),
            "message": msg["message"],
        })
    df = pd.DataFrame(rows, columns=COLUMNS)

    if out_of_order:
        warnings.append(
            f"{out_of_order} message(s) are out of chronological order; "
            "file order kept, timestamps were not sorted")

    # Dedupe counts (reported, never silently dropped).
    if len(df):
        exact_dupes = int(df.duplicated(
            subset=["datetime", "user", "message"]).sum())
        text_dupes = int(df.duplicated(subset=["message"]).sum())
    else:
        exact_dupes = text_dupes = 0
    if exact_dupes or text_dupes:
        warnings.append(
            f"{exact_dupes} exact duplicate row(s) and {text_dupes} "
            "duplicate message text(s) found; rows were kept, not dropped")

    # Residual anonymisation scan (pipeline check, EDA section 7).
    if anonymise and len(df):
        leaks = _residual_leaks(df["message"], anon_map)
        if leaks:
            raise AssertionError(
                "anonymisation residual check failed: "
                f"{len(leaks)} leak pattern(s) of kinds "
                f"{sorted(set(leaks))} remain in the output")

    multiline_messages = int(sum(1 for msg in split if "\n" in msg["text"]))
    system_messages = int(sum(1 for msg in split if msg["is_system"]))
    media_messages = int(sum(1 for msg in split if msg["is_media"]))
    deleted_messages = int(sum(1 for msg in split if msg["is_deleted"]))
    senders = int(len(user_counts))
    if len(df):
        date_range = [df["datetime"].min().strftime("%Y-%m-%d %H:%M:%S"),
                      df["datetime"].max().strftime("%Y-%m-%d %H:%M:%S")]
    else:
        date_range = None

    report = {
        "format_detected": format_detected,
        "encoding": None,  # filled in by the caller (file/bytes/text)
        "date_order": date_order,
        "date_order_confidence": confidence,
        "messages_parsed": int(len(df)),
        "unparseable_lines": int(unparseable_lines),
        "multiline_messages": multiline_messages,
        "continuation_lines": int(continuation_lines),
        "system_messages": system_messages,
        "media_messages": media_messages,
        "deleted_messages": deleted_messages,
        "exact_duplicate_rows": exact_dupes,
        "duplicate_message_texts": text_dupes,
        "senders": senders,
        "date_range": date_range,
        "warnings": warnings,
        # Extra diagnostics (not part of the required key set).
        "total_lines": int(total_lines),
        "datetime_parse_failures": int(datetime_failures),
        "formats_seen": dict(formats_seen),
        "date_order_evidence": evidence,
        "poll_messages": int(sum(1 for msg in split if msg["is_poll"])),
        "call_messages": int(sum(1 for msg in split if msg["is_call"])),
        "self_deleted_messages": int(
            sum(1 for msg in split if msg["is_self_deleted"])),
        "out_of_order_messages": int(out_of_order),
        "anonymised": bool(anonymise),
        "source": source_name,
    }
    return df, report


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def _empty_report(*, warnings, total_lines, unparseable_lines,
                  source_name="", anonymise=True):
    return {
        "format_detected": "unknown",
        "encoding": None,
        "date_order": "DD/MM",
        "date_order_confidence": "low",
        "messages_parsed": 0,
        "unparseable_lines": int(unparseable_lines),
        "multiline_messages": 0,
        "continuation_lines": 0,
        "system_messages": 0,
        "media_messages": 0,
        "deleted_messages": 0,
        "exact_duplicate_rows": 0,
        "duplicate_message_texts": 0,
        "senders": 0,
        "date_range": None,
        "warnings": list(warnings),
        "total_lines": int(total_lines),
        "datetime_parse_failures": 0,
        "formats_seen": {},
        "date_order_evidence": {"day_first_evidence": 0,
                                "month_first_evidence": 0},
        "poll_messages": 0,
        "call_messages": 0,
        "self_deleted_messages": 0,
        "out_of_order_messages": 0,
        "anonymised": bool(anonymise),
        "source": source_name,
    }


# --------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------
def parse_text(text: str, anonymise: bool = True):
    """Parse chat text. Returns (DataFrame, report dict)."""
    df, report = _parse_lines(text.splitlines(), anonymise=anonymise,
                              source_name="")
    report["encoding"] = "utf-8"
    if "anonymised" in report:
        report["anonymised"] = bool(anonymise)
    return df, report


def _decode_bytes(data: bytes):
    """Decode bytes with the fallback chain utf-8-sig -> utf-8 -> latin-1.
    Returns (text, encoding_used)."""
    last_error = None
    for enc in ENCODING_CHAIN:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error  # latin-1 cannot fail; unreachable in practice


def parse_bytes(data: bytes, filename: str, anonymise: bool = True):
    """Parse raw bytes of a ``.txt`` export or a ``.zip`` containing one.

    For a zip, the ``.txt`` entry is used (``_chat.txt`` preferred, else
    the largest ``.txt``). Returns (DataFrame, report dict).
    """
    name = (filename or "").strip()
    lower = name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            txt_names = [n for n in zf.namelist()
                         if n.lower().endswith(".txt")
                         and not n.endswith("/")]
            if not txt_names:
                df, report = _empty_df(), _empty_report(
                    warnings=["zip archive contains no .txt file"],
                    total_lines=0, unparseable_lines=0, source_name=name,
                    anonymise=anonymise)
                report["encoding"] = "utf-8-sig"
                return df, report
            preferred = [n for n in txt_names
                         if Path(n).name == "_chat.txt"]
            if preferred:
                chosen = preferred[0]
            else:
                chosen = max(txt_names,
                             key=lambda n: zf.getinfo(n).file_size)
            inner = zf.read(chosen)
            text, encoding = _decode_bytes(inner)
            df, report = _parse_lines(text.splitlines(),
                                      anonymise=anonymise, source_name=name)
            report["encoding"] = encoding
            report["warnings"] = (
                [f"zip entry used: {chosen}"]
                + ([f"zip contained {len(txt_names)} .txt files; "
                    f"used {chosen}"] if len(txt_names) > 1 else [])
                + report["warnings"])
            return df, report
    text, encoding = _decode_bytes(data)
    df, report = _parse_lines(text.splitlines(),
                              anonymise=anonymise, source_name=name)
    report["encoding"] = encoding
    return df, report


def parse_file(path, anonymise: bool = True):
    """Parse a chat export file. The file is read line by line (streaming);
    the encoding is retried as utf-8-sig -> utf-8 -> latin-1 and the one
    that worked is reported. Returns (DataFrame, report dict)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"chat export not found: {path}")
    last_error = None
    for enc in ENCODING_CHAIN:
        try:
            with path.open("r", encoding=enc, newline=None) as fh:
                df, report = _parse_lines(fh, anonymise=anonymise,
                                          source_name=path.name)
            report["encoding"] = enc
            return df, report
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise last_error  # pragma: no cover - latin-1 cannot fail


# --------------------------------------------------------------------------
# CLI: python -m src.preprocessor <file> [--no-anonymise] [--out-dir DIR]
# --------------------------------------------------------------------------
def _csv_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Format the DataFrame exactly like the EDA CSV (datetime and date
    as strings) for writing to disk."""
    out = df.copy()
    if len(out):
        out["datetime"] = pd.to_datetime(out["datetime"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S")
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out[COLUMNS]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse a WhatsApp chat export into an anonymised CSV "
                    "plus a JSON parse report (Phase 4 preprocessor).")
    parser.add_argument("file", help="chat export (.txt or .zip)")
    parser.add_argument("--no-anonymise", action="store_true",
                        help="keep original sender names / phone numbers")
    parser.add_argument("--out-dir", default=None,
                        help="output directory (default: data/processed "
                             "for the known project test files, else next "
                             "to the input file)")
    args = parser.parse_args(argv)

    in_path = Path(args.file)
    if not in_path.exists():
        print(f"error: file not found: {in_path}", file=sys.stderr)
        return 2
    df, report = parse_file(in_path, anonymise=not args.no_anonymise)

    # Output location: the known project test files go to data/processed/
    # under clearly named new files (never overwriting the EDA outputs);
    # anything else goes next to the input.
    project_root = Path(__file__).resolve().parent.parent
    known_stems = {"whatsapp-chat-data": "chat_parsed_phase4",
                   "_chat": "kamya_chat_parsed_phase4"}
    if args.out_dir:
        out_dir = Path(args.out_dir)
        stem = in_path.stem
        base_name = known_stems.get(stem, f"{stem}_parsed")
    elif in_path.stem in known_stems and _is_under(in_path, project_root):
        out_dir = project_root / "data" / "processed"
        base_name = known_stems[in_path.stem]
    else:
        out_dir = in_path.parent
        base_name = f"{in_path.stem}_parsed"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{base_name}.csv"
    json_path = out_dir / f"{base_name}.report.json"

    _csv_ready(df).to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=str)

    # Counts only — never message content.
    print(f"parsed {report['messages_parsed']} messages "
          f"({report['senders']} senders, {report['system_messages']} system, "
          f"{report['media_messages']} media, {report['deleted_messages']} deleted)")
    print(f"format: {report['format_detected']}; "
          f"encoding: {report['encoding']}; "
          f"date order: {report['date_order']} "
          f"({report['date_order_confidence']} confidence)")
    print(f"date range: {report['date_range']}")
    for w in report["warnings"]:
        print(f"warning: {w}")
    print(f"CSV: {csv_path}")
    print(f"report: {json_path}")
    return 0


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
