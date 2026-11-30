# WhatsApp Chat Analyzer — Phase 3 EDA Summary

Date: 2026-11-28. Primary dataset: Tusharnankani college-group WhatsApp export
(`whatsapp-chat-data.txt`, 13,655 parsed messages, Jan–Oct 2020).
All senders are anonymised (`User_01` … `User_154`, ranked by message count).
No real sender name, phone number, email or @handle appears in any output file
in this folder; see "Anonymisation" below for the method and verification.

Reproduce: `python3 eda.py` (primary EDA + charts + processed CSV),
`.venv/bin/python eda_secondary.py` (secondary datasets),
`notebooks/EDA.ipynb` (runnable notebook, same numbers).

## 1. Primary dataset — shape and parsing

| Item | Measured value |
|---|---|
| File size / lines | 1,291,897 bytes / 23,181 lines |
| Parsed messages | 13,655 |
| Continuation lines (multiline messages) | 9,526 lines in 1,441 messages |
| Unparseable lines before first message | 0 |
| Datetime parse failures | 0 |
| Date range | 2020-01-24 20:25 → 2020-10-02 10:13 (251 days; 242 days with messages) |
| Processed CSV | 13,655 rows × 20 columns, 0 missing values |
| Exact duplicate rows (datetime + user + message) | 122 |
| Duplicate message texts | 3,266 (mostly short repeats such as acknowledgements) |

**Date/time formats found: exactly one.** `DD/MM/YYYY, H:MM am/pm`
(11,154 pm / 2,501 am), Android 12-hour export, 4-digit year, no seconds.
No iOS bracket format, no 24-hour format in this file.

**Note on README discrepancy:** the source README says the export without media
is "about 40k messages", but the file in the repo parses to 13,655 messages.
The 40k figure could not be verified from the file; all numbers in this report
use the measured 13,655.

## 2. Users

- Distinct senders (excluding system notifications): **154**.
- System notifications: **276** (group creation, joins, encryption notice, …).
- Top 5 (anonymised): User_01 — 2,528 (18.51%), User_02 — 1,937 (14.19%),
  User_03 — 1,404 (10.28%), User_04 — 841 (6.16%), User_05 — 790 (5.79%).
- Top 2 users send ~33% of all messages; top 10 send ~68%.
- 25 users sent exactly one message.
- Source README reports 237 participants, so ~83 people never sent a message
  ("ghosts") — they do not appear in the export at all.

## 3. Time patterns

- Monthly: Jan 477, Feb 2,043, Mar 1,766, Apr 1,265, May 1,296, Jun 1,434,
  Jul 1,004, Aug 1,725, **Sep 2,532**, Oct 113 (partial month, ends 2 Oct).
- Daily: mean 56.43, median 30.5, max **504 on 2020-09-13**.
  Top days: 2020-09-13 (504), 2020-02-20 (379), 2020-09-20 (319),
  2020-08-26 (299), 2020-02-21 (278).
- Hourly peak: **21:00 (1,267)**, then 22:00 (1,194), 23:00 (1,154),
  14:00 (1,138), 17:00 (1,109). Quietest: 06:00 (3), 05:00 (21), 04:00 (36).
- Weekday peak: **Sunday (2,670)**, Thursday (2,191), Friday (2,161);
  lowest Monday (1,485).

## 4. Message content

- Text messages (excluding system/media/deleted): 12,381.
- Words: total 99,622; mean 8.05, median 4, max 552 words per message.
- Characters: mean 48.98, median 23, max 3,938.
- Longest messages (no text quoted): User_140, 2020-06-04, 3,938 chars;
  User_02, 2020-03-01, 3,455 chars; User_02, 2020-09-27, 3,074 chars /
  552 words (max word count).
- Media omitted: **687 (5.03%)**. Deleted messages: **311 (2.28%)**.
- Messages with a link: 569 (4.17%); total links: 767.
- Top domains: codeforces.com 91, youtu.be 68, www.youtube.com 44,
  medium.com 37, github.com 34, twitter.com 27, www.instagram.com 26,
  www.udemy.com 24, j.mp 24, forms.gle 21.

### Word frequency (top 20)

Stopwords: built-in English list + Roman-Hinglish list; URLs (http(s) and bare
`www./domain` forms), media markers and `[PHONE]/[EMAIL]/[NAME]/[HANDLE]`
placeholders stripped before counting. Unique words after removal: 7,685.

not 459, can 448, int 301, like 291, just 287, time 263, one 254,
mashup 249, codeforces 246, know 225, append 219, handle 217, get 207,
true 202, code 201, now 194, java 193, guys 186, good 179, also 175.

The vocabulary is coding-community flavoured (`int`, `append`, `codeforces`,
`mashup`, `java`, `true`) — this is a competitive-programming group, not a
general chat. Word-frequency results will not generalise to non-technical chats.

### Emoji (counted as visual clusters, not code points)

- Messages with emoji: 2,642 (19.35% of all messages). Total emoji clusters: 4,557.
- Top 10: 😂 1,896 (41.6% of all emoji), 👍 259, 🔥 254, 😅 224, 💯 185,
  🤣 132, 🤦‍♂️ 108, 👍🏻 99, 👏 74, 🙏 62.
- Counting method matters: naive per-code-point counting inflates the total to
  5,152 by counting skin-tone modifiers and ZWJ join parts as separate emojis.

### Language mix (heuristic, text messages only)

- Devanagari script: **0 messages (0%)**.
- Roman Hinglish marker words (hai, kya, nahi, acha, bhai, yaar, …): 1,347 (10.88%).
- English/ASCII, no Hinglish marker: 8,690 (70.19%).
- Other/mixed (non-ASCII, mostly emoji/symbols, no Hinglish marker): 2,344 (18.93%).
- Conclusion: Hinglish in this export is Roman-script code-mixing only.
  Phase 4 preprocessing must handle Roman Hinglish; Devanagari support is
  still needed for other exports but is untested by this dataset.

## 5. Outliers

- Burst day 2020-09-13: 504 messages, ~9× the daily mean (56.4).
- Feb 20–21 burst: 379 + 278 messages.
- Longest message 3,938 chars (271 words); max-words message 552 words —
  both are pasted code / long explanations, not conversational turns.
- 122 exact duplicate rows and 3,266 duplicate texts: mostly short repeats.
  Phase 4 must decide a dedupe policy (report, don't silently drop).

## 6. Secondary datasets (summary-level)

### Hinglish YouTube sentiment — `shae2977/hinglish-youtube-sentiments-dataset`

- 3,190 rows; columns: video_id, comment, likes, sentiment. 0 missing, 0 empty.
- Labels: Negative 1,427 (44.73%), Positive 993 (31.13%), Neutral 770 (24.14%).
- Comment length: mean 14.12 words / 71.81 chars; median 10 words; max 246 words.
- 9 duplicate comments. Directly downloadable, manually labelled — usable as-is
  for the Hinglish sentiment baseline.

### Emotion — `dair-ai/emotion` (config `split` only; `unsplit` 416,809 skipped)

- Train 16,000 / validation 2,000 / test 2,000; columns: text, label.
  Labels: 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise.
- Train balance: joy 5,362 (33.51%), sadness 4,666 (29.16%), anger 2,159
  (13.49%), fear 1,937 (12.11%), love 1,304 (8.15%), surprise 572 (3.58%).
  Validation/test splits show the same imbalance — stratify in training.
- Text length: mean ~19.2 words / ~96.9 chars; median 17 words; max 66 words.
- Duplicates: train 31, validation 2, test 0. 0 missing, 0 empty.

### Kamya Kaggle chat dataset — `kamyamehra/chat-dataset` (iOS format, parser test)

- Downloaded without login: public API endpoint returned HTTP 200
  (186,900-byte zip → `_chat.txt`, 629,174 bytes, 8,584 lines).
- Format: iOS bracket `[DD/MM/YY, H:MM:SS< U+202F >AM/PM] Sender: message`,
  seconds included, U+202F narrow no-break space before AM/PM,
  U+200E left-to-right mark on 1,099 lines.
- 5,057 dated lines, 3,527 continuation lines; 195 distinct dates;
  chronological range 2024-04-24 → 2024-11-25; 200 distinct sender strings.
- Deleted messages: 220. Media markers: "image omitted" 293, "video omitted" 4,
  "GIF omitted" 33. Polls: 4 lines.
- **The primary Android-12h parser matches 0 lines of this file** — it is the
  parser-robustness test case for Phase 4.

### Sentiment140 — NOT downloaded

- Deliberately skipped (305 MB). Subsample plan for training phase:
  balanced 50k–100k rows from the 1.6M-tweet file, TF-IDF + Logistic
  Regression / MultinomialNB / Linear SVM baseline.

## 7. Anonymisation (method + verification)

Applied to every output (processed CSV, charts, notebook, this report):

1. Sender display names → `User_01…User_154` (ranked by message count);
   also the base name (parenthetical suffix such as `(TSEC, CS)` stripped),
   because bare mentions of senders survive a full-name-only scrub.
2. Third-party private individuals named in forwarded/event text → `[NAME]`.
3. Phone numbers (`+CC…` and bare 10-digit, incl. `5+5` spaced) → `[PHONE]`;
   emails / UPI-style handles → `[EMAIL]`; @mentions → `[HANDLE]`
   (code decorators such as `@app.route` are NOT scrubbed).
4. Names printed next to a phone number in contact lists → `[NAME]`.
5. Placeholders are stripped before word counting so they never pollute
   word frequencies.

Verification performed: zero sender display names, zero base names, zero
third-party names from the observed list, zero phone numbers, zero emails and
zero @handles in the processed CSV (asserted in `eda.py`); a follow-up scan of
all output text files found no sender names; remaining capitalised word pairs
are technical terms, product names or public figures, not private individuals.
Public figures/authors/YouTubers mentioned in passing (e.g. well-known CEOs
and authors) were left as-is — they are not private individuals in this chat.
A few bare first-name mentions in mid-sentence may remain; they are not
linked to any identifier.

## 8. Data-quality issues (for Phase 4)

1. File is not strictly chronological at the start (26/01 encryption notice
   precedes 24/01 group-creation messages).
2. Single date format in the primary file; the iOS file uses a different
   format with invisible Unicode — the CampusX single-regex parser fails
   on both counts.
3. Multiline messages are common (1,441 messages / 9,526 lines primary).
4. Media/deleted markers vary by export (`<Media omitted>` vs
   `image/video/GIF omitted`; `This message was deleted`).
5. Duplicates: 122 exact rows, 3,266 repeated texts — needs a stated policy.
6. Skewed participation (top 2 users ≈ 33%) and 25 one-message users.
7. README's "~40k messages" claim does not match the 13,655 measured rows.
8. No Devanagari in the primary export; Hinglish is Roman-only here.
9. No timezone info in exports; datetimes are naive local times.
10. System notifications (276) need explicit handling (joins, creation,
    encryption notice); iOS system lines carry the group name as sender.
11. Emoji must be counted as visual clusters (ZWJ + skin tones), else the
    total is inflated by ~13% (5,152 vs 4,557).
12. Word counts are polluted by bare URLs and contractions unless stripped
    (`www`, `com`, `don`, `pm` appeared in the first pass).

## 9. What the Phase 4 parser must handle

- Date formats: Android 12-hour `DD/MM/YYYY, H:MM am/pm`; Android 24-hour;
  iOS bracket `[DD/MM/YY, H:MM:SS AM/PM]`; 2-digit and 4-digit years; optional
  seconds; case-insensitive am/pm; DD/MM vs MM/DD ambiguity (config or
  detection, never silent guessing).
- Invisible Unicode: U+200E (LRM), U+202F (narrow nbsp), U+00A0 — normalise
  before parsing.
- Multiline messages, out-of-order timestamps, empty files, files with no
  dated lines, very large files (streaming parse), UTF-8 BOM and encoding
  fallback (utf-8-sig → utf-8 → latin-1, errors reported).
- System messages: creation, joins/leaves/adds/removes, subject changes,
  encryption notices, security-code changes; iOS group-name sender prefix.
- Media/deleted markers in all observed variants; polls and call entries.
- Senders: names with parenthetical suffixes, phone-number senders, "You",
  names containing ':' (rare but possible).
- Dedup policy for exact-duplicate rows and repeated texts (report counts).
- Anonymisation as in §7, with residual scans as a pipeline check.
- Emoji cluster counting; URL stripping (http(s) + bare domains) before
  word counts; contraction normalisation (curly apostrophes included).

## 10. Files produced

- `data/raw/whatsapp-chat-data.txt` — primary export, unchanged (1,291,897 bytes).
- `data/raw/secondary/hinglish-youtube-sentiments-dataset/default/train/0000.parquet`
- `data/raw/secondary/emotion/split/{train,validation,test}/0000.parquet`
- `data/raw/secondary/kamya/_chat.txt` — iOS-format export (629,174 bytes).
- `data/processed/chat_parsed_anonymised.csv` — 13,655 rows × 20 columns.
- `notebooks/EDA.ipynb` — 16 cells, verified runnable (same numbers as `eda.py`).
- `eda.py`, `eda_secondary.py`, `build_notebook.py` — scripts used for this EDA.
- `reports/eda/eda_stats.json`, `reports/eda/secondary_datasets.json` — machine-readable stats.
- `reports/eda/*.png` — monthly_timeline, daily_timeline, top_users,
  hourly_activity, weekday_activity, activity_heatmap, message_length_hist,
  top_words, top_emojis, message_types.
- `reports/eda/EDA_SUMMARY.md` — this file.

## 11. Limitations of this EDA

- Single group, one coding community, Jan–Oct 2020, English-dominant:
  user/time/word patterns will not generalise to other chats.
- Kamya dataset analysed at summary level only (no full parse yet — that is
  Phase 4 work).
- Sentiment/emotion datasets are out-of-domain (Twitter/YouTube/Reddit),
  not WhatsApp; models trained on them need domain-shift evaluation.
- Language-mix figures are heuristic (marker-word based), not a classifier.
- No real chat content is quoted in any output; the processed CSV keeps
  message text locally for analysis only and must never be published.
