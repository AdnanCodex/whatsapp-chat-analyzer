"""Build notebooks/EDA.ipynb (nbformat) — runnable from notebooks/.

Loads only the anonymised processed CSV; no real sender names anywhere.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.12.3"}}
cells = []
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

cells.append(md(
    "# WhatsApp Chat Analyzer — Exploratory Data Analysis (Phase 3)\n\n"
    "**Primary dataset:** Tusharnankani college-group WhatsApp export "
    "(`whatsapp-chat-data.txt`, 13,655 parsed messages, Jan–Oct 2020).\n\n"
    "**Privacy:** this notebook reads only `data/processed/chat_parsed_anonymised.csv`. "
    "All senders are `User_01…User_154` (ranked by message count); real names and phone "
    "numbers were scrubbed from every column, including message text. No real chat content "
    "is quoted in this notebook.\n\n"
    "**Run it:** from `notebooks/`, paths are relative (`../data/processed/...`). "
    "Needs only pandas + matplotlib."))
cells.append(code(
    "import re\nfrom collections import Counter\n\nimport matplotlib.pyplot as plt\nimport pandas as pd\n\n"
    "df = pd.read_csv('../data/processed/chat_parsed_anonymised.csv', parse_dates=['datetime', 'date'])\n"
    "print('Shape (rows, cols):', df.shape)\nprint(df.dtypes)\nprint(df.head())"))
cells.append(md(
    "## 1. Data quality\n\nExpected: zero missing values (parser fills every field), some exact-duplicate "
    "rows (repeated short messages / re-sends), and many duplicate message texts (mostly short "
    "acknowledgements such as 'ok')."))
cells.append(code(
    "print('Missing values per column:')\nprint(df.isna().sum()[df.isna().sum() > 0])\n"
    "print('Missing values total:', int(df.isna().sum().sum()))\n"
    "print('Exact duplicate rows (datetime+user+message):', int(df.duplicated(subset=['datetime', 'user', 'message']).sum()))\n"
    "print('Duplicate message texts:', int(df.duplicated(subset=['message']).sum()))\n"
    "print('Date range:', df['datetime'].min(), '->', df['datetime'].max())\n"
    "print('Days with messages:', df['date'].nunique())"))
cells.append(md(
    "## 2. User distribution\n\nTop 2 users send ~33% of all messages — a heavily skewed group. "
    "25 users sent exactly one message; the source README reports 237 participants, so "
    "~83 people never sent a message (\"ghosts\")."))
cells.append(code(
    "users = df[df['user'] != 'group_notification']['user'].value_counts()\n"
    "print('Senders:', len(users))\n"
    "print((users / len(df) * 100).round(2).head(10))\n"
    "users.head(10).sort_values().plot(kind='barh', color='#2E86AB', figsize=(8, 5))\n"
    "plt.title('Top 10 most active users (anonymised)'); plt.xlabel('Messages'); plt.tight_layout(); plt.show()"))
cells.append(md(
    "## 3. Time patterns\n\nActivity peaks in Sep 2020 (2,532 msgs) and Feb 2020 (2,043). "
    "Busiest day: 2020-09-13 with 504 messages. Peak hour is 21:00; peak weekday is Sunday."))
cells.append(code(
    "monthly = df.groupby(df['datetime'].dt.to_period('M')).size()\n"
    "monthly.index = monthly.index.astype(str)\n"
    "monthly.plot(kind='bar', color='#2E86AB', figsize=(10, 4))\n"
    "plt.title('Messages per month'); plt.ylabel('Messages'); plt.xticks(rotation=45); plt.tight_layout(); plt.show()\n\n"
    "daily = df.groupby('date').size()\n"
    "print('Mean msgs/day:', round(daily.mean(), 2), '| median:', daily.median(), '| max:', daily.max(), 'on', daily.idxmax())\n"
    "daily.plot(linewidth=0.8, color='#2E86AB', figsize=(10, 4))\n"
    "plt.title('Messages per day'); plt.ylabel('Messages'); plt.tight_layout(); plt.show()"))
cells.append(code(
    "df.groupby('hour').size().plot(kind='bar', color='#F18F01', figsize=(9, 4))\n"
    "plt.title('Messages by hour'); plt.xlabel('Hour (24h)'); plt.ylabel('Messages'); plt.tight_layout(); plt.show()\n\n"
    "wd = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']\n"
    "df.groupby('weekday').size().reindex(wd).plot(kind='bar', color='#6A994E', figsize=(8, 4))\n"
    "plt.title('Messages by weekday'); plt.ylabel('Messages'); plt.xticks(rotation=30); plt.tight_layout(); plt.show()\n\n"
    "heat = df.pivot_table(index='weekday', columns='hour', values='message', aggfunc='count').reindex(wd).fillna(0)\n"
    "plt.figure(figsize=(10, 4.5)); plt.imshow(heat.values, aspect='auto', cmap='Blues')\n"
    "plt.xticks(range(24), range(24)); plt.yticks(range(7), wd)\n"
    "plt.title('Activity heatmap: weekday x hour'); plt.xlabel('Hour'); plt.colorbar(label='Messages')\n"
    "plt.tight_layout(); plt.show()"))
cells.append(md(
    "## 4. Message length\n\nShort messages dominate: median 4 words / 23 chars per text message. "
    "The longest message is 3,938 chars — likely a pasted code block or long explanation."))
cells.append(code(
    "text = df[(~df['is_system']) & (~df['is_media']) & (~df['is_deleted'])]\n"
    "print(text['word_count'].describe())\n"
    "print('Longest messages (user, datetime, chars, words) — no text quoted:')\n"
    "print(text.sort_values('char_count', ascending=False)[['user', 'datetime', 'char_count', 'word_count']].head())\n"
    "text['word_count'].clip(upper=100).plot(kind='hist', bins=30, color='#6A994E', figsize=(8, 4))\n"
    "plt.title('Message length in words (clipped at 100)'); plt.xlabel('Words'); plt.ylabel('Messages')\n"
    "plt.tight_layout(); plt.show()"))
cells.append(md(
    "## 5. Words, emojis, links, media\n\nStopwords: a built-in English list + a Roman-Hinglish list (hai, kya, nahi, acha, "
    "bhai, yaar, ...). Bare URLs (`www.x.com`) are stripped before counting, and emoji are "
    "counted as visual clusters (skin-tone modifiers / ZWJ joins are not separate emojis)."))
cells.append(code(
    "EN_STOP = set('a about above after again against all am an and any are as at be because been before being below between both but by could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself me more most my myself nor of on once only or other ought our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with you your yours yourself yourselves ok okay yes no yeah yup lol omg btw im dont cant wont isnt arent wasnt werent havent hasnt hadnt doesnt didnt couldnt shouldnt wouldnt ive ill id youre hes shes its weve theyre thats theres heres lets whats pm am th st nd rd'.split())\n"
    "HI_STOP = set('hai hain ho hoga hogi honge tha thi theen hua hui hue raha rahe rahi kar karta karti karte karo karna kiya kiye ki ka ke ko se mein me ne pe par tak bhi hi to aur ya ye yeh wo woh jo so jab tab kya kyu kyun kaisa kaisi kaise kahan kab kaun kis mera meri mere tera teri tere apna apni apne hamara hamari tumhara tumhari aapka aapki nahi nhi na mat chahiye theek acha accha achha bahut bohot boht bura bhai yaar arre abhi aaj kal phir lekin magar agar mujhe tujhe use usse isse inhe unhe sab kuch kuch wala wali wale de di do jaa jao gaya gayi gaye aaya aayi aaye batao dekho suno chal chalo arey haan han ek do teen char paanch saara zara thoda bilkul sahi galat thanks shukriya please ji sir mam baat bahot bhaiya didi cannot'.split())\n"
    "STOP = EN_STOP | HI_STOP\n"
    "URL_RE = re.compile(r'https?://\\S+')\n"
    "BARE_RE = re.compile(r'(?:www\\.)\\S+|\\b[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.(?:com|in|org|net|io|co|me|ly|gg|gl|mp|be|ai|dev|app|xyz|info|edu|gov|uk|us)\\b\\S*', re.I)\n"
    "words = Counter()\n"
    "for s in text['message']:\n"
    "    s = BARE_RE.sub(' ', URL_RE.sub(' ', str(s))).replace(\"'\", '').replace('\\u2019', '').replace('\\u2018', '')\n    s = re.sub(r'\\[(?:PHONE|EMAIL|NAME|HANDLE)\\]', ' ', s)\n"
    "    words.update(w for w in re.findall(r'[A-Za-z\\u0900-\\u097F]+', s.lower()) if w not in STOP and len(w) > 1)\n"
    "print('Top 20 words:', words.most_common(20))\n"
    "print('Unique words after stopword removal:', len(words))\n"
    "pd.Series(dict(words.most_common(20))).sort_values().plot(kind='barh', color='#2E86AB', figsize=(8, 5))\n"
    "plt.title('Top 20 words'); plt.xlabel('Count'); plt.tight_layout(); plt.show()"))
cells.append(code(
    "BASE = ('\\U0001F600-\\U0001F64F\\U0001F300-\\U0001F5FF\\U0001F680-\\U0001F6FF\\U0001F700-\\U0001F77F\\U0001F780-\\U0001F7FF\\U0001F800-\\U0001F8FF\\U0001F900-\\U0001F9FF\\U0001FA00-\\U0001FA6F\\U0001FA70-\\U0001FAFF\\U00002600-\\U000026FF\\U00002700-\\U000027BF\\U0001F1E6-\\U0001F1FF\\u203C\\u2049\\u00A9\\u00AE\\u3030\\u303D\\u3297\\u3299\\u2640\\u2642\\u2695\\u2696\\u2708\\u2764\\u2B50\\u2B55')\n"
    "EMOJI_RE = re.compile(f'(?:[{BASE}][\\U0001F3FB-\\U0001F3FF]?(?:\\u200d[{BASE}][\\U0001F3FB-\\U0001F3FF]?)*|[0-9#*]\\u20e3)')\n"
    "ec = Counter()\n"
    "for s in df['message'].astype(str):\n"
    "    ec.update(EMOJI_RE.findall(s.replace('\\ufe0f', '')))\n"
    "print('Messages with emoji:', int((df['emoji_count'] > 0).sum()), '| total emoji clusters:', sum(ec.values()))\n"
    "print('Top 10 emojis:', ec.most_common(10))\n"
    "pd.Series(dict(ec.most_common(10))).sort_values().plot(kind='barh', color='#F18F01', figsize=(8, 4.5))\n"
    "plt.title('Top 10 emojis'); plt.xlabel('Count'); plt.tight_layout(); plt.show()"))
cells.append(code(
    "from urllib.parse import urlparse\n"
    "print('Media omitted:', int(df['is_media'].sum()), '| deleted:', int(df['is_deleted'].sum()),\n"
    "      '| system notifications:', int(df['is_system'].sum()))\n"
    "print('Messages with a link:', int(df['has_url'].sum()), '| total links:', int(df['url_count'].sum()))\n"
    "doms = Counter()\n"
    "for s in df.loc[df['has_url'], 'message']:\n"
    "    for u in re.findall(r'https?://\\S+', str(s)):\n"
    "        doms[urlparse(u).netloc.lower()] += 1\n"
    "print('Top domains:', doms.most_common(10))"))
cells.append(md(
    "## 6. Key findings & what Phase 4 must handle\n\n"
    "1. **One format only in the primary file** — Android 12-hour `DD/MM/YYYY, H:MM am/pm`. "
    "The Kamya (iOS) file uses `[DD/MM/YY, H:MM:SS< U+202F >AM/PM]`, seconds, a U+202F narrow "
    "no-break space, and U+200E marks; the primary parser matches **0** of its lines.\n"
    "2. **Multiline messages are common** — 1,441 messages span multiple lines (9,526 continuation lines).\n"
    "3. **Media/deleted markers vary** — `<Media omitted>` (687) here vs `<image/video/GIF omitted>` "
    "(293/4/33) in the iOS file; deleted-message markers appear 311 times here, 220 there.\n"
    "4. **Skewed participation** — top 2 users ≈ 33% of messages; 25 one-message users.\n"
    "5. **No Devanagari script** in this export (0 messages); Roman Hinglish markers in 10.9% of "
    "text messages — the chat is mostly English with Hinglish code-mixing.\n"
    "6. **Emoji are concentrated** — 😂 alone is 1,896 of 4,557 emoji clusters (41.6%).\n"
    "7. **Duplicate texts** (3,266) are mostly short repeats; exact duplicate rows: 122.\n"
    "8. **Secondary datasets check out** — Hinglish YouTube sentiment: 3,190 rows, "
    "Neg 44.7% / Pos 31.1% / Neu 24.1%; dair-ai/emotion: 16k/2k/2k, joy ~33.5%, surprise ~3.6% "
    "(imbalanced — stratify in training)."))

nb.cells = cells
nbf.write(nb, "notebooks/EDA.ipynb")
print("Wrote notebooks/EDA.ipynb with", len(cells), "cells")
