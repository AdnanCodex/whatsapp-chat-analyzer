# Security

This document describes the security model for the WhatsApp Chat Analyzer browser demo, the optional Python/FastAPI path, and the public repository. It is an evidence-based hardening summary, not a claim of absolute anonymity.

## Public browser demo

- The chat file is selected by the user and read locally with the browser File API (`FileReader` / `arrayBuffer`). ZIP files are extracted in the browser.
- The demo has no chat-processing backend. Static hosting serves code and assets only; chat data is not uploaded to the developer, GitHub Pages, Vercel, or a third-party service. A person without the `.txt` file therefore has no server copy, account, share link or API endpoint from which to fetch another person's chat.
- The page uses a Content Security Policy with `connect-src 'none'`, blocking fetch, XHR, WebSocket, EventSource and beacon-style network calls from the demo. `script-src-attr 'none'` also blocks inline event-handler attributes.
- External scripts are not used. jsPDF 4.2.1 is bundled locally at `assets/jspdf-4.2.1.umd.min.js` and loaded with a Subresource Integrity hash. The demo does not call jsPDF `addJS`, AcroForm, annotation, HTML or file-loading APIs.
- The page sets `referrer` to `no-referrer`. Download blob URLs are revoked shortly after use, the file input is cleared after selection, and in-memory analysis state is wiped on non-persisted page hide.
- Vercel serves additional response headers: CSP with `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, a restrictive `Permissions-Policy`, `Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `X-Frame-Options: DENY`, `X-Permitted-Cross-Domain-Policies: none`, HSTS, and `Cache-Control: no-store` for HTML entry points. Versioned assets under `/assets/` use immutable edge caching to reduce origin load.
- DDoS protection for the public demo is primarily at the hosting edge: Vercel system mitigations are active, Vercel Firewall is enabled with Bot Protection set to Challenge, a per-IP rate-limit rule challenges abusive request floods, and write methods are denied because the static demo needs only GET/HEAD. The Vercel OWASP managed ruleset is not enabled because it requires an Enterprise plan. GitHub Pages is also a static platform deployment with no chat-processing backend. Vercel Attack Mode remains available for an active attack but is not left on during normal operation because it challenges every visitor.
- GitHub Pages cannot set custom response headers, so it relies on the in-page CSP, referrer metadata, local-only scripts and SRI.
- The UI, PDF and CSV outputs contain aggregate counts and statistics only. Raw message transcripts are not rendered or exported. The overall PDF member table omits the Predicted type column and excludes not-enough-data person-type categories.

## Optional Python / FastAPI path

- The API accepts only `.txt` / `.zip` uploads up to 50 MB. Oversized `Content-Length` values are rejected before parsing, uploads are read in bounded chunks, parsing runs in a worker thread, and concurrent parsing is capped.
- API traffic is rate limited per client IP: general requests, uploads and exports have separate fixed-window limits and return `429` with `Retry-After` when exceeded. Set `TRUST_PROXY_HEADERS=1` only when the API runs behind a trusted reverse proxy that overwrites forwarding headers.
- Trained model pickle files are loaded only after SHA-256 verification against hashes pinned in code. A mismatch falls back to the rule-based lexicon instead of loading unverified pickle bytes.
- Parsing uses anonymisation: senders become `User_XX` identifiers; phone numbers, emails, handles and third-party names are replaced with `[PHONE]`, `[EMAIL]`, `[HANDLE]` and `[NAME]`.
- A residual leak scan fails parsing if sender names, third-party names, phone numbers or emails remain after anonymisation.
- Parsed data is kept only in memory under a UUID upload id. The API path does not write chats to disk or a database.
- In-memory uploads expire after 30 minutes, the store is capped, and `DELETE /upload/{upload_id}` removes an upload immediately. API responses carry `Cache-Control: no-store` and browser hardening headers.
- If the API is publicly self-hosted, the server operator is inside the trust boundary while data is processed in memory. The public deployment avoids this by using the static browser demo.

## Repository hygiene

- `.gitignore` blocks `data/raw/` and `data/processed/`; real chat exports and processed real-chat tables are not committed.
- The public repository contains a synthetic sample chat and aggregate reports only.
- `.vercelignore` excludes Python server code, models, tests, scripts and requirements files from the Vercel static deployment.
- Run `python scripts/security_checks.py` to verify the demo security posture: CSP and referrer metadata, no external script/style URLs, no chat-data network/storage APIs in `index.html`, patched jsPDF version and SRI match, no vulnerable jsPDF APIs, API rate-limit/hash controls, Vercel security/cache headers, and repository data hygiene.

## Residual risks

- A WhatsApp `.txt` export is plaintext on the user's device. This project does not encrypt the original export.
- Aggregate reports can reveal communication patterns and word-frequency information. Treat exported reports as sensitive.
- The single-file browser demo allows inline script/style blocks in CSP because the demo is intentionally self-contained. External scripts, inline event-handler attributes, eval-style execution, network connections, framing, workers, objects and form submissions are blocked.
- Personally sending a chat file to another person is outside the app's control.

## Reporting

Open a GitHub issue with a clear description of the security concern. Do not attach private chat exports, credentials, API keys, or personal data to the issue.
