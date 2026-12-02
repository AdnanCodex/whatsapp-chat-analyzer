# Security

This document describes the security model for the WhatsApp Chat Analyzer browser demo, the optional Python/FastAPI path, and the public repository. It is an evidence-based hardening summary, not a claim of absolute anonymity.

## Public browser demo

- The chat file is selected by the user and read locally with the browser File API (`FileReader` / `arrayBuffer`). ZIP files are extracted in the browser.
- The demo has no chat-processing backend. Static hosting serves code and assets only; chat data is not uploaded to the developer, GitHub Pages, Vercel, or a third-party service.
- The page uses a Content Security Policy with `connect-src 'none'`, blocking fetch, XHR, WebSocket, EventSource and beacon-style network calls from the demo.
- External scripts are not used. jsPDF is bundled locally at `assets/jspdf.umd.min.js` and loaded with a Subresource Integrity hash.
- The page sets `referrer` to `no-referrer`.
- Vercel serves additional response headers: CSP with `frame-ancestors 'none'`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, a restrictive `Permissions-Policy`, `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`, `X-Frame-Options: DENY`, and HSTS.
- GitHub Pages cannot set custom response headers, so it relies on the in-page CSP, referrer metadata, local-only scripts and SRI.
- The UI, PDF and CSV outputs contain aggregate counts and statistics only. Raw message transcripts are not rendered or exported.

## Optional Python / FastAPI path

- The API accepts only `.txt` / `.zip` uploads up to 50 MB.
- Parsing uses anonymisation: senders become `User_XX` identifiers; phone numbers, emails, handles and third-party names are replaced with `[PHONE]`, `[EMAIL]`, `[HANDLE]` and `[NAME]`.
- A residual leak scan fails parsing if sender names, third-party names, phone numbers or emails remain after anonymisation.
- Parsed data is kept only in memory under a UUID upload id. The API path does not write chats to disk or a database.
- If the API is publicly self-hosted, the server operator is inside the trust boundary while data is processed in memory. The public deployment avoids this by using the static browser demo.

## Repository hygiene

- `.gitignore` blocks `data/raw/` and `data/processed/`; real chat exports and processed real-chat tables are not committed.
- The public repository contains a synthetic sample chat and aggregate reports only.
- `.vercelignore` excludes Python server code, models, tests, scripts and requirements files from the Vercel static deployment.
- Run `python scripts/security_checks.py` to verify the demo security posture: CSP and referrer metadata, no external script/style URLs, no chat-data network/storage APIs in `index.html`, SRI match for the bundled jsPDF asset, Vercel security headers, and repository data hygiene.

## Residual risks

- A WhatsApp `.txt` export is plaintext on the user's device. This project does not encrypt the original export.
- Aggregate reports can reveal communication patterns and word-frequency information. Treat exported reports as sensitive.
- The single-file browser demo allows inline script/style in CSP because the demo is intentionally self-contained. External scripts, eval-style execution, network connections, framing, workers, objects and form submissions are blocked.
- Personally sending a chat file to another person is outside the app's control.

## Reporting

Open a GitHub issue with a clear description of the security concern. Do not attach private chat exports, credentials, API keys, or personal data to the issue.
