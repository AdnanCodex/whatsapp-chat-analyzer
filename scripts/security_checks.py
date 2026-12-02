"""Verify the browser demo security posture.

Run from the repository root:

    python scripts/security_checks.py

The checks are intentionally dependency-free. They verify the public demo's
zero-upload posture, local-only scripts, SRI, Vercel headers, and repository
data hygiene without inspecting or printing chat content.
"""

import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILURES = []


def check(name, condition):
    ok = bool(condition)
    print(("PASS" if ok else "FAIL"), "-", name)
    if not ok:
        FAILURES.append(name)


def main():
    index = (ROOT / "index.html").read_text(encoding="utf-8")

    check("CSP meta present", 'http-equiv="Content-Security-Policy"' in index)
    check("CSP blocks network connections", "connect-src 'none'" in index)
    check("CSP blocks inline event handler attributes", "script-src-attr 'none'" in index)
    check("CSP upgrades insecure requests", "upgrade-insecure-requests" in index)
    check(
        "Referrer metadata is no-referrer",
        '<meta name="referrer" content="no-referrer" />' in index,
    )
    check("No external URLs in index.html", re.search(r"https?://", index) is None)
    check(
        "No external script src",
        re.search(r'<script[^>]+src=["\']https?://', index, re.I) is None,
    )
    check(
        "No external stylesheet href",
        re.search(r'<link[^>]+href=["\']https?://', index, re.I) is None,
    )

    banned_patterns = [
        r"\bfetch\s*\(",
        r"\bXMLHttpRequest\b",
        r"\bsendBeacon\b",
        r"\bWebSocket\b",
        r"\blocalStorage\b",
        r"\bsessionStorage\b",
        r"\bindexedDB\b",
        r"document\.cookie",
        r"\beval\s*\(",
        r"\bnew\s+Function\s*\(",
    ]
    for pattern in banned_patterns:
        check(f"No banned API pattern {pattern}", re.search(pattern, index) is None)

    match = re.search(
        r'<script\s+src="assets/jspdf-4\.2\.1\.umd\.min\.js"\s+integrity="([^"]+)"\s*></script>',
        index,
    )
    check("Local jsPDF script has SRI", match is not None)

    asset = ROOT / "assets" / "jspdf-4.2.1.umd.min.js"
    check("Local jsPDF asset exists", asset.is_file())
    if asset.is_file():
        header = asset.read_bytes()[:512].decode("utf-8", "ignore")
        version_match = re.search(r"Version\s+(\d+)\.(\d+)\.(\d+)", header)
        version = tuple(int(part) for part in version_match.groups()) if version_match else (0, 0, 0)
        check("jsPDF version is patched 4.2.1 or newer", version >= (4, 2, 1))
    if match and asset.is_file():
        expected = "sha384-" + base64.b64encode(
            hashlib.sha384(asset.read_bytes()).digest()
        ).decode()
        check("jsPDF SRI matches bundled asset", match.group(1) == expected)

    for api_name in ["addJS", "AcroForm", "createAnnotation", "loadFile", "addFont", "doc.html("]:
        check(f"Vulnerable jsPDF API not used: {api_name}", api_name not in index)
    check("Emoji labels are HTML escaped", "escapeHTML(it.label)" in index)

    check("PDF export still guards jsPDF availability", "window.jspdf" in index)
    check("CSV export path remains present", "exportCSV" in index and "Blob" in index)
    check("PDF member table omits Predicted type column", '"Predicted type"' not in index)
    check(
        "PDF type distribution excludes insufficient and weak types",
        "!pr.pt.insufficient && !pr.pt.weak" in index,
    )
    check(
        "PDF person header omits not enough data type line",
        "Person type: not enough data yet" not in index,
    )
    check("Browser memory wipe on pagehide present", "wipeSensitiveState" in index)

    api = (ROOT / "api" / "main.py").read_text(encoding="utf-8")
    check("API upload TTL present", "UPLOAD_TTL_SECONDS" in api)
    check("API upload cap present", "MAX_STORED_UPLOADS" in api)
    check("API delete upload endpoint present", '@app.delete("/upload/{upload_id}")' in api)
    check("API security headers middleware present", "security_headers" in api)
    check("API no-store header present", '"Cache-Control"] = "no-store"' in api)
    check("API rate limiting present", "_preflight_limit_response" in api and "RATE_LIMIT_UPLOAD_REQUESTS" in api)
    check("API upload content length guard present", "MAX_UPLOAD_CONTENT_LENGTH" in api)
    check("API chunked upload read present", "UPLOAD_READ_CHUNK_BYTES" in api and "file.read(UPLOAD_READ_CHUNK_BYTES)" in api)
    check("API upload concurrency bound present", "_UPLOAD_SEMAPHORE" in api and "asyncio.to_thread" in api)
    check("API model hash verification present", "_verified_model_path" in api)

    streamlit = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    check("Streamlit PDF filters no-data person types", "real_type_rows" in streamlit)
    check("Streamlit model hash verification present", "_verified_model_path" in streamlit)

    def pinned_hash(text, name):
        found = re.search(rf'{name}\s*=\s*"([0-9a-f]{{64}})"', text)
        return found.group(1) if found else ""

    def file_sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sentiment_hash = file_sha256(ROOT / "models" / "sentiment_model.pkl")
    emotion_hash = file_sha256(ROOT / "models" / "emotion_model.pkl")
    check(
        "API pinned model hashes match files",
        pinned_hash(api, "SENTIMENT_MODEL_SHA256") == sentiment_hash
        and pinned_hash(api, "EMOTION_MODEL_SHA256") == emotion_hash,
    )
    check(
        "Streamlit pinned model hashes match files",
        pinned_hash(streamlit, "SENTIMENT_MODEL_SHA256") == sentiment_hash
        and pinned_hash(streamlit, "EMOTION_MODEL_SHA256") == emotion_hash,
    )

    vercel = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    headers = {}
    cache_by_source = {}
    for entry in vercel.get("headers", []):
        source = entry.get("source", "")
        for item in entry.get("headers", []):
            if source == "/(.*)":
                headers[item.get("key")] = item.get("value", "")
            if item.get("key") == "Cache-Control":
                cache_by_source[source] = item.get("value", "")

    check(
        "Vercel CSP header present",
        "connect-src 'none'" in headers.get("Content-Security-Policy", ""),
    )
    check(
        "Vercel CSP blocks framing",
        "frame-ancestors 'none'" in headers.get("Content-Security-Policy", ""),
    )
    check("Vercel nosniff header present", headers.get("X-Content-Type-Options") == "nosniff")
    check("Vercel referrer header present", headers.get("Referrer-Policy") == "no-referrer")
    check(
        "Vercel permissions header present",
        "camera=()" in headers.get("Permissions-Policy", ""),
    )
    check("Vercel frame header present", headers.get("X-Frame-Options") == "DENY")
    check(
        "Vercel COOP/CORP headers present",
        headers.get("Cross-Origin-Opener-Policy") == "same-origin"
        and headers.get("Cross-Origin-Resource-Policy") == "same-origin",
    )
    check(
        "Vercel HSTS header present",
        "max-age=31536000" in headers.get("Strict-Transport-Security", ""),
    )
    check(
        "Vercel CSP blocks inline event handler attributes",
        "script-src-attr 'none'" in headers.get("Content-Security-Policy", ""),
    )
    check(
        "Vercel COEP header present",
        headers.get("Cross-Origin-Embedder-Policy") == "require-corp",
    )
    check(
        "Vercel cross-domain policy header present",
        headers.get("X-Permitted-Cross-Domain-Policies") == "none",
    )
    check(
        "Vercel HTML no-store header present",
        cache_by_source.get("/") == "no-store, max-age=0"
        and cache_by_source.get("/index.html") == "no-store, max-age=0",
    )
    check(
        "Vercel versioned asset immutable cache present",
        cache_by_source.get("/assets/(.*)") == "public, max-age=31536000, immutable",
    )

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    check(".gitignore blocks raw data", "data/raw/" in gitignore)
    check(".gitignore blocks processed data", "data/processed/" in gitignore)

    security_doc = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    check(
        "Security docs state OWASP ruleset is not enabled",
        "OWASP managed ruleset is not enabled" in security_doc
        and "OWASP managed ruleset is not enabled" in readme,
    )
    check(
        "Security docs do not claim OWASP ruleset enabled",
        "managed OWASP and Bot Protection rulesets are enabled" not in security_doc
        and "Firewall OWASP/Bot Protection rulesets" not in readme,
    )
    check(
        "Security docs state Bot Protection Challenge",
        "Bot Protection set to Challenge" in security_doc
        and "Bot Protection set to Challenge" in readme,
    )

    vercelignore = (ROOT / ".vercelignore").read_text(encoding="utf-8")
    for token in ["api/", "src/", "tests/", "models/", "scripts/", "streamlit_app.py", "requirements"]:
        check(f".vercelignore excludes {token}", token in vercelignore)

    try:
        tracked = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files"], text=True
        ).splitlines()
    except Exception as exc:  # pragma: no cover - local repository check
        check(f"git ls-files available ({exc})", False)
        tracked = []

    check("No raw data tracked", not any(p.startswith("data/raw/") for p in tracked))
    check(
        "No processed data tracked",
        not any(p.startswith("data/processed/") for p in tracked),
    )
    check("Synthetic sample tracked", "data/sample_chat.txt" in tracked)

    if FAILURES:
        print("Security checks failed:", ", ".join(FAILURES))
        return 1

    print("All security checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
