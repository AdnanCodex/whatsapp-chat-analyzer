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
        r'<script\s+src="assets/jspdf\.umd\.min\.js"\s+integrity="([^"]+)"\s*></script>',
        index,
    )
    check("Local jsPDF script has SRI", match is not None)

    asset = ROOT / "assets" / "jspdf.umd.min.js"
    check("Local jsPDF asset exists", asset.is_file())
    if match and asset.is_file():
        expected = "sha384-" + base64.b64encode(
            hashlib.sha384(asset.read_bytes()).digest()
        ).decode()
        check("jsPDF SRI matches bundled asset", match.group(1) == expected)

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

    streamlit = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    check("Streamlit PDF filters no-data person types", "real_type_rows" in streamlit)

    vercel = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    headers = {}
    for entry in vercel.get("headers", []):
        for item in entry.get("headers", []):
            headers[item.get("key")] = item.get("value", "")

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
        headers.get("Cache-Control") == "no-store, max-age=0",
    )

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    check(".gitignore blocks raw data", "data/raw/" in gitignore)
    check(".gitignore blocks processed data", "data/processed/" in gitignore)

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
