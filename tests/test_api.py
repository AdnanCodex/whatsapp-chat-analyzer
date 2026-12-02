"""API tests for ``api/main.py`` (FastAPI, in-process TestClient).

No server is started. The sample chat is uploaded once per module and
its ``upload_id`` is shared. Only counts / labels are asserted — the
only message string used is a negative check that a sample phrase
does NOT appear in any response body.
"""

import pytest
from fastapi.testclient import TestClient

from conftest import SAMPLE_FILE
import api.main as api_main
from api.main import STORE, UPLOAD_TTL_SECONDS, app

STATS_ENDPOINTS = [
    "/stats/overview",
    "/stats/activity",
    "/stats/members",
    "/stats/words",
    "/stats/emoji",
    "/stats/sentiment",
    "/stats/engagement",
]

# Full sample-chat phrases / sender names that must never leak into a
# response body (anonymised User_XX ids and single top-word tokens are OK).
FORBIDDEN_STRINGS = [
    "Assalam o alaikum",
    "Ali Raza",
    "Sara Khan",
    "Bilal Ahmed",
    "Ayesha Malik",
]


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def upload_id(client):
    data = SAMPLE_FILE.read_bytes()
    resp = client.post(
        "/upload", files={"file": ("sample_chat.txt", data, "text/plain")}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["upload_id"]


@pytest.fixture(scope="module")
def upload_response(client):
    data = SAMPLE_FILE.read_bytes()
    return client.post(
        "/upload", files={"file": ("sample_chat.txt", data, "text/plain")}
    )


def test_health_returns_200_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_root_returns_200(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["name"] == "WhatsApp Chat Analyzer API"


def test_upload_sample_chat_returns_29_messages(upload_response):
    assert upload_response.status_code == 200
    body = upload_response.json()
    assert body["summary"]["messages"] == 29
    assert body["summary"]["senders"] == 4
    assert body["summary"]["media_messages"] == 1
    assert body["summary"]["deleted_messages"] == 1
    assert "upload_id" in body


@pytest.mark.parametrize("endpoint", STATS_ENDPOINTS)
def test_each_stats_endpoint_returns_200(client, upload_id, endpoint):
    resp = client.get(endpoint, params={"upload_id": upload_id})
    assert resp.status_code == 200, f"{endpoint}: {resp.text[:300]}"
    assert resp.json()["upload_id"] == upload_id


def test_stats_overview_counts_match_sample(client, upload_id):
    body = client.get("/stats/overview", params={"upload_id": upload_id}).json()
    assert body["messages"] == 29
    assert body["senders"] == 4
    assert body["media_messages"] == 1
    assert body["deleted_messages"] == 1


def test_stats_sentiment_uses_trained_models(client, upload_id):
    body = client.get("/stats/sentiment", params={"upload_id": upload_id}).json()
    assert body["model"] == "trained"
    # 29 messages minus 1 media minus 1 deleted = 27 scorable.
    assert body["messages_scored"] == 27
    total = sum(body["sentiment_distribution"].values())
    assert total == 27


def test_export_csv_has_header_plus_4_users(client, upload_id):
    resp = client.get("/export/csv", params={"upload_id": upload_id})
    assert resp.status_code == 200
    lines = resp.text.strip().splitlines()
    assert len(lines) == 5  # header + 4 users
    assert lines[0].startswith("user,messages,share_pct")
    users = {line.split(",")[0] for line in lines[1:]}
    assert users == {"User_01", "User_02", "User_03", "User_04"}


def test_unknown_upload_id_returns_404(client):
    for endpoint in ["/stats/overview", "/stats/words", "/export/csv"]:
        resp = client.get(endpoint, params={"upload_id": "does-not-exist"})
        assert resp.status_code == 404, endpoint


def test_empty_upload_returns_400(client):
    resp = client.post(
        "/upload", files={"file": ("empty.txt", b"", "text/plain")}
    )
    assert resp.status_code == 400


def test_upload_with_no_dated_lines_returns_400(client):
    resp = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello world\njust plain text\n", "text/plain")},
    )
    assert resp.status_code == 400


def test_unsupported_file_type_returns_400(client):
    resp = client.post(
        "/upload",
        files={"file": ("chat.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 400


def test_no_message_text_appears_in_any_response_body(client, upload_id):
    bodies = []
    bodies.append(client.post(
        "/upload",
        files={"file": ("sample_chat.txt", SAMPLE_FILE.read_bytes(), "text/plain")},
    ).text)
    for endpoint in STATS_ENDPOINTS:
        bodies.append(
            client.get(endpoint, params={"upload_id": upload_id}).text
        )
    bodies.append(client.get("/export/csv", params={"upload_id": upload_id}).text)
    for forbidden in FORBIDDEN_STRINGS:
        for body in bodies:
            assert forbidden not in body, f"{forbidden!r} leaked into a response"


def test_top_words_does_not_contain_pm_stopword(client, upload_id):
    body = client.get("/stats/words", params={"upload_id": upload_id}).json()
    top_words = [row["word"] for row in body["top_words"]]
    assert "pm" not in top_words
    assert "am" not in top_words
    all_words = [row["word"] for row in body["word_frequency"]]
    assert "pm" not in all_words


def test_security_headers_are_present(client):
    resp = client.get("/health")
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'none'" in resp.headers["content-security-policy"]


def test_delete_upload_removes_access(client):
    data = SAMPLE_FILE.read_bytes()
    resp = client.post(
        "/upload", files={"file": ("sample_chat.txt", data, "text/plain")}
    )
    assert resp.status_code == 200, resp.text
    new_upload_id = resp.json()["upload_id"]
    delete_resp = client.delete(f"/upload/{new_upload_id}")
    assert delete_resp.status_code == 200, delete_resp.text
    assert delete_resp.json() == {"deleted": True, "upload_id": new_upload_id}
    stats_resp = client.get(
        "/stats/overview", params={"upload_id": new_upload_id}
    )
    assert stats_resp.status_code == 404


def test_expired_upload_returns_404(client):
    data = SAMPLE_FILE.read_bytes()
    resp = client.post(
        "/upload", files={"file": ("sample_chat.txt", data, "text/plain")}
    )
    assert resp.status_code == 200, resp.text
    new_upload_id = resp.json()["upload_id"]
    STORE[new_upload_id]["created_at"] -= UPLOAD_TTL_SECONDS + 1
    stats_resp = client.get(
        "/stats/overview", params={"upload_id": new_upload_id}
    )
    assert stats_resp.status_code == 404
    assert new_upload_id not in STORE


def test_pinned_model_hashes_match_model_files():
    assert (
        api_main._sha256_file(api_main.SENTIMENT_MODEL_PATH)
        == api_main.SENTIMENT_MODEL_SHA256
    )
    assert (
        api_main._sha256_file(api_main.EMOTION_MODEL_PATH)
        == api_main.EMOTION_MODEL_SHA256
    )


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(api_main, "RATE_LIMIT_GENERAL_REQUESTS", 2)
    api_main._RATE_BUCKETS.clear()
    try:
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        resp = client.get("/health")
        assert resp.status_code == 429
        assert int(resp.headers["retry-after"]) >= 1
        assert resp.headers["cache-control"] == "no-store"
    finally:
        api_main._RATE_BUCKETS.clear()


def test_oversized_upload_content_length_returns_413(client, monkeypatch):
    monkeypatch.setattr(api_main, "MAX_UPLOAD_CONTENT_LENGTH", 10)
    resp = client.post(
        "/upload",
        files={"file": ("sample_chat.txt", SAMPLE_FILE.read_bytes(), "text/plain")},
    )
    assert resp.status_code == 413
