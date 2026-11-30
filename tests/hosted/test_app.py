import time

import pytest
from fastapi.testclient import TestClient

from maira_hosted.app import create_app
from maira_hosted.config import RepoNotAccessible
from maira_hosted.jobs import JobManager, SlidingWindowLimiter


def _wait(client, job_id, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _client(runner, per_hour=5, env=None):
    mgr = JobManager(runner=runner, max_workers=1,
                     limiter=SlidingWindowLimiter(per_hour, 3600))
    return TestClient(create_app(manager=mgr, environ=env or {}))


def test_config_reports_ai_unavailable_without_key():
    c = _client(lambda *a: {})
    body = c.get("/api/config").json()
    assert body["ai_available"] is False and body["ai_provider"] is None


def test_config_never_exposes_key(monkeypatch):
    from maira_hosted import ai as ai_mod
    monkeypatch.setattr(ai_mod, "_sdk_installed", lambda name: True)
    c = _client(lambda *a: {}, env={"MAIRA_AI_PROVIDER": "groq", "GROQ_API_KEY": "gsk_secretvalue123"})
    r = c.get("/api/config")
    assert r.json()["ai_available"] is True
    assert "gsk_secret" not in r.text


def test_security_headers_and_index():
    c = _client(lambda *a: {})
    r = c.get("/")
    assert r.status_code == 200 and "AI" in r.text
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("url", ["https://evil.com/a/b", "https://u:p@github.com/a/b",
                                 "http://localhost:8080/a/b"])
def test_invalid_url_rejected_before_queueing(url):
    calls = []
    c = _client(lambda *a: calls.append(a) or {})
    r = c.post("/api/jobs", json={"url": url})
    assert r.status_code == 400 and calls == []


def test_unsafe_ref_rejected():
    c = _client(lambda *a: {})
    r = c.post("/api/jobs", json={"url": "https://github.com/a/b", "ref": "../../x"})
    assert r.status_code == 400


def test_rate_limit():
    c = _client(lambda *a: {"ok": True}, per_hour=2)
    codes = [c.post("/api/jobs", json={"url": "https://github.com/a/b"}).status_code
             for _ in range(3)]
    assert codes == [202, 202, 429]


def test_successful_job_flow():
    def runner(task, progress, cancel):
        progress("extracting evidence")
        return {"repository": task["url"], "consent": task["ai_consent"]}

    c = _client(runner)
    r = c.post("/api/jobs", json={"url": "https://github.com/a/b", "ai_consent": True})
    body = _wait(c, r.json()["id"])
    assert body["status"] == "done"
    assert body["report"] == {"repository": "https://github.com/a/b", "consent": True}


def test_known_failure_reported_safely():
    def runner(*a):
        raise RepoNotAccessible("Repository not found or not public.")

    c = _client(runner)
    body = _wait(c, c.post("/api/jobs", json={"url": "https://github.com/a/b"}).json()["id"])
    assert body["status"] == "failed"
    assert body["error"]["code"] == "repo_not_accessible"
    assert body["report"] is None


def test_unexpected_failure_hides_details(caplog):
    def runner(*a):
        raise RuntimeError("contents of secret.py: password=hunter2hunter2")

    c = _client(runner)
    body = _wait(c, c.post("/api/jobs", json={"url": "https://github.com/a/b"}).json()["id"])
    assert body["error"]["code"] == "internal_error"
    assert "hunter2" not in str(body) and "hunter2" not in caplog.text


def test_unknown_job_404():
    c = _client(lambda *a: {})
    assert c.get("/api/jobs/" + "0" * 32).status_code == 404
    assert c.get("/api/jobs/../../etc").status_code == 404


def test_oversized_body_rejected():
    c = _client(lambda *a: {})
    r = c.post("/api/jobs", json={"url": "https://github.com/a/" + "b" * 500})
    assert r.status_code == 422
