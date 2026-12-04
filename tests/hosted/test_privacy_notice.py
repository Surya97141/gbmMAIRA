"""The privacy notice in static/index.html makes claims that must stay true.

Each test pins one statement of the notice to the code that makes it true. If a
test fails, fix the code or change the notice (and docs/HOSTED.md) to match.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import fields
from pathlib import Path

from fastapi.testclient import TestClient

from maira_hosted.app import SECURITY_HEADERS, create_app
from maira_hosted.jobs import Job, JobManager, SlidingWindowLimiter

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "maira_hosted" / "static"
INDEX = (STATIC / "index.html").read_text()
NOTICE = INDEX[INDEX.index('id="privacy-h"'):INDEX.index("</section>", INDEX.index('id="privacy-h"'))]
DOCS = (ROOT / "docs" / "HOSTED.md").read_text()


def _text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html))


def _ok_runner(task, progress, cancel):
    return {"ok": True}


def _app(**env):
    manager = JobManager(runner=_ok_runner, max_workers=1)
    return create_app(manager=manager, environ={**env}), manager


def test_notice_present_and_marked_as_draft():
    text = _text(NOTICE)
    assert "Privacy and data handling" in INDEX
    assert "has not had legal review" in text
    assert "Privacy notice" in DOCS and "legal review" in DOCS


def test_finished_reports_expire_after_one_hour():
    # "A finished report can be opened for up to 1 hour after the analysis ends"
    assert "up to 1 hour after the analysis ends" in _text(NOTICE)
    assert JobManager(runner=_ok_runner).ttl_seconds == 3600.0
    app = create_app(environ={}, isolation=(False, "test"))
    assert app.state.manager.ttl_seconds == 3600.0  # the production manager uses the default
    app.state.manager.shutdown()

    mgr = JobManager(runner=_ok_runner, max_workers=1)
    job = mgr.submit("https://github.com/owner/repo", None, False, "1.2.3.4")
    for _ in range(100):
        if mgr.get(job.id).status == "done":
            break
        time.sleep(0.01)
    job.finished -= 3601  # pretend the analysis ended over an hour ago
    assert mgr.get(job.id) is None  # not retrievable, and dropped from memory
    assert mgr.stats()["jobs"] == 0
    mgr.shutdown()


def test_rate_limit_state_is_bounded_to_one_hour():
    # "discarded once you have not started an analysis for 1 hour"
    app = create_app(environ={}, isolation=(False, "test"))
    assert app.state.manager.limiter.window == 3600.0
    assert app.state.request_limiter.window <= 3600.0
    app.state.manager.shutdown()
    lim = SlidingWindowLimiter(5, 3600.0)
    lim.allow("1.2.3.4", now=0.0)
    lim.allow("5.6.7.8", now=3601.0)  # any later request triggers cleanup
    assert len(lim) == 1


def test_client_address_not_stored_with_job_or_logged(caplog):
    # "Your address is not stored with your report." / app logs carry no client IP
    names = {f.name for f in fields(Job)}
    assert not names & {"client", "client_key", "ip", "addr", "address"}
    app, mgr = _app()
    caplog.set_level(logging.DEBUG)
    with TestClient(app, client=("203.0.113.77", 5000)) as c:
        r = c.post("/api/jobs", json={"url": "https://github.com/owner/repo"})
        assert r.status_code == 202
        job_id = r.json()["id"]
        for _ in range(100):
            if c.get(f"/api/jobs/{job_id}").json()["status"] == "done":
                break
            time.sleep(0.01)
        assert "203.0.113.77" not in str(c.get(f"/api/jobs/{job_id}").json())
    assert all("203.0.113.77" not in r.getMessage() for r in caplog.records)


def test_no_cookies_and_only_same_origin_resources():
    # "No accounts, cookies, analytics or third-party scripts."
    app, _ = _app()
    with TestClient(app) as c:
        for path in ("/", "/api/config", "/static/app.js", "/static/style.css", "/healthz"):
            assert "set-cookie" not in c.get(path).headers
    assert "default-src 'self'" in SECURITY_HEADERS["Content-Security-Policy"]
    for tag in re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", INDEX):
        for url in re.findall(r'(?:src|href)="([^"]*)"', tag):
            assert url.startswith("/static/"), tag


def test_browser_side_data_stays_in_browser():
    # "Your workspace notes, and any workspace file you restore, stay in your browser."
    for js in STATIC.glob("*.js"):
        src = js.read_text()
        assert not re.search(r"localStorage|sessionStorage|document\.cookie|sendBeacon|"
                             r"XMLHttpRequest|WebSocket", src), js.name
        for target in re.findall(r"fetch\(\s*([`\"'][^`\"']*)", src):
            assert target[1:].startswith("/api/"), (js.name, target)
    assert "fetch(" not in (STATIC / "workspace.js").read_text()


def test_ai_off_by_default():
    # "nothing is sent unless AI is available on this server and you tick the consent box"
    app, _ = _app()
    with TestClient(app) as c:
        cfg = c.get("/api/config").json()
    assert cfg["ai_available"] is False and cfg["ai_data_sent"] == []
    dockerfile = (ROOT / "Dockerfile.hosted").read_text()
    assert 'ARG MAIRA_AI_SDK=""' in dockerfile
