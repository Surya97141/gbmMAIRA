"""Finding 3: bounded limiter state, request/poll throttling, body limits,
trusted-proxy client IPs only. Plus cancellation and result-retention caps."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from maira_hosted.app import create_app, parse_trusted_proxies, resolve_client_ip
from maira_hosted.jobs import JobManager, SlidingWindowLimiter, client_key

URL = "https://github.com/a/b"


# ── limiter state ─────────────────────────────────────────────────────

def test_limiter_expires_idle_keys():
    lim = SlidingWindowLimiter(5, 60.0)
    for i in range(12_001):
        lim.allow(f"10.0.{i // 256}.{i % 256}", now=0.0)
    assert len(lim) == 12_001
    assert lim.allow("1.1.1.1", now=61.0)
    assert len(lim) == 1


def test_limiter_max_keys_fails_closed_without_resetting_others():
    lim = SlidingWindowLimiter(1, 60.0, max_keys=3)
    for k in "abc":
        assert lim.allow(k, now=0.0)
    assert not lim.allow("d", now=1.0)  # table full of active clients
    assert not lim.allow("a", now=1.0)  # 'a' still limited, not evicted
    assert lim.allow("d", now=61.0)     # after the window, room again


def test_ipv6_grouped_by_64_and_mapped_ipv4():
    assert client_key("2001:db8:1:2:aaaa::1") == client_key("2001:db8:1:2:bbbb::9")
    assert client_key("2001:db8:1:3::1") != client_key("2001:db8:1:2::1")
    assert client_key("::ffff:203.0.113.7") == "203.0.113.7"
    assert client_key("not-an-ip") == "invalid"


# ── trusted proxies ───────────────────────────────────────────────────

@pytest.mark.parametrize("raw", ["*", "0.0.0.0/0", "::/0", "10.0.0.0/7", "2001::/16"])
def test_unsafe_proxy_config_refused(raw):
    with pytest.raises(ValueError):
        parse_trusted_proxies(raw)


def test_resolve_client_ip():
    trusted = parse_trusted_proxies("10.0.0.0/8, 192.0.2.1")
    # Untrusted peer: header ignored entirely.
    assert resolve_client_ip("203.0.113.5", "1.2.3.4", trusted) == "203.0.113.5"
    # Trusted proxy: rightmost untrusted hop is the client; spoofed left entries ignored.
    assert resolve_client_ip("10.1.1.1", "6.6.6.6, 198.51.100.7", trusted) == "198.51.100.7"
    # Chain of trusted proxies is skipped.
    assert resolve_client_ip("10.1.1.1", "198.51.100.7, 192.0.2.1, 10.2.2.2", trusted) \
        == "198.51.100.7"
    # Malformed hop stops the walk at the last valid view.
    assert resolve_client_ip("10.1.1.1", "evil, 198.51.100.7", trusted) == "198.51.100.7"
    assert resolve_client_ip("10.1.1.1", "198.51.100.7, garbage", trusted) == "10.1.1.1"
    # No proxies configured: never trust the header.
    assert resolve_client_ip("10.1.1.1", "1.2.3.4", []) == "10.1.1.1"


def _client(runner=None, env=None, peer=("203.0.113.9", 5000), **mgr_kw):
    mgr = JobManager(runner=runner or (lambda t, p, c: {"ok": True}), max_workers=1,
                     limiter=SlidingWindowLimiter(mgr_kw.pop("per_hour", 5), 3600), **mgr_kw)
    return TestClient(create_app(manager=mgr, environ=env or {}), client=peer)


def test_forwarded_header_ignored_without_trusted_proxy():
    c = _client(per_hour=1)
    assert c.post("/api/jobs", json={"url": URL},
                  headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 202
    # A different spoofed address does not get a fresh quota.
    assert c.post("/api/jobs", json={"url": URL},
                  headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_forwarded_header_used_behind_trusted_proxy():
    c = _client(per_hour=1, env={"MAIRA_TRUSTED_PROXIES": "10.0.0.0/8"}, peer=("10.0.0.2", 1))
    ok = [c.post("/api/jobs", json={"url": URL}, headers={"X-Forwarded-For": ip}).status_code
          for ip in ("198.51.100.1", "198.51.100.2", "198.51.100.1")]
    assert ok == [202, 202, 429]  # per real client, not per proxy


# ── request throttling and body limits ────────────────────────────────

def test_polling_throttled_but_healthz_exempt():
    c = _client(env={"MAIRA_REQUESTS_PER_CLIENT_PER_MINUTE": "3"})
    codes = [c.get("/api/jobs/" + "0" * 32).status_code for _ in range(4)]
    assert codes == [404, 404, 404, 429]
    assert c.get("/healthz").status_code == 200


def test_body_limits_and_content_type():
    c = _client()
    big = '{"url": "' + "a" * 5000 + '"}'
    assert c.post("/api/jobs", content=big,
                  headers={"Content-Type": "application/json"}).status_code == 413

    def chunks():
        yield b'{"url": "'
        for _ in range(10):
            yield b"a" * 1000

    r = c.post("/api/jobs", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert c.post("/api/jobs", content="url=x",
                  headers={"Content-Type": "application/x-www-form-urlencoded"}).status_code == 415
    assert c.post("/api/jobs", json={"url": URL, "extra": 1}).status_code == 422
    assert c.post("/api/jobs", content="{bad",
                  headers={"Content-Type": "application/json"}).status_code == 422


# ── cancellation and retention ────────────────────────────────────────

def test_cancel_endpoint_stops_running_job():
    started = threading.Event()

    def runner(task, progress, cancel):
        started.set()
        cancel.wait(5)
        from maira_hosted.config import Cancelled
        raise Cancelled("The analysis was cancelled.")

    c = _client(runner)
    jid = c.post("/api/jobs", json={"url": URL}).json()["id"]
    assert started.wait(5)
    assert c.delete(f"/api/jobs/{jid}").status_code == 202
    deadline = time.time() + 5
    while c.get(f"/api/jobs/{jid}").json()["status"] != "cancelled" and time.time() < deadline:
        time.sleep(0.02)
    assert c.get(f"/api/jobs/{jid}").json()["status"] == "cancelled"
    assert c.delete("/api/jobs/" + "f" * 32).status_code == 404


def _drain(mgr, jobs):
    deadline = time.time() + 5
    while any(j.finished is None for j in jobs) and time.time() < deadline:
        time.sleep(0.01)


def test_finished_jobs_capped_by_count():
    mgr = JobManager(runner=lambda t, p, c: {"r": 1}, max_workers=1, max_finished_jobs=3,
                     limiter=SlidingWindowLimiter(100, 3600))
    jobs = [mgr.submit(URL, None, False, "k") for _ in range(6)]
    _drain(mgr, jobs)
    assert mgr.stats()["jobs"] == 3
    assert mgr.get(jobs[0].id) is None and mgr.get(jobs[-1].id) is not None


def test_finished_jobs_capped_by_bytes():
    mgr = JobManager(runner=lambda t, p, c: {"blob": "x" * 10_000}, max_workers=1,
                     max_retained_report_bytes=25_000, limiter=SlidingWindowLimiter(100, 3600))
    jobs = [mgr.submit(URL, None, False, "k") for _ in range(5)]
    _drain(mgr, jobs)
    assert mgr.stats()["report_bytes"] <= 25_000
