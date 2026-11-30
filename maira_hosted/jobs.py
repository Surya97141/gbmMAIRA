"""In-memory job queue: bounded concurrency, cancellation, rate limits, retention caps.

Single-instance by design: jobs, rate limits and the AI quota live in this
process's memory. Running several replicas multiplies every limit and makes
job ids unroutable; for that, move this state to Redis or a database plus a
worker queue.

Each job's ``runner`` normally executes the scan in an isolated worker process
(see ``worker.py``); the threads here only supervise.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .config import Cancelled, InvalidRequest, MairaError, RateLimited
from .url_validation import parse_repo_url, validate_ref

log = logging.getLogger("maira_hosted.jobs")

Progress = Callable[[str], None]
# runner(task, progress, cancel_event) -> report
Runner = Callable[[dict[str, Any], Progress, threading.Event], dict[str, Any]]

ACTIVE = ("queued", "running")


@dataclass
class Job:
    id: str
    repo: str
    ref: str | None
    created: float
    status: str = "queued"  # queued | running | done | failed | cancelled
    stage: str = "queued"
    report: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    finished: float | None = None
    report_bytes: int = 0
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "status": self.status, "stage": self.stage,
                "repository": self.repo, "ref": self.ref,
                "report": self.report, "error": self.error}


def client_key(ip: str) -> str:
    """Rate-limit key for an IP: the address itself for IPv4, the /64 for IPv6
    (a single IPv6 client usually controls a whole /64)."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return "invalid"
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.IPv6Network((addr, 64), strict=False))
    return str(addr)


class SlidingWindowLimiter:
    """Per-key sliding-window limiter with bounded, self-expiring state.

    Keys whose newest event is older than the window are evicted (oldest first)
    on every call, so memory is proportional to clients active within one
    window and never exceeds ``max_keys``. When ``max_keys`` distinct clients
    are active, new clients are refused (fail closed) rather than evicting
    active ones, which would let a flood of addresses reset everyone's limit.
    """

    def __init__(self, max_events: int, window_seconds: float, max_keys: int = 50_000) -> None:
        self.max_events = max_events
        self.window = window_seconds
        self.max_keys = max_keys
        self._events: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._events)

    def _expire(self, now: float) -> None:
        while self._events:
            key, q = next(iter(self._events.items()))
            if q and now - q[-1] <= self.window:
                break
            self._events.popitem(last=False)

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._expire(now)
            q = self._events.get(key)
            if q is None:
                if len(self._events) >= self.max_keys:
                    return False
                q = deque()
                self._events[key] = q
            else:
                self._events.move_to_end(key)
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.max_events:
                return False
            q.append(now)
            return True


@dataclass
class JobManager:
    runner: Runner
    max_workers: int = 2
    max_pending: int = 20
    ttl_seconds: float = 3600.0
    # Finished jobs kept for polling: count and total serialized report bytes.
    max_finished_jobs: int = 200
    max_retained_report_bytes: int = 64 * 1024 * 1024
    limiter: SlidingWindowLimiter = field(
        default_factory=lambda: SlidingWindowLimiter(5, 3600.0))

    def __post_init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers,
                                        thread_name_prefix="maira-job")

    # ── retention ─────────────────────────────────────────────────────
    def _prune(self) -> None:
        now = time.monotonic()
        for jid in [j.id for j in self._jobs.values()
                    if j.finished is not None and now - j.finished > self.ttl_seconds]:
            self._jobs.pop(jid, None)
        finished = sorted((j for j in self._jobs.values() if j.finished is not None),
                          key=lambda j: j.finished or 0.0)
        total = sum(j.report_bytes for j in finished)
        while finished and (len(finished) > self.max_finished_jobs
                            or total > self.max_retained_report_bytes):
            old = finished.pop(0)
            total -= old.report_bytes
            self._jobs.pop(old.id, None)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"jobs": len(self._jobs),
                    "active": sum(1 for j in self._jobs.values() if j.status in ACTIVE),
                    "report_bytes": sum(j.report_bytes for j in self._jobs.values())}

    # ── API ───────────────────────────────────────────────────────────
    def submit(self, url: str, ref: str | None, ai_consent: bool, client: str) -> Job:
        repo = parse_repo_url(url)  # validate before consuming quota
        safe_ref = validate_ref(ref)
        with self._lock:
            if self._closed:
                raise RateLimited("The service is shutting down; please try again shortly.")
            self._prune()
            pending = sum(1 for j in self._jobs.values() if j.status in ACTIVE)
            if pending >= self.max_pending:
                raise RateLimited("The service is busy; please try again shortly.")
            if not self.limiter.allow(client):
                raise RateLimited("Too many analyses from this client; please try again later.")
            job = Job(id=uuid.uuid4().hex, repo=repo.canonical_url, ref=safe_ref,
                      created=time.monotonic())
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, ai_consent)
        log.info("job queued id=%s repo=%s", job.id, job.repo)
        return job

    def get(self, job_id: str) -> Job | None:
        if not isinstance(job_id, str) or len(job_id) != 32:
            return None
        with self._lock:
            self._prune()
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        with self._lock:
            if job.status == "queued":
                self._finish(job, "cancelled", error={"code": Cancelled.code,
                                                      "message": "The analysis was cancelled."})
            elif job.status == "running":
                job.cancel.set()  # the supervisor kills the worker process
        return job

    def _finish(self, job: Job, status: str, report: dict[str, Any] | None = None,
                error: dict[str, str] | None = None) -> None:
        job.status, job.stage = status, status
        job.report, job.error = report, error
        job.report_bytes = len(json.dumps(report).encode()) if report is not None else 0
        job.finished = time.monotonic()

    def _run(self, job: Job, ai_consent: bool) -> None:
        with self._lock:
            if job.status != "queued":
                return  # cancelled while queued
            job.status = "running"
        started = time.monotonic()

        def progress(stage: str) -> None:
            if job.status == "running":
                job.stage = stage

        status, report, error = "failed", None, None
        try:
            if job.cancel.is_set():
                raise Cancelled("The analysis was cancelled.")
            report = self.runner({"url": job.repo, "ref": job.ref, "ai_consent": ai_consent},
                                 progress, job.cancel)
            status = "done"
        except Cancelled as exc:
            status, error = "cancelled", {"code": exc.code, "message": exc.message}
        except MairaError as exc:
            error = {"code": exc.code, "message": exc.message}
            log.info("job failed id=%s code=%s exc=%s", job.id, exc.code,
                     getattr(exc, "exc_class", None) or type(exc).__name__)
        except Exception as exc:  # noqa: BLE001
            error = {"code": "internal_error",
                     "message": "Analysis failed unexpectedly. No partial report is shown."}
            # Class name only: exception messages may contain repository content.
            log.error("job crashed id=%s exc=%s", job.id, type(exc).__name__)
        finally:
            with self._lock:
                self._finish(job, status, report, error)
                self._prune()
            log.info("job finished id=%s status=%s seconds=%.1f", job.id, job.status,
                     time.monotonic() - started)

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting jobs, cancel queued ones and kill running workers."""
        with self._lock:
            self._closed = True
            jobs = list(self._jobs.values())
        for job in jobs:
            with self._lock:
                if job.status == "queued":
                    self._finish(job, "cancelled", error={
                        "code": Cancelled.code, "message": "The service shut down."})
            job.cancel.set()
        self._pool.shutdown(wait=wait, cancel_futures=True)


__all__ = ["Job", "JobManager", "SlidingWindowLimiter", "InvalidRequest", "client_key"]
