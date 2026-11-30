"""FastAPI application: static UI + JSON job API.

Run locally:
    uvicorn maira_hosted.app:create_app --factory --no-proxy-headers \
        --host 127.0.0.1 --port 8000

Client IPs: uvicorn's own proxy-header handling must stay off
(``--no-proxy-headers``). This app reads ``X-Forwarded-For`` only when the TCP
peer is inside ``MAIRA_TRUSTED_PROXIES``; otherwise the socket peer address is
the client. See docs/HOSTED.md.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from .ai import PAYLOAD_DISCLOSURE, PAYLOAD_NOT_SENT, DailyQuota, ai_status, provider_from_env
from .config import InvalidRequest, Limits, MairaError, RateLimited
from .jobs import JobManager, SlidingWindowLimiter, client_key
from .redact import RedactingFilter
from .worker import IsolatedRunner, isolation_supported

log = logging.getLogger("maira_hosted.app")

STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY_BYTES = 2048
_IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
                               "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
                               "base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}


class JobRequest(BaseModel):
    model_config = {"extra": "forbid"}

    url: str = Field(max_length=200)
    ref: str | None = Field(default=None, max_length=100)
    ai_consent: bool = False


def _configure_logging() -> None:
    root = logging.getLogger()
    for h in root.handlers or []:
        h.addFilter(RedactingFilter())
    logging.getLogger("maira_hosted").addFilter(RedactingFilter())
    # httpx logs full request URLs at INFO; keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def parse_trusted_proxies(raw: str | None) -> list[_IPNetwork]:
    """Parse MAIRA_TRUSTED_PROXIES (comma-separated IPs/CIDRs).

    Overly broad ranges (wider than /8 for IPv4 or /32 for IPv6, including
    0.0.0.0/0 and ``*``) are refused: trusting them would let any client
    choose its own rate-limit identity via X-Forwarded-For.
    """
    nets: list[_IPNetwork] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        if part == "*":
            raise ValueError("MAIRA_TRUSTED_PROXIES must list proxy addresses, not '*'")
        net = ipaddress.ip_network(part, strict=False)
        if net.prefixlen < (8 if net.version == 4 else 32):
            raise ValueError(f"MAIRA_TRUSTED_PROXIES range {part} is too broad to trust")
        nets.append(net)
    return nets


def resolve_client_ip(peer: str | None, forwarded_for: str | None,
                      trusted: list[_IPNetwork]) -> str:
    """Return the client IP, honouring X-Forwarded-For only from trusted proxies.

    The header is read right-to-left (nearest hop first); trusted proxy hops
    are skipped and the first untrusted address is the client. Any malformed
    entry stops the walk and the last trusted hop's view is used instead, so a
    client can never inject an arbitrary identity.
    """
    def is_trusted(ip: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return False
        return any(addr in n for n in trusted)

    if not peer:
        return "unknown"
    if not trusted or not forwarded_for or not is_trusted(peer):
        return peer
    client = peer
    for hop in reversed([h.strip() for h in forwarded_for.split(",")[-20:]]):
        try:
            ipaddress.ip_address(hop)
        except ValueError:
            break
        client = hop
        if not is_trusted(hop):
            break
    return client


def _error(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status)


def create_app(manager: JobManager | None = None, environ: dict[str, str] | None = None,
               isolation: tuple[bool, str] | None = None) -> FastAPI:
    env = dict(os.environ if environ is None else environ)
    _configure_logging()
    limits = Limits.from_env(env)
    provider = provider_from_env(env)
    ai_ok, ai_reason = ai_status(env)
    if env.get("MAIRA_AI_PROVIDER") and not ai_ok:
        log.warning("AI configured but unavailable: %s", ai_reason)
    quota = DailyQuota(int(env.get("MAIRA_AI_DAILY_LIMIT", "200")))
    work_dir = env.get("MAIRA_WORK_DIR") or tempfile.gettempdir()
    trusted = parse_trusted_proxies(env.get("MAIRA_TRUSTED_PROXIES"))
    request_limiter = SlidingWindowLimiter(
        int(env.get("MAIRA_REQUESTS_PER_CLIENT_PER_MINUTE", "120")), 60.0)

    scanning_ok, scanning_reason = (True, "") if manager is not None else (
        isolation or isolation_supported())
    if manager is None:
        isolated = IsolatedRunner(limits=limits)
        quota_lock = threading.Lock()

        def runner(task: dict[str, Any], progress, cancel: threading.Event) -> dict[str, Any]:
            granted = False
            if provider is not None and task["ai_consent"]:
                with quota_lock:
                    granted = quota.try_acquire()
            return isolated.run({**task, "limits": limits, "work_dir": work_dir,
                                 "ai_quota_granted": granted}, progress, cancel)

        manager = JobManager(
            runner=runner,
            max_workers=int(env.get("MAIRA_MAX_CONCURRENT_JOBS", "2")),
            max_pending=int(env.get("MAIRA_MAX_PENDING_JOBS", "20")),
            max_finished_jobs=int(env.get("MAIRA_MAX_FINISHED_JOBS", "200")),
            max_retained_report_bytes=int(env.get("MAIRA_MAX_RETAINED_REPORT_BYTES",
                                                  str(64 * 1024 * 1024))),
            limiter=SlidingWindowLimiter(int(env.get("MAIRA_JOBS_PER_CLIENT_PER_HOUR", "5")),
                                         3600.0),
        )
        if not scanning_ok:
            log.warning("hosted scanning disabled: %s", scanning_reason)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        manager.shutdown(wait=True)

    app = FastAPI(title="MAIRA hosted", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.manager = manager
    app.state.request_limiter = request_limiter

    @app.middleware("http")
    async def client_and_headers(request: Request, call_next):
        peer = request.client.host if request.client else None
        ip = resolve_client_ip(peer, request.headers.get("x-forwarded-for"), trusted)
        request.state.client_key = client_key(ip) if ip != "unknown" else "unknown"
        if request.url.path != "/healthz" and not request_limiter.allow(request.state.client_key):
            resp = _error("rate_limited", "Too many requests; please slow down.", 429)
            resp.headers["Retry-After"] = "30"
        else:
            resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        return resp

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {
            "scanning_available": scanning_ok,
            "scanning_unavailable_reason": None if scanning_ok else
            "Hosted scanning is disabled on this server: " + scanning_reason + ".",
            "ai_available": provider is not None,
            "ai_provider": provider.name if provider else None,
            "ai_model": provider.model if provider else None,
            "ai_data_sent": list(PAYLOAD_DISCLOSURE.values()) if provider else [],
            "ai_data_not_sent": PAYLOAD_NOT_SENT,
            "limits": {"max_files": limits.max_files,
                       "max_download_mb": limits.max_download_bytes // (1024 * 1024),
                       "max_job_seconds": limits.max_job_seconds},
        }

    @app.post("/api/jobs", status_code=202)
    async def create_job(request: Request) -> JSONResponse:
        if not scanning_ok:
            return _error("scanning_disabled",
                          "Hosted scanning is disabled on this server.", 503)
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return _error("unsupported_media_type", "Send application/json.", 415)
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
            return _error("body_too_large", "Request body too large.", 413)
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                return _error("body_too_large", "Request body too large.", 413)
        try:
            req = JobRequest.model_validate(json.loads(bytes(body) or b"null"))
        except (ValueError, ValidationError):
            return _error("invalid_request", "Expected {url, ref?, ai_consent?}.", 422)
        try:
            job = manager.submit(req.url, req.ref, req.ai_consent, request.state.client_key)
        except RateLimited as exc:
            return _error(exc.code, exc.message, 429)
        except (InvalidRequest, MairaError) as exc:
            return _error(exc.code, exc.message, 400)
        return JSONResponse({"id": job.id, "status": job.status}, 202)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> JSONResponse:
        job = manager.get(job_id)
        if job is None:
            return _error("not_found", "Job not found.", 404)
        return JSONResponse(job.public())

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str) -> JSONResponse:
        job = manager.cancel(job_id)
        if job is None:
            return _error("not_found", "Job not found.", 404)
        return JSONResponse({"id": job.id, "status": job.status}, 202)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
