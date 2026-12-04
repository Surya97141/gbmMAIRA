"""Finding 4: the Dockerfile, requirements and deployment guide match the code."""

from __future__ import annotations

import re
from dataclasses import fields
from pathlib import Path

from maira_hosted import ai
from maira_hosted.config import Limits

ROOT = Path(__file__).resolve().parents[2]
DOCS = (ROOT / "docs" / "HOSTED.md").read_text()
DOCKERFILE = (ROOT / "Dockerfile.hosted").read_text()


def test_every_limit_env_var_documented():
    missing = [f"MAIRA_{f.name.upper()}" for f in fields(Limits)
               if f"MAIRA_{f.name.upper()}" not in DOCS]
    assert missing == []


def test_every_env_var_read_by_the_app_documented():
    used = set()
    for mod in ("app.py", "ai.py", "fetcher.py", "worker.py"):
        used |= set(re.findall(r"\"(MAIRA_[A-Z_]+|[A-Z]+_API_KEY)\"",
                               (ROOT / "maira_hosted" / mod).read_text()))
    assert used and sorted(v for v in used if v not in DOCS) == []


def test_documented_timeouts_match_defaults():
    d = Limits()
    row = {m.group(1): m.group(2) for m in re.finditer(r"\| `(MAIRA_[A-Z_]+)` \| `?([^|`]+)`? \|", DOCS)}
    assert float(row["MAIRA_MAX_JOB_SECONDS"]) == d.max_job_seconds
    assert float(row["MAIRA_AI_TIMEOUT_SECONDS"]) == d.ai_timeout_seconds
    assert float(row["MAIRA_MAX_SCAN_SECONDS"]) == d.max_scan_seconds
    assert d.max_job_seconds >= d.max_scan_seconds + d.ai_timeout_seconds


def test_dockerfile_proxy_settings_match_app():
    cmd = DOCKERFILE[DOCKERFILE.index("CMD"):]
    assert '"--no-proxy-headers"' in cmd
    assert "--forwarded-allow-ips" not in cmd and '"--proxy-headers"' not in cmd


def test_dockerfile_installs_the_configured_ai_sdk():
    assert "ARG MAIRA_AI_SDK" in DOCKERFILE
    for _cls, key_var, _model, sdk in ai._PROVIDERS.values():
        req = ROOT / f"requirements-ai-{sdk}.txt"
        assert req.name in DOCKERFILE and key_var in DOCS
        pins = [ln for ln in req.read_text().splitlines() if ln and not ln.startswith("#")]
        assert pins == [pins[0]] and re.fullmatch(rf"{sdk}==\d+(\.\d+)+", pins[0])
    base = (ROOT / "requirements-hosted.txt").read_text()
    assert not re.search(r"(?m)^(anthropic|groq)\b", base)  # AI SDKs stay optional


def test_dockerignore_allowlists_exactly_what_the_image_copies():
    lines = [ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    assert lines[0] == "*"  # deny by default: env files and keys never enter the context
    allowed = {ln[1:].rstrip("/") for ln in lines if ln.startswith("!")}
    copied = set()
    for m in re.finditer(r"(?m)^COPY\s+(.+)$", DOCKERFILE):
        copied |= {p.rstrip("/") for p in m.group(1).split()[:-1]}
    assert copied == allowed


def test_dockerfile_healthcheck_uses_rate_limit_exempt_endpoint():
    hc = DOCKERFILE[DOCKERFILE.index("HEALTHCHECK"):DOCKERFILE.index("CMD [\"uvicorn\"")]
    assert "/healthz" in hc and "127.0.0.1:8000" in hc
    app_src = (ROOT / "maira_hosted" / "app.py").read_text()
    assert 'request.url.path != "/healthz"' in app_src
