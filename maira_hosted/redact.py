"""Secret redaction for extracted repository content and log records."""

from __future__ import annotations

import logging
import re

REDACTED = "[REDACTED]"

_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                       # AWS access key id
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),  # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{10,}"),              # Anthropic
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),                  # OpenAI-style
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),                  # Groq
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),                # Google API key
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),          # Slack
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),                   # Hugging Face
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),  # JWT
    re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@"),  # creds in URLs
    re.compile(
        r"(?i)\b(api[_-]?key|secret|token|password|passwd|access[_-]?key)"
        r"(\s*[:=]\s*)['\"]?[^\s'\"]{8,}"
    ),
]


def redact(text: str) -> str:
    if not text:
        return text
    out = text
    for i, pat in enumerate(_PATTERNS):
        if i == len(_PATTERNS) - 1:
            out = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", out)
        else:
            out = pat.sub(REDACTED, out)
    return out


def safe_text(value: object, max_len: int = 120) -> str:
    """Redact and truncate a repository-derived string for inclusion in a report."""
    s = redact(str(value))
    s = "".join(ch if ch.isprintable() else " " for ch in s)
    if len(s) > max_len:
        s = s[: max_len - 1] + "…"
    return s


class RedactingFilter(logging.Filter):
    """Defense in depth: redact anything secret-looking from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - never break logging
            return True
        record.msg = redact(msg)
        record.args = None
        return True
