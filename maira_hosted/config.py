"""Limits, errors, and environment-driven settings for the hosted service."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, fields


class MairaError(Exception):
    """An error whose code and message are safe to show to end users."""

    code = "error"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class InvalidRequest(MairaError):
    code = "invalid_request"


class RepoNotAccessible(MairaError):
    code = "repo_not_accessible"


class LimitExceeded(MairaError):
    code = "limit_exceeded"


class ScanTimeout(MairaError):
    code = "scan_timeout"


class UpstreamError(MairaError):
    code = "upstream_error"


class RateLimited(MairaError):
    code = "rate_limited"


class ArchiveRejected(MairaError):
    """The archive uses unsupported, unsafe, or oversized tar headers."""

    code = "archive_rejected"


class ResourceLimit(MairaError):
    """The isolated worker hit a hard CPU, memory, or wall-time limit."""

    code = "resource_limit"


class Cancelled(MairaError):
    code = "cancelled"


@dataclass(frozen=True)
class Limits:
    # GitHub-reported repository size (KiB) checked before download.
    max_repo_kib: int = 100_000
    # Compressed tarball bytes downloaded.
    max_download_bytes: int = 60 * 1024 * 1024
    # Sum of declared sizes of all regular files in the archive.
    max_extracted_bytes: int = 300 * 1024 * 1024
    # Regular files in the archive.
    max_files: int = 5_000
    # Any archive entries (files, dirs, links...).
    max_entries: int = 20_000
    # Files larger than this are listed as metadata only.
    max_file_bytes: int = 2 * 1024 * 1024
    # Total bytes of file contents retained in memory for parsing.
    max_retained_bytes: int = 40 * 1024 * 1024
    # Cooperative budget for fetch + extraction + analysis (checked between steps).
    max_scan_seconds: float = 90.0
    # Hard wall-clock limit for the whole job (scan + AI). The worker process is
    # killed when it is exceeded. Must be >= max_scan_seconds + ai_timeout_seconds.
    max_job_seconds: float = 150.0
    # Single AI provider request timeout (no retries).
    ai_timeout_seconds: float = 30.0
    # Hard per-worker-process limits (RLIMIT_AS in MiB, RLIMIT_CPU in seconds).
    worker_memory_mb: int = 1024
    worker_cpu_seconds: int = 120
    # Serialized report size.
    max_report_bytes: int = 512 * 1024
    max_csv_rows: int = 20_000
    max_json_leaves: int = 5_000
    max_json_depth: int = 12
    max_npz_members: int = 64
    max_npz_array_bytes: int = 8 * 1024 * 1024
    # Python/notebook sources larger than this are not given to ast.parse (whose
    # memory use is ~250x the source size); imports are found with a regex instead.
    max_python_parse_bytes: int = 256 * 1024
    # JSON documents larger than this are not parsed.
    max_json_bytes: int = 1024 * 1024
    # Largest pax / GNU long-name header accepted in the archive.
    max_tar_metadata_bytes: int = 64 * 1024
    http_timeout_seconds: float = 20.0

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Limits:
        env = os.environ if environ is None else environ
        kwargs: dict[str, float | int] = {}
        for f in fields(cls):
            raw = env.get("MAIRA_" + f.name.upper())
            if raw is None or raw == "":
                continue
            value: float | int = float(raw) if f.type in ("float", float) else int(raw)
            if value <= 0:
                raise ValueError(f"MAIRA_{f.name.upper()} must be positive")
            kwargs[f.name] = value
        limits = cls(**kwargs)  # type: ignore[arg-type]
        if limits.max_job_seconds < limits.max_scan_seconds + limits.ai_timeout_seconds:
            raise ValueError("MAIRA_MAX_JOB_SECONDS must be at least "
                             "MAIRA_MAX_SCAN_SECONDS + MAIRA_AI_TIMEOUT_SECONDS")
        return limits


class Deadline:
    """Cooperative wall-clock deadline checked at every stage of a job."""

    def __init__(self, seconds: float, clock=time.monotonic) -> None:
        self._clock = clock
        self._end = clock() + seconds
        self.seconds = seconds

    def remaining(self) -> float:
        return self._end - self._clock()

    def check(self, stage: str) -> None:
        if self.remaining() <= 0:
            raise ScanTimeout(
                f"Scan exceeded the {self.seconds:g}s time limit during {stage}."
            )
