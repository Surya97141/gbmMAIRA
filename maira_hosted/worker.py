"""Run each scan in its own short-lived, resource-limited OS process.

The web process never parses repository data. For every job it spawns a fresh
interpreter (``multiprocessing`` "spawn" context, so no state or threads are
inherited) that:

* applies hard kernel limits before importing any parser:
  ``RLIMIT_AS`` (address space), ``RLIMIT_CPU`` (CPU seconds, SIGXCPU/SIGKILL),
  ``RLIMIT_FSIZE`` (largest file it may write: the tarball cap), ``RLIMIT_CORE=0``
  and ``RLIMIT_NOFILE``;
* runs fetch + analysis (+ optional AI) and sends progress and the final result
  back over a pipe.

The supervising thread in the web process enforces a hard wall-clock limit and
cancellation by killing the process (SIGKILL). Concurrency is bounded by the
number of supervising threads. If the platform cannot apply these limits
(non-Linux, or ``resource`` unavailable), hosted scanning reports itself
disabled instead of running unisolated.

Nothing here makes scanning safe to *execute* repository code; MAIRA never
executes it. The isolation bounds the cost of parsing hostile data.
"""

from __future__ import annotations

import errno
import importlib
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import Cancelled, Limits, MairaError, ResourceLimit

TaskTarget = str  # "package.module:function"
Progress = Callable[[str], None]

# Environment variables the worker may see. Everything else (including unrelated
# secrets in the web process environment) is dropped before the child starts.
_CHILD_ENV_ALLOW = (
    "PATH", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "MAIRA_GITHUB_TOKEN", "MAIRA_AI_PROVIDER", "MAIRA_AI_MODEL",
    "ANTHROPIC_API_KEY", "GROQ_API_KEY",
)


def isolation_supported() -> tuple[bool, str]:
    """Whether hard per-process limits can be enforced on this platform."""
    if not sys.platform.startswith("linux"):
        return False, "hard per-scan resource limits require Linux"
    try:
        import resource  # noqa: F401
    except ImportError:
        return False, "the resource module is unavailable"
    return True, ""


def _apply_rlimits(limits: Limits) -> None:
    import resource

    def cap(which: int, value: int) -> None:
        soft, hard = resource.getrlimit(which)
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(which, (value, value))

    cap(resource.RLIMIT_AS, limits.worker_memory_mb * 1024 * 1024)
    # Soft limit sends SIGXCPU; hard limit (+1 s) sends SIGKILL.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cpu = int(limits.worker_cpu_seconds)
    resource.setrlimit(resource.RLIMIT_CPU,
                       (cpu, cpu + 1 if hard == resource.RLIM_INFINITY else min(cpu + 1, hard)))
    cap(resource.RLIMIT_FSIZE, limits.max_download_bytes + 1024 * 1024)
    cap(resource.RLIMIT_CORE, 0)
    cap(resource.RLIMIT_NOFILE, 64)


def _resolve(target: TaskTarget) -> Callable[..., dict[str, Any]]:
    mod_name, _, fn = target.partition(":")
    return getattr(importlib.import_module(mod_name), fn)  # type: ignore[no-any-return]


def _child_main(conn: Any, target: TaskTarget, task: dict[str, Any], limits: Limits,
                env: dict[str, str]) -> None:
    """Entry point of the worker process."""
    # Least privilege: keep only the variables the scan needs.
    os.environ.clear()
    os.environ.update(env)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"  # keep native thread pools (and their memory) small
    try:
        _apply_rlimits(limits)
    except (OSError, ValueError):
        conn.send(("error", {"code": "isolation_unavailable",
                             "message": "Scan isolation could not be applied."}))
        return
    try:
        fn = _resolve(target)
        result = fn(task, lambda stage: conn.send(("progress", stage)))
        conn.send(("result", result))
    except MairaError as exc:
        conn.send(("error", {"code": exc.code, "message": exc.message}))
    except MemoryError:
        conn.send(("error", {"code": ResourceLimit.code,
                             "message": "The scan exceeded its memory limit."}))
    except OSError as exc:
        if exc.errno == errno.EFBIG:  # RLIMIT_FSIZE (SIGXFSZ is ignored by Python)
            conn.send(("error", {"code": ResourceLimit.code,
                                 "message": "The scan exceeded its disk-write limit."}))
        else:
            conn.send(("error", {"code": "internal_error",
                                 "message": "Analysis failed unexpectedly.",
                                 "exc_class": type(exc).__name__}))
    except BaseException as exc:  # noqa: BLE001
        # Class name only: messages may contain repository content.
        conn.send(("error", {"code": "internal_error",
                             "message": "Analysis failed unexpectedly.",
                             "exc_class": type(exc).__name__}))
    finally:
        conn.close()


def _child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k in _CHILD_ENV_ALLOW}


@dataclass
class IsolatedRunner:
    """Runs ``target(task, progress)`` in a fresh, resource-limited process."""

    limits: Limits
    target: TaskTarget = "maira_hosted.worker:scan_task"
    poll_seconds: float = 0.1

    def run(self, task: dict[str, Any], progress: Progress,
            cancel: threading.Event) -> dict[str, Any]:
        # A killed worker (cancel, wall-time, CPU or memory limit) never runs its own
        # cleanup, so the supervisor owns a per-job scratch directory and always
        # removes it once the worker process is gone.
        job_dir = None
        if task.get("work_dir"):
            job_dir = tempfile.mkdtemp(prefix="maira-job-", dir=task["work_dir"])
            task = {**task, "work_dir": job_dir}
        try:
            return self._run_process(task, progress, cancel)
        finally:
            if job_dir is not None:
                shutil.rmtree(job_dir, ignore_errors=True)

    def _run_process(self, task: dict[str, Any], progress: Progress,
                     cancel: threading.Event) -> dict[str, Any]:
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_child_main, name="maira-scan",
                           args=(child_conn, self.target, task, self.limits, _child_env()),
                           daemon=True)
        proc.start()
        child_conn.close()
        deadline = time.monotonic() + self.limits.max_job_seconds
        try:
            while True:
                if cancel.is_set():
                    raise Cancelled("The analysis was cancelled.")
                if time.monotonic() > deadline:
                    raise ResourceLimit(
                        f"The scan exceeded the {self.limits.max_job_seconds:g}s hard time "
                        "limit and was stopped.")
                if parent_conn.poll(self.poll_seconds):
                    try:
                        kind, payload = parent_conn.recv()
                    except (EOFError, OSError):
                        break  # child exited without a result (killed)
                    if kind == "progress":
                        progress(str(payload)[:80])
                    elif kind == "result":
                        return payload  # type: ignore[no-any-return]
                    else:
                        raise _error_from_child(payload)
                elif not proc.is_alive() and not parent_conn.poll():
                    break
            proc.join(1)
            raise _error_for_exit(proc.exitcode)
        finally:
            parent_conn.close()
            if proc.is_alive():
                proc.kill()
            proc.join(5)
            proc.close()


def _error_classes() -> dict[str, type[MairaError]]:
    out: dict[str, type[MairaError]] = {}
    stack: list[type[MairaError]] = [MairaError]
    while stack:
        cls = stack.pop()
        out.setdefault(cls.code, cls)
        stack.extend(cls.__subclasses__())
    return out


def _error_from_child(payload: dict[str, str]) -> MairaError:
    code = str(payload.get("code", "error"))
    cls = _error_classes().get(code, MairaError)
    err = cls(str(payload.get("message", "Analysis failed."))[:300], code)
    err.exc_class = payload.get("exc_class")  # type: ignore[attr-defined]
    return err


def _error_for_exit(exitcode: int | None) -> MairaError:
    import signal

    if exitcode in (-signal.SIGKILL, -signal.SIGXCPU):
        return ResourceLimit("The scan exceeded its CPU or memory limit and was stopped.")
    return ResourceLimit("The scan worker stopped unexpectedly and was discarded.")


# Default task, executed inside the worker process.

def scan_task(task: dict[str, Any], progress: Progress) -> dict[str, Any]:
    from .ai import provider_from_env
    from .analyze import analyze_repository
    from .fetcher import HttpxClient

    limits: Limits = task["limits"]
    return analyze_repository(
        task["url"], task["ref"], http=HttpxClient(), limits=limits,
        provider=provider_from_env(), ai_consent=task["ai_consent"],
        ai_quota_granted=task["ai_quota_granted"],
        progress=progress, work_dir=task["work_dir"],
    )
