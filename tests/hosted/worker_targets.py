"""Importable task functions executed inside real isolated worker processes."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path


def ok(task, progress):
    progress("working")
    return {"echo": task.get("value"), "pid": os.getpid()}


def report_pid_then_sleep(task, progress):
    Path(task["pid_file"]).write_text(str(os.getpid()))
    progress("sleeping")
    time.sleep(600)
    return {}


def sleep_forever(task, progress):
    time.sleep(600)
    return {}


def allocate(task, progress):
    blob = bytearray(task["bytes"])  # exceeds RLIMIT_AS -> MemoryError
    return {"len": len(blob)}


def spin(task, progress):
    x = 0
    while True:  # exceeds RLIMIT_CPU -> SIGXCPU
        x += 1


def hard_crash(task, progress):
    os.kill(os.getpid(), signal.SIGKILL)


def env_keys(task, progress):
    return {"keys": sorted(os.environ)}


def write_big_file(task, progress):
    with open(task["path"], "wb") as fh:  # exceeds RLIMIT_FSIZE
        fh.write(b"\0" * task["bytes"])
    return {}


def real_scan(task, progress):
    """Full fetch + analysis pipeline under the worker's rlimits (fake GitHub)."""
    from maira_hosted.analyze import analyze_repository

    from .conftest import FakeGitHub

    return analyze_repository(
        "https://github.com/owner/repo", None,
        http=FakeGitHub(tar_path=Path(task["tar"])), limits=task["limits"],
        provider=None, ai_consent=False, progress=progress, work_dir=task["work_dir"])


def spool_then_sleep(task, progress):
    """Write into the job's scratch directory, then hang until killed."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="spool-", dir=task["work_dir"]) as tmp:
        Path(tmp, "repo.tar.gz").write_bytes(b"\0" * 1024)
        progress("spooled")
        time.sleep(600)
    return {}
