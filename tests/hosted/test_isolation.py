"""Finding 1: scans run in isolated, cancellable worker processes with hard
CPU, memory, file-size and wall-time limits, and bounded concurrency."""

from __future__ import annotations

import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from maira_hosted.app import create_app
from maira_hosted.config import Cancelled, Limits, ResourceLimit
from maira_hosted.jobs import JobManager, SlidingWindowLimiter
from maira_hosted.worker import IsolatedRunner, isolation_supported

from .conftest import SUPERVISED_REPO, make_tar

pytestmark = pytest.mark.skipif(not isolation_supported()[0], reason="requires Linux rlimits")

T = "tests.hosted.worker_targets:"


def _runner(target, **limit_kw):
    kw = {"max_job_seconds": 30.0, "worker_memory_mb": 1024, "worker_cpu_seconds": 20}
    kw.update(limit_kw)
    return IsolatedRunner(limits=Limits(**kw), target=T + target)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still "exists"; check its state.
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_result_and_progress_cross_process_boundary():
    stages = []
    out = _runner("ok").run({"value": 7}, stages.append, threading.Event())
    assert out["echo"] == 7 and out["pid"] != os.getpid()
    assert stages == ["working"]


def test_memory_limit_is_a_bounded_error():
    with pytest.raises(ResourceLimit):
        _runner("allocate", worker_memory_mb=512).run(
            {"bytes": 2 * 1024**3}, lambda s: None, threading.Event())


def test_cpu_limit_kills_worker():
    start = time.monotonic()
    with pytest.raises(ResourceLimit):
        _runner("spin", worker_cpu_seconds=1).run({}, lambda s: None, threading.Event())
    assert time.monotonic() - start < 15


def test_wall_time_limit_kills_worker():
    start = time.monotonic()
    with pytest.raises(ResourceLimit, match="hard time limit"):
        _runner("sleep_forever", max_job_seconds=1.0).run({}, lambda s: None, threading.Event())
    assert time.monotonic() - start < 8


def test_file_size_limit(tmp_path):
    with pytest.raises(ResourceLimit):
        _runner("write_big_file", max_download_bytes=1024).run(
            {"path": str(tmp_path / "big"), "bytes": 8 * 1024 * 1024},
            lambda s: None, threading.Event())


def test_cancel_kills_worker_process(tmp_path):
    pid_file = tmp_path / "pid"
    cancel = threading.Event()

    def progress(stage):
        if stage == "sleeping":
            cancel.set()

    with pytest.raises(Cancelled):
        _runner("report_pid_then_sleep").run({"pid_file": str(pid_file)}, progress, cancel)
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(pid)


def _files_under(path):
    return [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs]


def test_killed_worker_leaves_no_scratch_files(tmp_path):
    """A SIGKILLed worker never runs its own cleanup; the supervisor removes the
    per-job scratch directory (and the spooled tarball) anyway."""
    cancel = threading.Event()

    def progress(stage):
        if stage == "spooled":
            assert _files_under(tmp_path)  # the file really was written
            cancel.set()

    with pytest.raises(Cancelled):
        _runner("spool_then_sleep").run({"work_dir": str(tmp_path)}, progress, cancel)
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(ResourceLimit):
        _runner("spool_then_sleep", max_job_seconds=3.0).run(
            {"work_dir": str(tmp_path)}, lambda s: None, threading.Event())
    assert list(tmp_path.iterdir()) == []


def test_crashed_worker_is_contained():
    with pytest.raises(ResourceLimit):
        _runner("hard_crash").run({}, lambda s: None, threading.Event())


def test_worker_environment_is_scrubbed(monkeypatch):
    monkeypatch.setenv("UNRELATED_SECRET", "x")
    monkeypatch.setenv("MAIRA_GITHUB_TOKEN", "tok")
    keys = _runner("env_keys").run({}, lambda s: None, threading.Event())["keys"]
    assert "UNRELATED_SECRET" not in keys and "MAIRA_GITHUB_TOKEN" in keys


def test_full_pipeline_runs_inside_limits(tmp_path):
    tar = make_tar(tmp_path / "r.tar.gz", SUPERVISED_REPO)
    limits = Limits(worker_memory_mb=1024, worker_cpu_seconds=30, max_job_seconds=60.0)
    rep = IsolatedRunner(limits=limits, target=T + "real_scan").run(
        {"tar": str(tar), "limits": limits, "work_dir": str(tmp_path)},
        lambda s: None, threading.Event())
    assert rep["project_type"]["label"] == "SUPERVISED_LEARNING"


def test_concurrency_bounded_and_manager_cancel(tmp_path):
    runner = _runner("sleep_forever")
    mgr = JobManager(runner=lambda task, progress, cancel: runner.run(task, progress, cancel),
                     max_workers=1, limiter=SlidingWindowLimiter(10, 3600))
    a = mgr.submit("https://github.com/a/b", None, False, "c")
    b = mgr.submit("https://github.com/a/c", None, False, "c")
    deadline = time.monotonic() + 10
    while a.status != "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert a.status == "running" and b.status == "queued"  # one worker at a time
    mgr.cancel(b.id)
    assert b.status == "cancelled"
    mgr.cancel(a.id)
    while a.status == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert a.status == "cancelled"
    mgr.shutdown()


def test_shutdown_kills_running_workers(tmp_path):
    runner = _runner("report_pid_then_sleep")
    mgr = JobManager(runner=lambda task, progress, cancel: runner.run(
        {**task, "pid_file": str(tmp_path / "pid")}, progress, cancel),
        max_workers=1, limiter=SlidingWindowLimiter(10, 3600))
    job = mgr.submit("https://github.com/a/b", None, False, "c")
    deadline = time.monotonic() + 10
    while not (tmp_path / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    pid = int((tmp_path / "pid").read_text())
    mgr.shutdown(wait=True)
    assert job.status == "cancelled" and not _alive(pid)


def test_scanning_disabled_without_isolation():
    c = TestClient(create_app(environ={}, isolation=(False, "hard per-scan resource limits "
                                                            "require Linux")))
    cfg = c.get("/api/config").json()
    assert cfg["scanning_available"] is False and "Linux" in cfg["scanning_unavailable_reason"]
    r = c.post("/api/jobs", json={"url": "https://github.com/a/b"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "scanning_disabled"
