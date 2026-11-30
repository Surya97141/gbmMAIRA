from __future__ import annotations

import io
import json
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

PREFIX = "owner-repo-0123abc/"
SHA = "0123456789abcdef0123456789abcdef01234567"


def make_tar(path: Path, entries: list[dict[str, Any]], prefix: str = PREFIX) -> Path:
    """Build a GitHub-style tar.gz. Entry keys: name, data, type, linkname, raw_name."""
    with tarfile.open(path, "w:gz") as tf:
        top = tarfile.TarInfo(prefix.rstrip("/"))
        top.type = tarfile.DIRTYPE
        tf.addfile(top)
        for e in entries:
            name = e.get("raw_name") or prefix + e["name"]
            ti = tarfile.TarInfo(name)
            kind = e.get("type", "file")
            if kind == "file":
                data = e.get("data", b"")
                if isinstance(data, str):
                    data = data.encode()
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
                continue
            ti.type = {"dir": tarfile.DIRTYPE, "sym": tarfile.SYMTYPE, "lnk": tarfile.LNKTYPE,
                       "chr": tarfile.CHRTYPE, "fifo": tarfile.FIFOTYPE}[kind]
            ti.linkname = e.get("linkname", "")
            tf.addfile(ti)
    return path


@dataclass
class FakeGitHub:
    tar_path: Path | None = None
    meta: dict[str, Any] = field(default_factory=lambda: {
        "private": False, "visibility": "public", "size": 10, "default_branch": "main"})
    meta_status: int = 200
    commit_status: int = 200
    sha: str = SHA
    download_error: Exception | None = None
    calls: list[str] = field(default_factory=list)

    def get_json(self, url: str, headers: dict[str, str], timeout: float):
        self.calls.append(url)
        assert url.startswith("https://api.github.com/repos/")
        if "/commits/" in url:
            return self.commit_status, {"sha": self.sha} if self.commit_status == 200 else {}
        return self.meta_status, self.meta if self.meta_status == 200 else {"message": "Not Found"}

    def download(self, url, headers, dest_path, max_bytes, deadline, timeout):
        self.calls.append(url)
        assert url.startswith("https://codeload.github.com/")
        if self.download_error:
            # Simulate a partially written file before failure.
            Path(dest_path).write_bytes(b"partial")
            raise self.download_error
        assert self.tar_path is not None
        size = self.tar_path.stat().st_size
        if size > max_bytes:
            from maira_hosted.config import LimitExceeded
            raise LimitExceeded("Repository archive exceeds the download size limit.")
        shutil.copy(self.tar_path, dest_path)
        return size


SUPERVISED_REPO = [
    {"name": "README.md", "data": "# Covertype\n\n## Reproduce\nrun `ml-track`\n"},
    {"name": "pyproject.toml", "data": '[project]\nname="x"\nrequires-python=">=3.12"\n'
                                       'dependencies=["scikit-learn==1.9.1","torch==2.9.1"]\n'},
    {"name": "src/lab/data.py", "data": (
        "from sklearn.model_selection import train_test_split\n"
        "def load(seed):\n"
        "    return train_test_split([1,2],[0,1], test_size=0.2, random_state=seed)\n")},
    {"name": "src/lab/tracking.py", "data": (
        "import torch\nfrom sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score, f1_score\n"
        "def evaluate(y, p):\n    return accuracy_score(y, p), f1_score(y, p, average='macro')\n")},
    {"name": "reports/runs.csv", "data": (
        "run_id,model,validation_accuracy,validation_macro_f1,duration_seconds\n"
        "a,logistic-regression,0.7158,0.5011,0.40\n"
        "b,mlp-2-small-adamw,0.7158,0.4107,0.65\n"
        "c,mlp-4-medium-sgd,0.4875,0.0912,0.70\n")},
    {"name": "reports/selection.json", "data": json.dumps({
        "selection_metric": "validation_macro_f1",
        "best_run": {"model": "logistic-regression", "validation_macro_f1": 0.5011},
        "test_metrics_selected_model_only": {"accuracy": 0.7108, "macro_f1": 0.5097},
        "environment": {"seed": 42, "dataset": "UCI Covertype (id=31)"}})},
    {"name": "reports/artifacts/mlp.pt", "data": b"\x80\x04not-really-a-model"},
    {"name": "reports/artifacts/lr.joblib", "data": b"\x80\x04not-loaded"},
]


@pytest.fixture
def supervised_tar(tmp_path: Path) -> Path:
    return make_tar(tmp_path / "sup.tar.gz", SUPERVISED_REPO)
