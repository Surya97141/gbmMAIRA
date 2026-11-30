"""Legacy CLI (``maira/``) regression tests: NPZ files must never be unpickled.

Kept separate from ``tests/hosted``; the CLI uses ``sys.path`` imports, so the
module directories are added explicitly here.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

CLI_ROOT = Path(__file__).resolve().parents[2] / "maira"


EXECUTED: list[bool] = []


def mark_executed() -> None:
    """Called only if a pickled payload is deserialized (pickled by reference)."""
    EXECUTED.append(True)


class _Payload:
    def __reduce__(self):
        return (mark_executed, ())


def _malicious_npz(path: Path) -> Path:
    arr = np.empty(1, dtype=object)
    arr[0] = _Payload()
    np.savez(path, results=arr, timesteps=np.arange(1))
    return path


def _np_load_calls():
    for py in sorted(CLI_ROOT.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"np", "numpy"}):
                yield py.relative_to(CLI_ROOT.parent), node


def test_every_cli_np_load_disables_pickle():
    calls = list(_np_load_calls())
    assert calls, "expected np.load call sites in the CLI"
    bad = []
    for path, node in calls:
        kw = {k.arg: k.value for k in node.keywords}
        val = kw.get("allow_pickle")
        if not (isinstance(val, ast.Constant) and val.value is False):
            bad.append(f"{path}:{node.lineno}")
    assert bad == []


@pytest.fixture
def cli_path(monkeypatch):
    for sub in ("scanner", "dataset"):
        monkeypatch.syspath_prepend(str(CLI_ROOT / sub))
    yield
    for mod in ("dataset_architect", "result_parser"):
        sys.modules.pop(mod, None)


def test_dataset_architect_does_not_unpickle(tmp_path, cli_path):
    pytest.importorskip("pandas")
    from dataset_architect import architect_dataset

    EXECUTED.clear()
    _malicious_npz(tmp_path / "evaluations.npz")
    architect_dataset(["evaluations.npz"], str(tmp_path))
    assert EXECUTED == []


def test_result_parser_does_not_unpickle(tmp_path, cli_path):
    pytest.importorskip("pandas")
    from result_parser import parse_npz

    EXECUTED.clear()
    res = parse_npz(_malicious_npz(tmp_path / "evaluations.npz"))
    assert EXECUTED == []
    assert res.error
