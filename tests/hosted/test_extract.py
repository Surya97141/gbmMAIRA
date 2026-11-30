import io
import json
import pickle
import zipfile

import numpy as np

from maira_hosted.config import Deadline, Limits
from maira_hosted.extract import (
    analyze_python,
    extract_evidence,
    parse_csv,
    parse_json_result,
    parse_npz,
)
from maira_hosted.fetcher import FileEntry, RepoSnapshot

TRIGGERED = {"hit": False}


class Exploit:
    """Unpickling this would flip TRIGGERED — proving pickle was executed."""

    def __reduce__(self):
        return (TRIGGERED.__setitem__, ("hit", True))


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _snapshot(files: dict[str, bytes]) -> RepoSnapshot:
    s = RepoSnapshot("o", "r", None, "main", "0" * 40)
    for p, d in files.items():
        s.files[p] = FileEntry(p, len(d), True)
        s.contents[p] = d
    return s


def test_npz_object_array_never_unpickled():
    TRIGGERED["hit"] = False
    obj = np.empty(1, dtype=object)
    obj[0] = Exploit()
    data = _npz(rewards=obj, results=np.array([1.0, 2.0]))
    rf = parse_npz("e.npz", data, Limits())
    assert TRIGGERED["hit"] is False
    assert any("pickle disabled" in n for n in rf.notes)
    assert "rewards" in rf.fields


def test_npz_numeric_metrics():
    rf = parse_npz("evaluations.npz", _npz(results=np.array([[1.0, 3.0], [5.0, 7.0]]),
                                           timesteps=np.array([1, 2]),
                                           ep_lengths=np.array([3, 4]),
                                           val_loss=np.array([0.9, 0.4])), Limits())
    assert rf.error is None
    assert set(rf.fields) == {"results", "timesteps", "ep_lengths", "val_loss"}
    vals = {(o.field, o.kind): o.value for o in rf.observations}
    assert vals[("val_loss", "min")] == 0.4


def test_npz_malformed_and_bombs():
    assert parse_npz("x.npz", b"not a zip", Limits()).error
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(100):
            zf.writestr(f"a{i}.npy", b"")
    assert "too many" in parse_npz("x.npz", buf.getvalue(), Limits()).error
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big_loss.npy", b"\0" * (20 * 1024 * 1024))  # compresses tiny
    rf = parse_npz("x.npz", buf.getvalue(), Limits())
    assert any("too large" in n for n in rf.notes)
    assert rf.observations == []


def test_pickle_and_model_files_metadata_only():
    TRIGGERED["hit"] = False
    payload = pickle.dumps(Exploit())
    snap = _snapshot({"model.pkl": payload, "m.joblib": payload, "w.pt": payload})
    ev = extract_evidence(snap, Limits(), Deadline(60))
    assert TRIGGERED["hit"] is False
    assert sorted(p for p, _ in ev.model_artifacts) == ["m.joblib", "model.pkl", "w.pt"]
    assert ev.result_files == []


def test_python_is_parsed_not_executed(tmp_path):
    marker = tmp_path / "pwned"
    src = f"import os\nopen({str(marker)!r}, 'w').write('x')\nimport gymnasium\n"
    facts = analyze_python("train.py", src)
    assert not marker.exists()
    assert "gymnasium" in facts.imports


def test_python_syntax_error_falls_back_to_regex():
    facts = analyze_python("bad.py", "import sklearn\ndef (:\n")
    assert facts.parsed is False and "sklearn" in facts.imports


def test_csv_best_values_and_context():
    rf = parse_csv("runs.csv", b"model,val_loss,val_accuracy\na,0.5,0.7\nb,0.3,0.6\n", Limits())
    obs = {(o.field, o.kind): (o.value, o.context) for o in rf.observations}
    assert obs[("val_loss", "best")] == (0.3, "model=b")       # minimized
    assert obs[("val_accuracy", "best")] == (0.7, "model=a")   # maximized


def test_csv_secrets_redacted_in_context():
    rf = parse_csv("r.csv", b"name,accuracy\nghp_abcdefghijklmnopqrstuvwxyz0123,0.9\n", Limits())
    assert "ghp_" not in json.dumps(rf.as_dict())


def test_json_metrics_and_facts():
    facts: list = []
    data = json.dumps({"test": {"accuracy": 0.9}, "seed": 7, "dataset": "Iris",
                       "api_key": "sk-ant-abcdefghijklmnop"}).encode()
    rf = parse_json_result("m.json", data, Limits(), facts)
    assert "test.accuracy" in rf.metric_fields
    assert {"path": "m.json", "field": "seed", "value": 7.0} in facts
    assert "sk-ant" not in json.dumps(rf.as_dict()) + json.dumps(facts)


def test_deeply_nested_json_does_not_crash():
    rf = parse_json_result("d.json", b"[" * 100_000 + b"]" * 100_000, Limits(), [])
    assert rf.error is not None or rf.notes


def test_notebook_code_cells_only():
    nb = {"cells": [{"cell_type": "code", "source": ["%pip install x\n", "import torchvision\n"]},
                    {"cell_type": "markdown", "source": "import gym"}]}
    ev = extract_evidence(_snapshot({"nb.ipynb": json.dumps(nb).encode()}), Limits(), Deadline(60))
    assert ev.code[0].imports == {"torchvision"}
