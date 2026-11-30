"""Regression tests for the Covertype failure: supervised repos must not be
labelled UNKNOWN, receive RL advice, or reference nonexistent files."""

import io
import json

import numpy as np

from maira_hosted.analyze import analyze_repository, enforce_report_size
from maira_hosted.config import Limits

from .conftest import SUPERVISED_REPO, FakeGitHub, make_tar

URL = "https://github.com/owner/repo"


def _run(tmp_path, entries, **kw):
    tar = make_tar(tmp_path / "r.tar.gz", entries)
    return analyze_repository(URL, None, http=FakeGitHub(tar_path=tar), limits=Limits(),
                              provider=None, ai_consent=False,
                              work_dir=str(tmp_path), **kw)


def _all_cited_paths(report):
    paths = set()
    for s in report["project_type"]["signals"]:
        paths.add(s["path"])
    for c in report["reproducibility"]:
        paths.update(e["path"] for e in c["evidence"])
    for g in report["gaps"]:
        paths.update(e["path"] for e in g["evidence"])
    for rf in report["observed"]["result_files"]:
        paths.add(rf["path"])
        paths.update(o["path"] for o in rf["observations"])
    paths.update(f["path"] for f in report["observed"]["facts"])
    return paths


def test_supervised_covertype_like_repo(tmp_path):
    rep = _run(tmp_path, SUPERVISED_REPO)
    pt = rep["project_type"]
    assert pt["label"] == "SUPERVISED_LEARNING"
    assert pt["task"] == "CLASSIFICATION"
    assert pt["confidence"] in {"HIGH", "MEDIUM"}
    assert pt["limited_mode"] is False
    text = json.dumps(rep).lower()
    assert "reward" not in text and "reinforcement_learning\", \"path" not in text
    assert "training.py" not in text


def test_every_cited_path_exists(tmp_path):
    rep = _run(tmp_path, SUPERVISED_REPO)
    existing = {e["name"] for e in SUPERVISED_REPO}
    assert _all_cited_paths(rep) - {"not found"} <= existing


def test_observed_metrics_cite_fields(tmp_path):
    rep = _run(tmp_path, SUPERVISED_REPO)
    runs = next(r for r in rep["observed"]["result_files"] if r["path"] == "reports/runs.csv")
    assert set(runs["metric_fields"]) == {"validation_accuracy", "validation_macro_f1"}
    best = {o["field"]: o for o in runs["observations"]}
    assert best["validation_macro_f1"]["value"] == 0.5011
    assert best["validation_macro_f1"]["context"] == "model=logistic-regression"
    checks = {c["id"]: c["status"] for c in rep["reproducibility"]}
    assert checks["held_out_evaluation"] == "found"  # test_metrics_selected_model_only.*
    assert checks["random_seed"] == "found"
    assert any(g["id"] == "no_variance:reports/runs.csv" for g in rep["gaps"])


def test_generic_words_are_not_rl_evidence(tmp_path):
    entries = [
        {"name": "env/agent/action/latency_10ms/observation.txt", "data": "x"},
        {"name": "policy/replay/opponent/notes.md", "data": "# notes"},
    ]
    rep = _run(tmp_path, entries)
    assert rep["project_type"]["label"] == "UNKNOWN"
    assert rep["project_type"]["limited_mode"] is True
    assert any(g["id"] == "type_uncertain" for g in rep["gaps"])


def test_real_rl_repo_detected(tmp_path):
    buf = io.BytesIO()
    np.savez(buf, results=np.ones((3, 5)), timesteps=np.arange(3), ep_lengths=np.ones((3, 5)))
    entries = [
        {"name": "train_ppo.py", "data": (
            "import gymnasium as gym\nfrom stable_baselines3 import PPO\n"
            "env = gym.make('CartPole-v1')\nPPO('MlpPolicy', env).learn(1000)\n")},
        {"name": "logs/evaluations.npz", "data": buf.getvalue()},
    ]
    rep = _run(tmp_path, entries)
    assert rep["project_type"]["label"] == "REINFORCEMENT_LEARNING"


def test_empty_repo_gives_limited_summary(tmp_path):
    rep = _run(tmp_path, [{"name": "README.md", "data": "hello"}])
    assert rep["project_type"]["label"] == "UNKNOWN"
    assert rep["ai"]["status"] == "unavailable"
    statuses = {c["id"]: c for c in rep["reproducibility"]}
    assert statuses["tests"]["status"] == "not_found"
    assert statuses["tests"]["searched"]


def test_report_size_enforced(tmp_path):
    rep = _run(tmp_path, SUPERVISED_REPO)
    rep["inventory"]["code_files"] = [f"f{i}.py" for i in range(20_000)]
    out = enforce_report_size(rep, 30_000)
    assert out["truncated"] is True
    assert len(json.dumps(out)) <= 30_000
