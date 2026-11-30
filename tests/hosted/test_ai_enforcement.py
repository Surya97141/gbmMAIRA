"""Finding 4 (AI SDK availability) and finding 5 (server-enforced grounding,
classifier false positives, accurate disclosure)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from maira_hosted import ai as ai_mod
from maira_hosted.ai import (
    MAX_PAYLOAD_CHARS,
    PAYLOAD_DISCLOSURE,
    AnthropicProvider,
    Completion,
    ai_status,
    build_payload,
    ground_hypotheses,
    provider_from_env,
    run_ai,
)
from maira_hosted.analyze import analyze_repository
from maira_hosted.app import create_app
from maira_hosted.config import Limits
from maira_hosted.jobs import JobManager

from .conftest import SUPERVISED_REPO, FakeGitHub, make_tar

PATHS = {"reports/runs.csv", "src/train.py"}
FIELDS = {"validation_accuracy", "validation_macro_f1", "top5_accuracy"}
NUMS = [0.7158, 0.5011, 3.0]
STATIC = Path(__file__).resolve().parents[2] / "maira_hosted" / "static"


def _raw(*texts, paths=("reports/runs.csv",), fields=()):
    return json.dumps({"hypotheses": [{"text": t, "cited_paths": list(paths),
                                       "cited_fields": list(fields)} for t in texts]})


def _ground(raw, label="SUPERVISED_LEARNING"):
    return ground_hypotheses(raw, PATHS, FIELDS, NUMS, label)


# ── paradigm enforcement ──────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Shape the reward function and tune the PPO policy.",
    "Increase the replay buffer size.",
    "Run more episodes before evaluating.",
    "Consider an actor-critic method.",
])
def test_rl_advice_rejected_for_supervised(text):
    acc, rej, ok = _ground(_raw(text))
    assert ok and acc == [] and rej == 1


def test_rl_advice_allowed_for_rl_project():
    acc, _, _ = _ground(_raw("Episode reward plateaus; check the PPO entropy setting."),
                        label="REINFORCEMENT_LEARNING")
    assert len(acc) == 1


def test_supervised_advice_rejected_for_rl_project():
    acc, rej, _ = _ground(_raw("Add stratified cross-validation."), label="REINFORCEMENT_LEARNING")
    assert acc == [] and rej == 1


def test_paradigm_term_allowed_when_it_is_an_extracted_field():
    acc, _, _ = ground_hypotheses(_raw("mean_reward is reported but never compared."),
                                  PATHS, FIELDS | {"mean_reward"}, NUMS, "SUPERVISED_LEARNING")
    assert len(acc) == 1


def test_unknown_project_type_rejects_paradigm_advice():
    acc, rej, _ = _ground(_raw("Use k-fold validation."), label="UNKNOWN")
    assert acc == [] and rej == 1


# ── numbers ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["Train for 50 epochs.", "Use 5-fold splits.",
                                  "Aim for 1e-3 learning rate.", "Expect a 12% gain."])
def test_unsupported_numbers_rejected(text):
    assert _ground(_raw(text))[0] == []


def test_known_numbers_and_digits_inside_names_allowed():
    acc, _, _ = _ground(_raw("Only 3 runs; top5_accuracy and validation_macro_f1 (0.5011) "
                             "come from reports/runs.csv.", fields=("top5_accuracy",)))
    assert len(acc) == 1


# ── malformed / truncated output ──────────────────────────────────────

@pytest.mark.parametrize("raw", [
    'Here you go: {"hypotheses": []}',                       # prose around JSON
    '{"hypotheses": [{"text": "a", "cited_paths": ["reports/runs.csv"]',  # truncated
    '{"hypotheses": [], "note": "extra"}',                   # extra top-level key
    '["not", "an", "object"]',
    "",
])
def test_malformed_output_discarded(raw):
    assert _ground(raw)[2] is False


def test_fenced_json_accepted_and_extra_item_keys_rejected():
    fenced = "```json\n" + _raw("Macro F1 trails accuracy.") + "\n```"
    assert len(_ground(fenced)[0]) == 1
    extra = json.dumps({"hypotheses": [{"text": "x", "cited_paths": ["reports/runs.csv"],
                                        "cited_fields": [], "confidence": "high"}]})
    assert _ground(extra)[:2] == ([], 1)


class _P:
    name, model = "fake", "m"

    def __init__(self, out):
        self.out, self.calls = out, 0

    def complete(self, system, user, max_tokens, timeout):
        self.calls += 1
        return self.out


def _core(limited=False):
    return {"project_type": {"label": "SUPERVISED_LEARNING", "task": None, "domains": [],
                             "confidence": "HIGH", "limited_mode": limited, "signals": []},
            "observed": {"result_files": [], "facts": []}, "reproducibility": [], "gaps": []}


@pytest.mark.parametrize("out,msg", [
    (Completion(_raw("ok"), truncated=True), "cut off"),
    (Completion("", refused=True), "declined"),
])
def test_truncated_or_refused_output_discarded(out, msg):
    r = run_ai(_P(out), consent=True, quota_granted=True, report_core=_core(),
               known_paths=PATHS, known_fields=FIELDS, known_numbers=NUMS)
    assert r.status == "error" and msg in r.message and r.hypotheses == []


def test_limited_mode_sends_nothing():
    p = _P(Completion(_raw("x")))
    r = run_ai(p, consent=True, quota_granted=True, report_core=_core(limited=True),
               known_paths=PATHS, known_fields=FIELDS, known_numbers=NUMS)
    assert r.status == "skipped_limited_mode" and p.calls == 0


# ── payload ───────────────────────────────────────────────────────────

def test_payload_always_valid_json_within_limit():
    core = _core()
    core["observed"]["result_files"] = [
        {"path": f"r/{i}.csv", "fields": [f"f{j}" * 10 for j in range(30)],
         "metric_fields": [], "observations": []} for i in range(20)]
    core["gaps"] = [{"id": f"g{i}", "statement": "s" * 400} for i in range(50)]
    paths = {f"dir/{'x' * 60}/{i}.py" for i in range(2000)}
    fields = {f"field_{'y' * 40}_{i}" for i in range(2000)}
    text = build_payload(core, paths, fields)
    assert len(text) <= MAX_PAYLOAD_CHARS
    assert set(json.loads(text)) == set(PAYLOAD_DISCLOSURE)


def test_disclosure_matches_payload_and_ui_has_no_hardcoded_claims():
    sent = json.loads(build_payload(_core(), {"a.py"}, {"f"}))
    assert set(sent) == set(PAYLOAD_DISCLOSURE)
    js = (STATIC / "app.js").read_text()
    assert "dependency lists" not in js  # old, inaccurate claim
    assert "ai_data_sent" in js


def test_config_serves_disclosure(monkeypatch):
    monkeypatch.setattr(ai_mod, "_sdk_installed", lambda name: True)
    c = TestClient(create_app(manager=JobManager(runner=lambda *a: {}),
                              environ={"MAIRA_AI_PROVIDER": "anthropic",
                                       "ANTHROPIC_API_KEY": "sk-ant-test"}))
    cfg = c.get("/api/config").json()
    assert cfg["ai_data_sent"] == list(PAYLOAD_DISCLOSURE.values())
    assert "dependency lists" in cfg["ai_data_not_sent"]


# ── SDK availability (finding 4) ──────────────────────────────────────

def test_missing_sdk_reports_ai_unavailable(monkeypatch):
    monkeypatch.setattr(ai_mod, "_sdk_installed", lambda name: False)
    env = {"MAIRA_AI_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"}
    assert provider_from_env(env) is None
    ok, reason = ai_status(env)
    assert not ok and "MAIRA_AI_SDK=anthropic" in reason and "k" not in reason.split()
    c = TestClient(create_app(manager=JobManager(runner=lambda *a: {}), environ=env))
    assert c.get("/api/config").json()["ai_available"] is False


def test_anthropic_adapter_no_retries_and_stop_reasons(monkeypatch):
    seen = {}

    class _Msgs:
        def create(self, **kw):
            seen["create"] = kw
            block = types.SimpleNamespace(type="text", text='{"hypotheses": []}')
            return types.SimpleNamespace(content=[block], stop_reason="max_tokens")

    class _Client:
        def __init__(self, **kw):
            seen["client"] = kw
            self.beta = types.SimpleNamespace(messages=_Msgs())

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_Client))
    out = AnthropicProvider("key", "claude-opus-5-5").complete("s", "u", 100, 7.0)
    assert seen["client"]["max_retries"] == 0 and seen["client"]["timeout"] == 7.0
    assert seen["create"]["fallbacks"] == "default"
    assert out.truncated is True and out.refused is False


def test_ai_timeout_comes_from_limits(tmp_path):
    p = _P(Completion(_raw()))
    seen = {}
    orig = p.complete

    def complete(system, user, max_tokens, timeout):
        seen["timeout"] = timeout
        return orig(system, user, max_tokens, timeout)

    p.complete = complete  # type: ignore[method-assign]
    tar = make_tar(tmp_path / "r.tar.gz", SUPERVISED_REPO)
    analyze_repository("https://github.com/o/r", None, http=FakeGitHub(tar_path=tar),
                       limits=Limits(ai_timeout_seconds=12.5), provider=p, ai_consent=True,
                       work_dir=str(tmp_path))
    assert seen["timeout"] == 12.5


# ── classifier false positives ────────────────────────────────────────

def _classify(tmp_path, entries):
    tar = make_tar(tmp_path / "c.tar.gz", entries)
    return analyze_repository("https://github.com/o/r", None, http=FakeGitHub(tar_path=tar),
                              limits=Limits(), provider=None, ai_consent=False,
                              work_dir=str(tmp_path))["project_type"]


def test_trl_import_is_not_rl(tmp_path):
    pt = _classify(tmp_path, [{"name": "sft.py", "data": (
        "from trl import SFTTrainer\nfrom trl.trainer.ppo_trainer import PPOTrainer\n"
        "import transformers\n")}])
    assert pt["label"] == "UNKNOWN"
    assert not any(s["supports"] == "REINFORCEMENT_LEARNING" for s in pt["signals"])


def test_finance_returns_column_is_not_rl(tmp_path):
    pt = _classify(tmp_path, [
        {"name": "results/backtest.csv", "data": "model,returns,annual_return,rmse\n"
                                                 "a,0.1,0.12,0.5\nb,0.2,0.18,0.4\n"},
        {"name": "fit.py", "data": "from sklearn.linear_model import Ridge\n"
                                   "from sklearn.metrics import mean_squared_error\n"
                                   "mean_squared_error([1], [1])\n"}])
    assert not any(s["supports"] == "REINFORCEMENT_LEARNING" for s in pt["signals"])
    assert pt["label"] == "SUPERVISED_LEARNING"


def test_explicit_episode_return_still_rl(tmp_path):
    pt = _classify(tmp_path, [{"name": "logs/eval.csv",
                               "data": "step,episode_return\n1,10\n2,20\n"}])
    assert any(s["supports"] == "REINFORCEMENT_LEARNING" for s in pt["signals"])

