import json
import logging

import pytest

from maira_hosted import ai as ai_mod
from maira_hosted.ai import (
    Completion,
    build_payload,
    ground_hypotheses,
    provider_from_env,
    run_ai,
)
from maira_hosted.analyze import analyze_repository
from maira_hosted.config import Limits
from maira_hosted.redact import RedactingFilter, redact

from .conftest import SUPERVISED_REPO, FakeGitHub, make_tar

PATHS = {"reports/runs.csv", "src/lab/data.py"}
FIELDS = {"validation_accuracy", "validation_macro_f1"}
NUMS = [0.7158, 0.5011]


def _h(text, paths=("reports/runs.csv",), fields=("validation_macro_f1",)):
    return {"text": text, "cited_paths": list(paths), "cited_fields": list(fields)}


def _raw(*items):
    return json.dumps({"hypotheses": list(items)})


def test_valid_hypothesis_accepted():
    acc, rej, ok = ground_hypotheses(
        _raw(_h("Macro F1 (0.5011) trails accuracy (71.58%), suggesting class imbalance.")),
        PATHS, FIELDS, NUMS, "SUPERVISED_LEARNING")
    assert ok and rej == 0 and len(acc) == 1
    assert acc[0]["label"] == "AI hypothesis (unverified)"


def test_nonexistent_file_rejected():
    items = [
        _h("Edit training.py to add class weights."),                     # path in text
        _h("Weights help.", paths=("ml_experiment_tracking_lab/training.py",)),
        _h("No citation.", paths=()),
    ]
    acc, rej, ok = ground_hypotheses(_raw(*items), PATHS, FIELDS, NUMS)
    assert ok and acc == [] and rej == 3


def test_unknown_field_rejected():
    acc, rej, _ = ground_hypotheses(_raw(_h("Reward is low.", fields=("mean_reward",))),
                                    PATHS, FIELDS, NUMS)
    assert acc == [] and rej == 1


def test_invented_numbers_rejected():
    items = [_h("Macro F1 should climb into the 0.45-0.55 range."),
             _h("Expect a 12% improvement.")]
    acc, rej, _ = ground_hypotheses(_raw(*items), PATHS, FIELDS, NUMS)
    assert acc == [] and rej == 2


def test_unparseable_output():
    assert ground_hypotheses("Sure! Here are ideas...", PATHS, FIELDS, NUMS) == ([], 0, False)


class _Provider:
    name, model = "fake", "fake-1"

    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def complete(self, system, user, max_tokens, timeout):
        self.calls.append(user)
        if self.exc:
            raise self.exc
        return self.reply if isinstance(self.reply, Completion) else Completion(self.reply)


def _report(tmp_path, provider, consent=True, granted=True, entries=SUPERVISED_REPO):
    tar = make_tar(tmp_path / "r.tar.gz", entries)
    return analyze_repository("https://github.com/owner/repo", None,
                              http=FakeGitHub(tar_path=tar), limits=Limits(), provider=provider,
                              ai_consent=consent, ai_quota_granted=granted,
                              work_dir=str(tmp_path))


def test_provider_failure_is_contained(tmp_path, caplog):
    p = _Provider(exc=RuntimeError("401 invalid key sk-ant-SECRETSECRETSECRET"))
    rep = _report(tmp_path, p)
    assert rep["ai"]["status"] == "error"
    assert rep["project_type"]["label"] == "SUPERVISED_LEARNING"  # deterministic part intact
    assert "SECRET" not in json.dumps(rep) and "SECRET" not in caplog.text


def test_payload_contains_evidence_not_source(tmp_path):
    p = _Provider(reply=_raw())
    rep = _report(tmp_path, p)
    assert rep["ai"]["status"] == "ok"
    sent = p.calls[0]
    assert "reports/runs.csv" in sent
    assert "def evaluate" not in sent and "train_test_split([1,2]" not in sent


def test_grounding_applied_end_to_end(tmp_path):
    reply = _raw(
        _h("Open training.py and change the reward function."),
        {"text": "Selected model's macro F1 on test (0.5097) is close to validation (0.5011).",
         "cited_paths": ["reports/selection.json"],
         "cited_fields": ["test_metrics_selected_model_only.macro_f1", "best_run.validation_macro_f1"]},
    )
    rep = _report(tmp_path, _Provider(reply=reply))
    assert rep["ai"]["rejected_unverifiable"] == 1
    assert len(rep["ai"]["hypotheses"]) == 1
    assert "training.py" not in json.dumps(rep)


def test_no_consent_no_call(tmp_path):
    p = _Provider(reply=_raw())
    rep = _report(tmp_path, p, consent=False)
    assert rep["ai"]["status"] == "not_requested" and p.calls == []


def test_quota_exceeded(tmp_path):
    p = _Provider(reply=_raw())
    rep = _report(tmp_path, p, granted=False)
    assert rep["ai"]["status"] == "quota_exceeded" and p.calls == []


@pytest.fixture
def sdk_installed(monkeypatch):
    monkeypatch.setattr(ai_mod, "_sdk_installed", lambda name: True)


def test_unavailable_without_key(sdk_installed):
    assert provider_from_env({}) is None
    assert provider_from_env({"MAIRA_AI_PROVIDER": "anthropic"}) is None
    assert provider_from_env({"MAIRA_AI_PROVIDER": "bogus", "ANTHROPIC_API_KEY": "x"}) is None
    p = provider_from_env({"MAIRA_AI_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"})
    assert p is not None and p.name == "anthropic"
    r = run_ai(None, consent=True, quota_granted=True, report_core={}, known_paths=set(),
               known_fields=set(), known_numbers=[])
    assert r.status == "unavailable"


def test_payload_redacted():
    core = {"project_type": {"label": "UNKNOWN", "task": None, "domains": [], "confidence": "LOW",
                             "limited_mode": True, "signals": []},
            "observed": {"result_files": [], "facts": [
                {"path": "a.json", "field": "dataset", "value": "ghp_abcdefghijklmnopqrstuvwxyz"}]},
            "reproducibility": [], "gaps": []}
    assert "ghp_" not in build_payload(core, set(), set())


def test_redaction_patterns_and_log_filter():
    s = ("AKIAABCDEFGHIJKLMNOP gsk_abcdefghijklmnopqrstuv sk-ant-api03-xyzxyzxyz "
         "https://u:p@host/x api_key = 'abcdefghijk' -----BEGIN RSA PRIVATE KEY-----\nabc\n"
         "-----END RSA PRIVATE KEY-----")
    out = redact(s)
    for secret in ("AKIAABCD", "gsk_abc", "sk-ant-api03", "u:p@", "abcdefghijk", "\nabc\n"):
        assert secret not in out
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "token=%s", ("ghp_" + "a" * 30,), None)
    RedactingFilter().filter(rec)
    assert "ghp_" not in rec.getMessage()
