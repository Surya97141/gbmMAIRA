"""Portable workspace files: export after an analysis, restore without the backend.

The UI scripts run in node against a small fake DOM (tests/hosted/js/ui_harness.js),
so these tests exercise the real static/workspace.js and static/app.js.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from maira_hosted.analyze import analyze_repository
from maira_hosted.config import Limits

from .conftest import SHA, SUPERVISED_REPO, FakeGitHub, make_tar

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "maira_hosted" / "static"
HARNESS = Path(__file__).parent / "js" / "ui_harness.js"
NODE = shutil.which("node")
PAYLOAD = "<img src=x onerror=alert(1)><script>alert(2)</script>"
EXPECTED_KEYS = {"format", "format_version", "exported_at", "repository", "analyzed_at",
                 "report_schema_version", "notes", "next_steps", "report"}

needs_node = pytest.mark.skipif(NODE is None, reason="node is required to run the UI scripts")


@pytest.fixture(scope="module")
def report_path(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("ws")
    tar = make_tar(tmp / "r.tar.gz", SUPERVISED_REPO)
    report = analyze_repository("https://github.com/owner/repo", None,
                                http=FakeGitHub(tar_path=tar), limits=Limits(),
                                provider=None, ai_consent=False, work_dir=str(tmp))
    assert report["next_steps"], "fixture repository should yield next steps"
    # Repository-derived strings must be rendered as text, never as markup.
    report["observed"]["facts"].append({"path": "reports/x.json", "field": PAYLOAD, "value": PAYLOAD})
    p = tmp / "report.json"
    p.write_text(json.dumps(report))
    return p


def _run(scenario: str, report_path: Path, workspace: str | None = None, tmp: Path | None = None):
    args = [NODE, str(HARNESS), str(STATIC), scenario, str(report_path)]
    if workspace is not None:
        f = tmp / "workspace.json"
        f.write_text(workspace, encoding="utf-8")
        args.append(str(f))
    proc = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


@pytest.fixture(scope="module")
def exported(report_path) -> dict:
    return _run("export", report_path)


@needs_node
def test_export_after_analysis_contains_report_provenance_notes_and_states(exported, report_path):
    report = json.loads(report_path.read_text())
    assert exported["download"]["download"] == f"maira-workspace-owner-repo-{SHA[:7]}.json"
    ws = json.loads(exported["exported"])
    assert set(ws) == EXPECTED_KEYS
    assert ws["format"] == "maira-workspace" and ws["format_version"] == 1
    assert ws["repository"] == {"url": "https://github.com/owner/repo",
                                "ref_resolved": report["repository"]["ref_resolved"],
                                "commit_sha": SHA}
    assert ws["analyzed_at"] == report["repository"]["analyzed_at"]
    assert ws["report_schema_version"] == report["schema_version"] == "1"
    assert ws["notes"] == "Seed sweep planned.\n<script>alert(1)</script>"
    assert [s["done"] for s in ws["next_steps"]] == [True] + [False] * (len(report["next_steps"]) - 1)
    assert [s["text"] for s in ws["next_steps"]] == [s["text"] for s in report["next_steps"]]
    assert ws["report"] == report
    assert exported["after_analysis"]["origin_text"].startswith("New analysis of commit " + SHA)
    assert exported["after_analysis"]["reanalyze_hidden"] is True


@needs_node
def test_export_has_no_secrets_config_or_raw_repository_files(exported):
    text = exported["exported"]
    for forbidden in ("api_key", "API_KEY", "ai_consent", "scanning_available", "ai_data_sent",
                      "MAIRA_", "Authorization"):
        assert forbidden not in text
    # Raw file contents from the scanned repository are not embedded.
    assert "def load(seed)" not in text and "## Reproduce" not in text
    # Optional-AI consent is unchanged: unticked box means no consent is sent.
    post = [f for f in exported["fetches"] if f["method"] == "POST"]
    assert len(post) == 1 and json.loads(post[0]["body"])["ai_consent"] is False


@needs_node
def test_restore_renders_saved_state_without_any_analysis_request(exported, report_path, tmp_path):
    out = _run("restore", report_path, exported["exported"], tmp_path)
    r = out["restored"]
    assert out["fetches"] == [{"url": "/api/config", "method": "GET", "body": None}]
    assert out["job_polls"] == 0
    assert r["report_hidden"] is False and r["workspace_hidden"] is False
    assert r["notes"] == "Seed sweep planned.\n<script>alert(1)</script>"
    assert r["step_states"][0] is True and not any(r["step_states"][1:])
    assert "Saved report (restored, not re-checked): owner/repo" in r["report_text"]
    assert "Restored from a saved workspace file" in r["origin_text"]
    assert "It was not re-checked" in r["origin_text"] and SHA in r["origin_text"]
    # Imported repository-derived strings appear verbatim as text; no HTML sink was used.
    assert PAYLOAD in r["report_text"] and out["html_sets"] == []
    # "Analyze again" only fills the form; it does not submit a job by itself.
    assert r["reanalyze_hidden"] is False
    assert out["form_after_reanalyze"]["url"] == "https://github.com/owner/repo"
    assert "Analyze repository" in out["form_after_reanalyze"]["status"]


def _mutate(ws_text: str, fn) -> str:
    ws = json.loads(ws_text)
    fn(ws)
    return json.dumps(ws)


def _set(path, value):
    def fn(ws):
        *head, last = path
        target = ws
        for k in head:
            target = target[k]
        if value is _DELETE:
            del target[last]
        else:
            target[last] = value
    return fn


_DELETE = object()

INVALID_CASES = {
    "malformed_json": (lambda t: t[:-20], "not valid JSON"),
    "top_level_array": (lambda t: "[]", "expected a JSON object"),
    "not_a_workspace": (lambda t: _mutate(t, _set(["format"], "something-else")), "not a MAIRA workspace"),
    "unsupported_format_version": (lambda t: _mutate(t, _set(["format_version"], 2)),
                                   "unsupported workspace format version 2"),
    "unsupported_report_schema": (
        lambda t: _mutate(t, lambda ws: (_set(["report", "schema_version"], "2")(ws),
                                         _set(["report_schema_version"], "2")(ws))),
        'unsupported report schema version "2"'),
    "missing_commit_sha": (lambda t: _mutate(t, _set(["report", "repository", "commit_sha"], _DELETE)),
                           "commit_sha missing"),
    "invalid_commit_sha": (lambda t: _mutate(t, _set(["report", "repository", "commit_sha"], "abc")),
                           "not a commit SHA"),
    "non_github_url": (lambda t: _mutate(t, _set(["report", "repository", "url"], "javascript:alert(1)")),
                       "not a github.com repository URL"),
    "repository_mismatch": (lambda t: _mutate(t, _set(["repository", "url"], "https://github.com/x/y")),
                            "repository does not match"),
    "missing_report": (lambda t: _mutate(t, _set(["report"], _DELETE)), "report must be an object"),
    "step_state_not_boolean": (lambda t: _mutate(t, _set(["next_steps", 0, "done"], "yes")),
                               "done must be true or false"),
    "step_count_mismatch": (lambda t: _mutate(t, lambda ws: ws["next_steps"].pop()),
                            "do not match the report"),
    "unknown_check_status": (lambda t: _mutate(t, _set(["report", "reproducibility", 0, "status"],
                                                       "found evil")), "not a known status"),
    "unexpected_field": (lambda t: _mutate(t, _set(["api_key"], "sk-xyz")), "unexpected fields: api_key"),
    "notes_too_long": (lambda t: _mutate(t, _set(["notes"], "n" * 20001)), "notes must be text"),
    "oversized_content": (lambda t: t + " " * (2 * 1024 * 1024), "larger than the 2 MiB limit"),
}


@needs_node
@pytest.mark.parametrize("case", sorted(INVALID_CASES))
def test_invalid_workspace_rejected_with_clear_error(case, exported, report_path, tmp_path):
    make, message = INVALID_CASES[case]
    out = _run("restore-invalid", report_path, make(exported["exported"]), tmp_path)
    r = out["restored"]
    assert r["report_hidden"] is True and r["workspace_hidden"] is True
    assert r["status_text"].startswith("Could not restore workspace: ")
    assert message in r["status_text"]
    assert [f["url"] for f in out["fetches"]] == ["/api/config"]
    assert out["html_sets"] == []


@needs_node
def test_rejected_file_keeps_unsaved_analysis_notes_and_steps(exported, report_path, tmp_path):
    out = _run("analyze-then-invalid", report_path, "{not json", tmp_path)
    r = out["restored"]
    assert r["status_text"] == ("Could not restore workspace: The file is not valid JSON. "
                                "The report already on screen was kept.")
    assert r["report_hidden"] is False and r["workspace_hidden"] is False
    assert r["origin_text"].startswith("New analysis of commit " + SHA)
    assert r["notes"] == "Seed sweep planned.\n<script>alert(1)</script>"
    assert r["step_states"][0] is True and not any(r["step_states"][1:])


@needs_node
def test_oversized_file_rejected_before_reading(report_path):
    r = _run("restore-oversized-size", report_path)["restored"]
    assert r["report_hidden"] is True and "larger than the 2 MiB limit" in r["status_text"]


def test_static_scripts_use_no_html_sinks():
    for name in ("app.js", "workspace.js"):
        src = (STATIC / name).read_text()
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("//"))
        assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|"
                             r"new Function", code), name


def test_ui_element_ids_exist_and_workspace_script_loads_first():
    html = (STATIC / "index.html").read_text()
    ids = set(re.findall(r'\$\("([\w-]+)"\)', (STATIC / "app.js").read_text()))
    assert {"ws-file", "ws-notes", "ws-download", "ws-reanalyze", "workspace"} <= ids
    assert sorted(i for i in ids if f'id="{i}"' not in html) == []
    assert html.index("/static/workspace.js") < html.index("/static/app.js")


def test_workspace_reader_supports_current_report_schema():
    """Guard: a server-side report schema bump must update SUPPORTED_REPORT_SCHEMAS."""
    from maira_hosted.analyze import SCHEMA_VERSION
    supported = re.search(r"SUPPORTED_REPORT_SCHEMAS = \[([^\]]*)\]",
                          (STATIC / "workspace.js").read_text()).group(1)
    assert f'"{SCHEMA_VERSION}"' in supported
