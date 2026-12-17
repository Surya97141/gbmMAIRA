"""Reviewer site (site/) and $0 demo config (render.yaml) stay honest and safe.

* The landing page links to a full app only when site/config.json configures one.
* The sample report is a real, valid workspace file and is labelled as recorded.
* Report strings are escaped; the site loads no scripts or third-party resources.
* render.yaml stays on the free plan, matches the image and the app, and keeps AI off.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
NODE = shutil.which("node")

_spec = importlib.util.spec_from_file_location("build_site", SITE / "build_site.py")
build_site = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_site)

SAMPLE = next((SITE / "sample").glob("*.json"))
CONFIG = json.loads((SITE / "config.json").read_text())


def _copy_site(tmp_path: Path, app_url=None) -> Path:
    src = tmp_path / "src"
    shutil.copytree(SITE, src, ignore=shutil.ignore_patterns("__pycache__"))
    (src / "config.json").write_text(json.dumps({**CONFIG, "app_url": app_url}))
    return src


def _build(tmp_path: Path, app_url=None) -> Path:
    out = tmp_path / "out"
    build_site.build(out, _copy_site(tmp_path, app_url))
    return out


def test_without_a_deployment_the_page_offers_codespaces_not_a_server(tmp_path):
    out = _build(tmp_path)
    page = (out / "index.html").read_text()
    assert f'href="{build_site.CODESPACES_URL}"' in page
    assert "Run it yourself in Codespaces" in page and "your own Codespaces" in page
    assert "Open the full app" not in page and "onrender.com" not in page
    assert build_site.CTA_MARKER not in page


def test_configured_deployment_replaces_the_codespaces_button(tmp_path):
    page = (_build(tmp_path, "https://maira-demo.onrender.com") / "index.html").read_text()
    assert "Run it yourself in Codespaces" not in page


def test_configured_app_url_is_linked_with_sleep_warning(tmp_path):
    out = _build(tmp_path, "https://maira-demo.onrender.com")
    page = (out / "index.html").read_text()
    assert 'href="https://maira-demo.onrender.com"' in page
    assert "Open the full app" in page and "not deployed yet" not in page
    assert "asleep" in page and "sample report" in page


@pytest.mark.parametrize("bad", ["http://example.com", "javascript:alert(1)",
                                 "https://a.example/\"onmouseover=x", "https://u:p@example.com",
                                 "https://", 42])
def test_unsafe_app_urls_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        build_site.build(tmp_path / "out", _copy_site(tmp_path, bad))


def test_committed_config_matches_readme_status():
    # The README must not advertise a live app that site/config.json does not configure.
    readme = (ROOT / "README.md").read_text()
    if CONFIG["app_url"] is None:
        assert "onrender.com/" not in readme and "hf.space" not in readme
        assert "not deployed" in readme.lower()
        assert build_site.CODESPACES_URL in readme
    else:
        assert CONFIG["app_url"] in readme


def test_sample_is_labelled_and_matches_its_workspace(tmp_path):
    out = _build(tmp_path)
    ws = json.loads(SAMPLE.read_text())
    repo = ws["report"]["repository"]
    page = (out / "sample" / "index.html").read_text()
    assert "Recorded sample, not a live scan." in page
    assert repo["commit_sha"] in page and repo["analyzed_at"] in page
    assert (out / "sample" / SAMPLE.name).read_bytes() == SAMPLE.read_bytes()
    for check in ws["report"]["reproducibility"]:
        assert check["title"] in page
    # The limitation note is only shown when the evidence supports it.
    results = next(c for c in ws["report"]["reproducibility"] if c["id"] == "results_recorded")
    assert ("real limitation" in page) == (results["status"] == "not_found")


def test_report_strings_are_escaped(tmp_path):
    src = _copy_site(tmp_path)
    payload = "<img src=x onerror=alert(1)>"
    sample = next((src / "sample").glob("*.json"))
    ws = json.loads(sample.read_text())
    ws["report"]["reproducibility"][0]["title"] = payload
    ws["report"]["project_type"]["signals"][0]["detail"] = payload
    ws["report"]["next_steps"][0]["text"] = payload
    sample.write_text(json.dumps(ws))
    build_site.build(tmp_path / "out", src)
    page = (tmp_path / "out" / "sample" / "index.html").read_text()
    assert payload not in page and "&lt;img src=x onerror=alert(1)&gt;" in page


def test_site_loads_no_scripts_or_third_party_resources(tmp_path):
    out = _build(tmp_path, "https://maira-demo.onrender.com")
    for page in out.rglob("*.html"):
        text = page.read_text()
        assert "<script" not in text.lower(), page
        for tag in re.findall(r"<(?:link|img|iframe|source)\b[^>]*>", text):
            for url in re.findall(r'(?:src|href)="([^"]*)"', tag):
                assert "://" not in url, (page, tag)


@pytest.mark.skipif(NODE is None, reason="node is required to run static/workspace.js")
def test_sample_workspace_is_accepted_by_the_real_restore_validator():
    script = ("const ws=require(process.argv[1]);const fs=require('fs');"
              "const w=ws.parseWorkspace(fs.readFileSync(process.argv[2],'utf8'));"
              "process.stdout.write(ws.workspaceFilename(w));")
    res = subprocess.run([NODE, "-e", script, str(ROOT / "maira_hosted/static/workspace.js"),
                          str(SAMPLE)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    assert res.stdout == SAMPLE.name


# render.yaml (parsed with regexes: PyYAML is not a project dependency)

RENDER = (ROOT / "render.yaml").read_text()
DOCKERFILE = (ROOT / "Dockerfile.hosted").read_text()


def _render_value(key: str) -> str:
    m = re.search(rf"(?m)^\s+{key}:\s*(\S+)\s*$", RENDER)
    assert m, key
    return m.group(1).strip('"')


def _render_env() -> dict[str, str]:
    return {k: v for k, v in re.findall(r'-\s*key:\s*(\S+)\s*\n\s*value:\s*"?([^"\n]*)"?', RENDER)}


def test_render_blueprint_stays_on_free_plan_and_matches_image():
    assert _render_value("plan") == "free"  # Render's default plan is paid
    assert _render_value("runtime") == "docker"
    assert (ROOT / _render_value("dockerfilePath")).resolve() == ROOT / "Dockerfile.hosted"
    assert _render_value("healthCheckPath") == "/healthz"
    assert '@app.get("/healthz")' in (ROOT / "maira_hosted" / "app.py").read_text()
    cmd = DOCKERFILE[DOCKERFILE.index('CMD ["uvicorn"'):]
    assert f'"--port", "{_render_env()["PORT"]}"' in cmd


def test_render_blueprint_keeps_ai_off_and_proxies_untrusted():
    env = _render_env()
    assert not any(k.endswith("_API_KEY") or k.startswith("MAIRA_AI") for k in env)
    assert "MAIRA_TRUSTED_PROXIES" not in env  # Render's X-Forwarded-For handling is undocumented
    assert "MAIRA_AI_SDK" not in RENDER.replace("# ", "")
    docs = (ROOT / "docs" / "HOSTED.md").read_text()
    assert all(k in docs for k in env if k.startswith("MAIRA_"))
    assert int(env["MAIRA_MAX_CONCURRENT_JOBS"]) == 1


def test_pages_workflow_builds_this_site_from_main_only():
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "python site/build_site.py --out _site" in wf and "path: _site" in wf
    assert re.search(r"branches:\s*\[main\]", wf) and "pull_request" not in wf
