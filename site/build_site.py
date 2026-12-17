"""Build the static reviewer site (GitHub Pages) into an output directory.

    python site/build_site.py --out _site

Inputs, all in site/:
  index.html   landing page; ``<!--APP_CTA-->`` is replaced by the full-app section
  config.json  ``app_url``: a deployed full app, or null (the default). While it is null
               the landing page offers "Run it yourself in Codespaces" (.devcontainer/)
  sample/*.json  one real workspace file saved from the full app (the sample report)

The landing page links to the full app only when ``app_url`` is an https URL, so the
site never points reviewers at a deployment that has not been configured. The sample
page is rendered from the workspace file and labelled as recorded, not live. Every
string taken from the report is HTML-escaped. Standard library only.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SITE = Path(__file__).resolve().parent
CTA_MARKER = "<!--APP_CTA-->"
EXAMPLE_REPO = "https://github.com/DLR-RM/rl-baselines3-zoo"
STATUS_CLASS = {"found": "found", "partial": "partial", "not_found": "not_found"}
SOURCE = "https://github.com/Surya97141/gbmMAIRA"
# Opens (or, with quickstart=1, resumes) the visitor's own codespace from .devcontainer/.
CODESPACES_URL = "https://codespaces.new/Surya97141/gbmMAIRA?quickstart=1"


def e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def validate_app_url(url: Any) -> str | None:
    """Return a safe https URL, None when not configured; raise on anything else."""
    if url is None or url == "":
        return None
    if not isinstance(url, str):
        raise ValueError("app_url must be a string or null")
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username or parts.password
            or any(c.isspace() or c in "\"'<>`" for c in url)):
        raise ValueError(f"app_url must be a plain https URL, got {url!r}")
    return url


def app_cta(app_url: str | None, app_host: str) -> str:
    if app_url is None:
        return f"""<section class="card cta" id="full-app">
    <h2>Run the full app yourself, in your browser</h2>
    <p>There is no shared public server. Instead, start the complete analyzer in your own
      GitHub Codespace: one click, nothing to install, and only you can open it. When it is
      ready (about two minutes the first time), paste a public GitHub repository URL, for example
      <code>{e(EXAMPLE_REPO)}</code>.</p>
    <a class="button" href="{CODESPACES_URL}" rel="noopener">Run it yourself in Codespaces</a>
    <p class="muted">Needs a free GitHub account. The codespace runs on your own Codespaces
      quota, not the author's; stop or delete it at github.com/codespaces when you are done.
      AI hypotheses are off. Prefer your own machine? Use the
      <a href="{SOURCE}/blob/main/docs/VM_SETUP.md">local VM guide</a>.</p>
  </section>"""
    return f"""<section class="card cta" id="full-app">
    <h2>Try the full app</h2>
    <p>This is the real analyzer, not a mock. Paste a public GitHub repository URL, for example
      <code>{e(EXAMPLE_REPO)}</code>, and the report appears when the scan finishes, typically
      within a minute or two.</p>
    <a class="button" href="{e(app_url)}" rel="noopener">Open the full app</a>
    <p class="muted">It runs on a {e(app_host)} at no cost. If nobody has used it recently it is
      asleep, and the first page load can take a minute or more while it wakes up. If it does not
      load, use the sample report below. Repository URLs you submit are processed as described
      in the app's privacy section.</p>
  </section>"""


def _evidence(items: list[dict[str, Any]], limit: int = 3) -> str:
    shown = [f'<span class="path">{e(i.get("path", ""))}</span> {e(i.get("detail", ""))}'
             for i in items[:limit]]
    more = f" <span class=\"muted\">(+{len(items) - limit} more)</span>" if len(items) > limit else ""
    return "<br>".join(shown) + more


def _check_evidence(check: dict[str, Any]) -> str:
    shown = _evidence(check.get("evidence", []))
    if check.get("searched"):
        searched = f'<span class="muted">Searched: {e(check["searched"])}</span>'
        shown = f"{shown}<br>{searched}" if shown else searched
    return shown


def sample_page(ws: dict[str, Any], workspace_name: str) -> str:
    rep = ws["report"]
    repo = rep["repository"]
    pt = rep["project_type"]
    signals = pt.get("signals", [])
    checks = rep.get("reproducibility", [])
    result_files = rep.get("observed", {}).get("result_files", [])
    with_metrics = [f for f in result_files if f.get("metric_fields")]
    skipped = rep.get("skipped", {})
    ai = rep.get("ai", {})
    results_check = next((c for c in checks if c.get("id") == "results_recorded"), {})
    comment_headers = [f for f in result_files
                       if f.get("fields") and str(f["fields"][0]).lstrip().startswith("#")]
    limitation = ""
    if results_check.get("status") == "not_found" and result_files and not with_metrics \
            and comment_headers:
        limitation = (
            f" In this sample the repository does commit logs ({len(result_files)} result files"
            f" were read), but none had fields MAIRA recognised as metrics: {len(comment_headers)}"
            " of them begin with a comment line that the CSV reader takes as the header. So"
            " \"results recorded\" is reported as not found. This is a real limitation of the"
            " current analyzer, shown here unedited.")

    check_rows = "\n".join(
        f'<tr><td class="{STATUS_CLASS.get(c.get("status"), "")}">{e(c.get("status", "").replace("_", " "))}</td>'
        f'<td>{e(c.get("title", c.get("id", "")))}</td><td>{_check_evidence(c)}</td></tr>'
        for c in checks)
    signal_items = "\n".join(
        f'<li><span class="path">{e(s.get("path", ""))}</span>: {e(s.get("detail", ""))} '
        f'<span class="muted">(weight {e(s.get("weight", ""))})</span></li>' for s in signals[:8])
    gap_items = "\n".join(f"<li>{e(g.get('statement', ''))}<br><span class=\"muted\">"
                          f"{_evidence(g.get('evidence', []), 1)}</span></li>"
                          for g in rep.get("gaps", []))
    step_items = "\n".join(f"<li>{e(s.get('text', ''))}</li>" for s in rep.get("next_steps", []))
    not_analyzed = []
    for key, label in (("submodules_not_followed", "Submodules not followed"),
                       ("git_lfs_pointers_not_fetched", "Git LFS objects not fetched"),
                       ("symlinks_not_followed", "Symlinks not followed"),
                       ("metadata_only_large_files", "Large files (metadata only)")):
        if skipped.get(key):
            not_analyzed.append(f"<li>{e(label)}: " + ", ".join(
                f'<span class="path">{e(p)}</span>' for p in skipped[key][:5]) + "</li>")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sample MAIRA report (recorded): {e(repo["owner"])}/{e(repo["name"])}</title>
  <link rel="stylesheet" href="../style.css">
</head>
<body>
<main>
  <p><a href="../index.html">&larr; MAIRA</a></p>
  <h1>Sample report walkthrough</h1>
  <div class="sample-banner" role="note">
    <strong>Recorded sample, not a live scan.</strong> MAIRA produced this report for
    <a href="{e(repo["url"])}">{e(repo["owner"])}/{e(repo["name"])}</a> at commit
    <code>{e(repo["commit_sha"])}</code> (branch <code>{e(repo.get("ref_resolved", ""))}</code>) on
    <code>{e(repo["analyzed_at"])}</code>, running on a local MAIRA server with AI disabled. The
    repository may have changed since. Nothing on this page is computed live.
  </div>

  <section class="card">
    <h2>1. Scope</h2>
    <p>{e(rep.get("scope_notice", ""))}</p>
    <p class="note">Every report starts by stating what was <em>not</em> done. MAIRA reads files;
      it never runs them.</p>
  </section>

  <section class="card">
    <h2>2. Project type: {e(pt["label"])} ({e(pt.get("confidence", ""))} confidence)</h2>
    <p>{e(pt.get("explanation", ""))}</p>
    <p>{e(len(signals))} signals were found. The first {e(min(8, len(signals)))}:</p>
    <ul>{signal_items}</ul>
    <p class="note">Each signal names the file it came from, so you can check the classification
      yourself. If the type is uncertain, MAIRA switches to a limited mode instead of guessing.</p>
  </section>

  <section class="card">
    <h2>3. Reproducibility checks</h2>
    <table><thead><tr><th>Status</th><th>Check</th><th>Evidence (path and what was found or searched)</th></tr></thead>
    <tbody>{check_rows}</tbody></table>
    <p class="note">"Not found" lists where MAIRA looked. It does not prove the item is missing.{e(limitation)}</p>
  </section>

  <section class="card">
    <h2>4. Gaps</h2>
    <ul>{gap_items}</ul>
  </section>

  <section class="card">
    <h2>5. Suggested next steps</h2>
    <ol>{step_items}</ol>
    <p class="note">In the full app you can tick these off, add notes, and download everything as
      a workspace file.</p>
  </section>

  <section class="card">
    <h2>6. Not analyzed, and AI</h2>
    <ul>{"".join(not_analyzed) or "<li>Nothing was skipped.</li>"}</ul>
    <p>AI hypotheses: {e(ai.get("status", "unavailable"))}. {e(ai.get("message", ""))}</p>
  </section>

  <section class="card">
    <h2>Use this sample in the full app</h2>
    <p>Download the <a href="{e(workspace_name)}" download>workspace file for this report</a>
      ({e(workspace_name)}). In the full app, choose it under "Or restore a saved analysis" to see the
      complete report in the app's own interface. Restoring runs in your browser only: nothing is
      uploaded and nothing is re-scanned.</p>
  </section>

  <footer class="muted">Source: <a href="{SOURCE}">github.com/Surya97141/gbmMAIRA</a></footer>
</main>
</body>
</html>
"""


def build(out: Path, site: Path = SITE) -> None:
    config = json.loads((site / "config.json").read_text())
    app_url = validate_app_url(config.get("app_url"))
    template = (site / "index.html").read_text()
    if template.count(CTA_MARKER) != 1:
        raise ValueError(f"index.html must contain {CTA_MARKER} exactly once")
    samples = sorted((site / "sample").glob("*.json"))
    if len(samples) != 1:
        raise ValueError("site/sample/ must contain exactly one workspace file")
    ws = json.loads(samples[0].read_text())
    if ws.get("format") != "maira-workspace":
        raise ValueError(f"{samples[0].name} is not a MAIRA workspace file")

    if out.exists():
        shutil.rmtree(out)
    (out / "sample").mkdir(parents=True)
    (out / "index.html").write_text(
        template.replace(CTA_MARKER, app_cta(app_url, str(config.get("app_host", "free host")))))
    shutil.copy2(site / "style.css", out / "style.css")
    shutil.copy2(samples[0], out / "sample" / samples[0].name)
    (out / "sample" / "index.html").write_text(sample_page(ws, samples[0].name))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    build(ap.parse_args(argv).out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
