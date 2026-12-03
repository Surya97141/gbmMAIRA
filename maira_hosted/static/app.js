"use strict";
// All report data is inserted with textContent — never innerHTML — so
// repository-derived strings cannot inject markup or script.

const $ = (id) => document.getElementById(id);

function el(tag, opts = {}, children = []) {
  const n = document.createElement(tag);
  if (opts.cls) n.className = opts.cls;
  if (opts.text !== undefined && opts.text !== null) n.textContent = String(opts.text);
  for (const c of children) if (c) n.appendChild(c);
  return n;
}

function evidenceList(items) {
  const ul = el("ul", { cls: "ev" });
  for (const e of items || []) {
    const li = el("li");
    li.appendChild(el("span", { cls: "path", text: e.path }));
    if (e.detail) li.appendChild(document.createTextNode(" — " + e.detail));
    ul.appendChild(li);
  }
  return ul;
}

// Tells a reviewer which module produced a report section.
function sourceNote(modules) {
  return el("p", { cls: "src", text: "Produced by " + modules });
}

let aiConfig = null;

async function loadConfig() {
  try {
    const r = await fetch("/api/config");
    aiConfig = await r.json();
  } catch { aiConfig = { ai_available: false }; }
  if (aiConfig.scanning_available === false) {
    $("submit").disabled = true;
    showStatus(aiConfig.scanning_unavailable_reason || "Hosted scanning is disabled.", true);
  }
  const notice = $("ai-notice");
  if (aiConfig.ai_available) {
    // The list comes from the server and mirrors exactly what is sent.
    notice.replaceChildren(
      el("span", { text: `If you tick the box below, the following data extracted from the ` +
        `repository is sent to ${aiConfig.ai_provider} (model ${aiConfig.ai_model}) to generate ` +
        `clearly labelled, unverified hypotheses:` }),
      el("ul", {}, (aiConfig.ai_data_sent || []).map((t) => el("li", { text: t }))),
      el("span", { text: `Not sent: ${aiConfig.ai_data_not_sent}. Nothing is sent if the box is ` +
        `unticked or the project type is uncertain.` }));
    $("consent-text").textContent =
      `I agree that the data listed above may be sent to ${aiConfig.ai_provider} for AI hypotheses.`;
    $("consent-row").hidden = false;
  } else {
    notice.textContent =
      "AI hypotheses are unavailable on this server; no repository data is sent to an AI provider. " +
      "You will receive the deterministic, evidence-based report only.";
  }
}

function showStatus(text, isError = false) {
  const s = $("status");
  s.hidden = false;
  s.replaceChildren(el("p", { cls: isError ? "error" : "muted", text }));
}

let currentJob = null;

async function poll(id) {
  currentJob = id;
  $("cancel").hidden = false;
  $("ws-file").disabled = true;
  try { await pollLoop(id); } finally {
    currentJob = null; $("cancel").hidden = true; $("ws-file").disabled = false;
  }
}

async function pollLoop(id) {
  for (let i = 0; i < 400; i++) {
    const r = await fetch(`/api/jobs/${encodeURIComponent(id)}`);
    const job = await r.json();
    if (!r.ok) { showStatus(job.error?.message || "Job not found.", true); return; }
    if (job.status === "done") { $("status").hidden = true; openSession(job.report, "analysis"); return; }
    if (job.status === "failed") { showStatus(`Analysis failed: ${job.error?.message}`, true); return; }
    if (job.status === "cancelled") { showStatus("Analysis cancelled.", true); return; }
    showStatus(`Status: ${job.status} — ${job.stage}…`);
    await new Promise((res) => setTimeout(res, 2000));
  }
  showStatus("Timed out waiting for the analysis.", true);
}

// The report on screen and the user's notes/next-step states for it. Lives
// only in this page; the workspace file is the way to keep it.
// origin: "analysis" (just produced by this server) or "restored" (from a file).
let session = null;

function clearSession() {
  session = null;
  $("report").hidden = true;
  $("workspace").hidden = true;
}

function openSession(report, origin, ws = null) {
  session = { report, origin, exportedAt: ws ? ws.exported_at : null,
              done: ws ? ws.next_steps.map((s) => s.done) : report.next_steps.map(() => false) };
  $("ws-notes").value = ws ? ws.notes : "";
  const repo = report.repository;
  const panel = $("workspace");
  panel.className = origin === "restored" ? "card workspace restored" : "card workspace";
  $("ws-origin").textContent = origin === "restored"
    ? `Restored from a saved workspace file exported ${ws.exported_at}. This is the saved report for ` +
      `commit ${repo.commit_sha}, analyzed ${repo.analyzed_at}. It was not re-checked: no new analysis ` +
      `ran and the repository may have changed since. To check the repository as it is now, use ` +
      `\u201cAnalyze this repository again\u201d, which fills in the form so you can start a new analysis on the server.`
    : `New analysis of commit ${repo.commit_sha}, completed ${repo.analyzed_at}.`;
  $("ws-reanalyze").hidden = origin !== "restored" || aiConfig?.scanning_available === false;
  renderReport(report, origin);
  panel.hidden = false;
}

function renderReport(rep, origin = "analysis") {
  const root = $("report");
  root.hidden = false;
  root.replaceChildren();
  const repo = rep.repository;
  root.appendChild(el("h2", { text: (origin === "restored" ? "Saved report (restored, not re-checked): "
    : "Report: ") + `${repo.owner}/${repo.name}` }));
  root.appendChild(el("p", { cls: "muted",
    text: `Commit ${repo.commit_sha} (${repo.ref_resolved}) · ${rep.inventory.file_count} files · analyzed ${repo.analyzed_at}` }));
  root.appendChild(el("p", { cls: "muted", text: rep.scope_notice }));
  root.appendChild(el("div", { cls: "card guide" }, [
    el("h2", { text: "How to read this report" }),
    el("ul", {}, [
      el("li", { text: "\u201cObserved\u201d sections list what was read from the cited files in this commit." }),
      el("li", { text: "\u201cNot found\u201d means nothing was found in the places listed as searched. " +
        "The item may still exist somewhere else." }),
      el("li", { text: "Gaps and next steps come from fixed rules applied to that evidence, not from a person or an AI." }),
      el("li", { text: "AI hypotheses, when present, are unverified suggestions and are kept separate." }),
      el("li", { text: "No section shows that the project runs or that its results reproduce." }),
    ]),
  ]));
  if (rep.truncated) root.appendChild(el("p", { cls: "error", text: "Report truncated to fit the output size limit." }));

  // Project type
  const pt = rep.project_type;
  const ptCard = el("div", { cls: "card" });
  ptCard.appendChild(el("h2", { text: "Observed: project type" }));
  ptCard.appendChild(el("p", {}, [
    el("strong", { text: pt.label + (pt.task ? ` · ${pt.task}` : "") }),
    document.createTextNode(`  confidence ${pt.confidence} (${pt.confidence_score})`),
  ]));
  if (pt.domains.length) ptCard.appendChild(el("p", { text: "Domain signals: " + pt.domains.join(", ") }));
  ptCard.appendChild(el("p", { cls: "muted", text: pt.explanation }));
  if (pt.limited_mode) ptCard.appendChild(el("p", { cls: "error",
    text: "Limited artifact summary: paradigm-specific advice is withheld because the type is uncertain." }));
  ptCard.appendChild(evidenceList(pt.signals.map((s) => ({ path: s.path, detail: `${s.detail} → ${s.supports}` }))));
  ptCard.appendChild(sourceNote("maira_hosted/classify.py"));
  root.appendChild(ptCard);

  // Observed results
  const res = el("div", { cls: "card" });
  res.appendChild(el("h2", { text: "Observed: experiments and metrics" }));
  if (!rep.observed.result_files.length) res.appendChild(el("p", { text: "Not found: no result files with parseable metrics." }));
  for (const rf of rep.observed.result_files) {
    res.appendChild(el("h3", {}, [el("span", { cls: "path", text: rf.path }),
      document.createTextNode(` (${rf.format}${rf.rows != null ? `, ${rf.rows} rows` : ""})`)]));
    if (rf.error) { res.appendChild(el("p", { cls: "error", text: rf.error })); continue; }
    if (rf.metric_fields.length) res.appendChild(el("p", { text: "Metric fields: " + rf.metric_fields.join(", ") }));
    if (rf.observations.length) {
      const t = el("table");
      t.appendChild(el("tr", {}, ["Field", "Kind", "Value", "Context"].map((h) => el("th", { text: h }))));
      for (const o of rf.observations) {
        t.appendChild(el("tr", {}, [el("td", { cls: "path", text: o.field }), el("td", { text: o.kind }),
          el("td", { text: o.value }), el("td", { text: o.context || "" })]));
      }
      res.appendChild(t);
    }
    for (const n of rf.notes) res.appendChild(el("p", { cls: "muted", text: n }));
  }
  if (rep.observed.facts.length) {
    res.appendChild(el("h3", { text: "Recorded facts" }));
    res.appendChild(evidenceList(rep.observed.facts.map((f) => ({ path: f.path, detail: `${f.field} = ${f.value}` }))));
  }
  const arts = rep.inventory.model_artifacts_metadata_only;
  if (arts.length) {
    res.appendChild(el("h3", { text: "Model artifacts (metadata only — never loaded)" }));
    res.appendChild(evidenceList(arts.map((a) => ({ path: a.path, detail: `${a.bytes} bytes` }))));
  }
  res.appendChild(sourceNote("maira_hosted/extract.py"));
  root.appendChild(res);

  // Reproducibility
  const rc = el("div", { cls: "card" });
  rc.appendChild(el("h2", { text: "Observed: reproducibility checks" }));
  for (const c of rep.reproducibility) {
    rc.appendChild(el("h3", {}, [el("span", { cls: `badge ${c.status}`, text: c.status.replace("_", " ") }),
      document.createTextNode(" " + c.title)]));
    if (c.evidence.length) rc.appendChild(evidenceList(c.evidence));
    else rc.appendChild(el("p", { cls: "muted", text: `Not found. Searched: ${c.searched}` }));
  }
  rc.appendChild(sourceNote("maira_hosted/checks.py"));
  root.appendChild(rc);

  // Gaps + next steps
  const gc = el("div", { cls: "card" });
  gc.appendChild(el("h2", { text: "Evidence-based gaps" }));
  if (!rep.gaps.length) gc.appendChild(el("p", { text: "No gaps identified from the available evidence." }));
  for (const g of rep.gaps) { gc.appendChild(el("p", { text: g.statement })); gc.appendChild(evidenceList(g.evidence)); }
  gc.appendChild(el("h2", { text: "Suggested next steps (rule-based)" }));
  const ol = el("ol", { cls: "steps-done" });
  rep.next_steps.forEach((s, i) => {
    const box = el("input");
    box.type = "checkbox";
    box.id = `step-${i}`;
    box.checked = Boolean(session?.done[i]);
    box.addEventListener("change", () => { if (session) session.done[i] = box.checked; });
    const label = el("label", { text: s.text });
    label.htmlFor = box.id;
    ol.appendChild(el("li", {}, [box, label]));
  });
  gc.appendChild(ol);
  gc.appendChild(sourceNote("maira_hosted/checks.py"));
  root.appendChild(gc);

  // Skipped
  const sk = rep.skipped;
  const skc = el("div", { cls: "card" });
  skc.appendChild(el("h2", { text: "Not analyzed" }));
  const items = [
    ["Symlinks (not followed)", sk.symlinks_not_followed],
    ["Git LFS pointers (not fetched)", sk.git_lfs_pointers_not_fetched],
    ["Submodules (not followed)", sk.submodules_not_followed],
    ["Large files (metadata only)", sk.metadata_only_large_files],
  ];
  let any = false;
  for (const [label, list] of items) if (list.length) {
    any = true; skc.appendChild(el("h3", { text: label }));
    skc.appendChild(evidenceList(list.map((p) => ({ path: p }))));
  }
  if (!any) skc.appendChild(el("p", { cls: "muted", text: "Nothing was skipped." }));
  skc.appendChild(sourceNote("maira_hosted/fetcher.py and maira_hosted/analyze.py"));
  root.appendChild(skc);

  // AI
  const ai = rep.ai;
  const aic = el("div", { cls: "card ai" });
  aic.appendChild(el("h2", { text: "AI hypotheses (unverified)" }));
  aic.appendChild(el("p", { cls: "muted", text: ai.notice }));
  if (ai.message) aic.appendChild(el("p", { text: ai.message }));
  for (const h of ai.hypotheses) {
    aic.appendChild(el("p", { text: h.text }));
    aic.appendChild(evidenceList(h.cited_paths.map((p) => ({ path: p, detail: h.cited_fields.join(", ") }))));
  }
  if (ai.status === "ok" && !ai.hypotheses.length) aic.appendChild(el("p", { text: "No grounded hypotheses were produced." }));
  aic.appendChild(sourceNote("maira_hosted/ai.py (grounding validator)"));
  root.appendChild(aic);
}

$("job-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = $("submit");
  btn.disabled = true;
  clearSession();
  try {
    const body = { url: $("url").value.trim(), ref: $("ref").value.trim() || null,
                   ai_consent: Boolean(aiConfig?.ai_available && $("consent").checked) };
    const r = await fetch("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) {
      const msg = data.error?.message || (Array.isArray(data.detail) ? "Invalid input." : "Request failed.");
      showStatus(msg, true);
      return;
    }
    await poll(data.id);
  } catch {
    showStatus("Network error.", true);
  } finally {
    btn.disabled = false;
  }
});

$("cancel").addEventListener("click", async () => {
  if (!currentJob) return;
  try { await fetch(`/api/jobs/${encodeURIComponent(currentJob)}`, { method: "DELETE" }); } catch {}
});

$("ws-download").addEventListener("click", () => {
  if (!session) return;
  const W = window.MairaWorkspace;
  let text, ws;
  try {
    ws = W.buildWorkspace(session.report, $("ws-notes").value, session.done);
    text = W.serializeWorkspace(ws);
  } catch (e) {
    showStatus(e instanceof W.WorkspaceError ? e.message : "Could not build the workspace file.", true);
    return;
  }
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = el("a");
  a.href = url;
  a.download = W.workspaceFilename(ws);
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
});

// Restoring reads the file locally and renders it; it never calls the job API.
$("ws-file").addEventListener("change", async (ev) => {
  const input = ev.target;
  const file = input.files && input.files[0];
  input.value = "";
  if (!file || currentJob) return;
  const W = window.MairaWorkspace;
  // A rejected file must not discard the report, notes or ticks already on screen.
  const kept = () => (session ? " The report already on screen was kept." : "");
  let ws;
  try {
    if (file.size > W.MAX_WORKSPACE_BYTES) throw new W.WorkspaceError("The file is larger than the 2 MiB limit for workspace files.");
    ws = W.parseWorkspace(await file.text());
  } catch (e) {
    showStatus("Could not restore workspace: " +
      (e instanceof W.WorkspaceError ? e.message : "the file could not be read.") + kept(), true);
    return;
  }
  const prev = session && { report: session.report, origin: session.origin,
    ws: { notes: $("ws-notes").value, exported_at: session.exportedAt,
          next_steps: session.done.map((done) => ({ done })) } };
  try {
    openSession(ws.report, "restored", ws);
    $("status").hidden = true;
  } catch {
    clearSession();
    if (prev) openSession(prev.report, prev.origin, prev.ws);
    showStatus("Could not restore workspace: the report in this file could not be displayed." + kept(), true);
  }
});

$("ws-reanalyze").addEventListener("click", () => {
  if (!session) return;
  const repo = session.report.repository;
  $("url").value = repo.url;
  $("ref").value = typeof repo.ref_requested === "string" ? repo.ref_requested : "";
  showStatus("The form now holds this repository. Review the AI consent choice and select " +
    "\u201cAnalyze repository\u201d to run a new analysis on the server.");
  $("url").focus();
});

loadConfig();
