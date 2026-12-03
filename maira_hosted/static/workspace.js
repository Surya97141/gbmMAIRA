"use strict";
// Portable MAIRA workspace files: build, serialize and validate.
//
// A workspace is a JSON file the user downloads after an analysis and can open
// again later. It is a saved copy: restoring one never contacts the server,
// re-checks the repository, or resumes any analysis. Validation here is strict
// because imported files are untrusted; app.js still renders every value with
// textContent only.
(function (root) {
  const FORMAT = "maira-workspace";
  const FORMAT_VERSION = 1;
  const SUPPORTED_REPORT_SCHEMAS = ["1"];
  const MAX_WORKSPACE_BYTES = 2 * 1024 * 1024;
  const MAX_NOTES_CHARS = 20000;
  const CHECK_STATUSES = ["found", "partial", "not_found"];
  const TOP_KEYS = ["format", "format_version", "exported_at", "repository", "analyzed_at",
    "report_schema_version", "notes", "next_steps", "report"];

  class WorkspaceError extends Error {}

  const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const isStr = (v) => typeof v === "string";
  const fail = (msg) => { throw new WorkspaceError(msg); };
  const need = (cond, what) => { if (!cond) fail(`Invalid workspace: ${what}.`); };
  const byteLength = (s) => new TextEncoder().encode(s).length;

  function strArray(v, what) {
    need(Array.isArray(v) && v.every(isStr), `${what} must be a list of strings`);
  }

  function objArray(v, what, check) {
    need(Array.isArray(v) && v.every(isObj), `${what} must be a list of objects`);
    if (check) v.forEach((item, i) => check(item, `${what}[${i}]`));
  }

  const evidence = (v, what) => objArray(v, what);

  // Checks every field renderReport dereferences, so a crafted file cannot
  // break rendering half-way or smuggle unexpected values into class names.
  function validateReport(rep) {
    need(isObj(rep), "report must be an object");
    need(SUPPORTED_REPORT_SCHEMAS.includes(rep.schema_version),
      `unsupported report schema version ${JSON.stringify(rep.schema_version)}`);
    const repo = rep.repository;
    need(isObj(repo), "report.repository missing");
    for (const k of ["url", "owner", "name", "ref_resolved", "commit_sha", "analyzed_at"]) {
      need(isStr(repo[k]) && repo[k].length > 0, `report.repository.${k} missing`);
    }
    need(/^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo.url),
      "report.repository.url is not a github.com repository URL");
    need(/^[0-9a-f]{40}$/.test(repo.commit_sha), "report.repository.commit_sha is not a commit SHA");
    need(!Number.isNaN(Date.parse(repo.analyzed_at)), "report.repository.analyzed_at is not a timestamp");
    need(isStr(rep.scope_notice), "report.scope_notice missing");

    const inv = rep.inventory;
    need(isObj(inv) && Number.isInteger(inv.file_count) && inv.file_count >= 0,
      "report.inventory.file_count missing");
    evidence(inv.model_artifacts_metadata_only, "report.inventory.model_artifacts_metadata_only");

    const pt = rep.project_type;
    need(isObj(pt) && isStr(pt.label) && isStr(pt.explanation) && typeof pt.limited_mode === "boolean",
      "report.project_type is incomplete");
    strArray(pt.domains, "report.project_type.domains");
    evidence(pt.signals, "report.project_type.signals");

    const obs = rep.observed;
    need(isObj(obs), "report.observed missing");
    objArray(obs.result_files, "report.observed.result_files", (rf, w) => {
      need(isStr(rf.path), `${w}.path missing`);
      if (rf.error) return;
      strArray(rf.metric_fields, `${w}.metric_fields`);
      objArray(rf.observations, `${w}.observations`);
      strArray(rf.notes, `${w}.notes`);
    });
    evidence(obs.facts, "report.observed.facts");

    objArray(rep.reproducibility, "report.reproducibility", (c, w) => {
      need(CHECK_STATUSES.includes(c.status), `${w}.status is not a known status`);
      need(isStr(c.title), `${w}.title missing`);
      evidence(c.evidence, `${w}.evidence`);
    });
    objArray(rep.gaps, "report.gaps", (g, w) => {
      need(isStr(g.statement), `${w}.statement missing`);
      evidence(g.evidence, `${w}.evidence`);
    });
    objArray(rep.next_steps, "report.next_steps", (s, w) => need(isStr(s.text), `${w}.text missing`));

    const sk = rep.skipped;
    need(isObj(sk), "report.skipped missing");
    for (const k of ["symlinks_not_followed", "git_lfs_pointers_not_fetched",
      "submodules_not_followed", "metadata_only_large_files"]) strArray(sk[k], `report.skipped.${k}`);

    const ai = rep.ai;
    need(isObj(ai) && isStr(ai.status) && isStr(ai.notice), "report.ai is incomplete");
    objArray(ai.hypotheses, "report.ai.hypotheses", (h, w) => {
      need(isStr(h.text), `${w}.text missing`);
      strArray(h.cited_paths, `${w}.cited_paths`);
      strArray(h.cited_fields, `${w}.cited_fields`);
    });
  }

  // Only the analysis report (exactly as the server returned it), its
  // provenance, and the user's own notes and checkboxes are written. Server
  // configuration, consent choices and credentials are never part of it.
  function buildWorkspace(report, notes, done, now = new Date()) {
    validateReport(report);
    const repo = report.repository;
    return {
      format: FORMAT,
      format_version: FORMAT_VERSION,
      exported_at: now.toISOString(),
      repository: { url: repo.url, ref_resolved: repo.ref_resolved, commit_sha: repo.commit_sha },
      analyzed_at: repo.analyzed_at,
      report_schema_version: report.schema_version,
      notes: String(notes || "").slice(0, MAX_NOTES_CHARS),
      next_steps: report.next_steps.map((s, i) => ({ text: s.text, done: Boolean(done && done[i]) })),
      report,
    };
  }

  function serializeWorkspace(ws) {
    const text = JSON.stringify(ws, null, 2) + "\n";
    if (byteLength(text) > MAX_WORKSPACE_BYTES) {
      fail("This workspace is larger than the 2 MiB limit for workspace files, so it cannot be exported.");
    }
    return text;
  }

  function parseWorkspace(text) {
    if (!isStr(text) || byteLength(text) > MAX_WORKSPACE_BYTES) {
      fail("The file is larger than the 2 MiB limit for workspace files.");
    }
    let ws;
    try { ws = JSON.parse(text); } catch { fail("The file is not valid JSON."); }
    need(isObj(ws), "expected a JSON object");
    need(ws.format === FORMAT, "this is not a MAIRA workspace file");
    need(ws.format_version === FORMAT_VERSION,
      `unsupported workspace format version ${JSON.stringify(ws.format_version)} ` +
      `(this page reads version ${FORMAT_VERSION})`);
    const extra = Object.keys(ws).filter((k) => !TOP_KEYS.includes(k));
    need(extra.length === 0, `unexpected fields: ${extra.slice(0, 5).join(", ")}`);
    need(isStr(ws.exported_at) && !Number.isNaN(Date.parse(ws.exported_at)), "exported_at is not a timestamp");
    validateReport(ws.report);
    const repo = ws.report.repository;
    need(isObj(ws.repository) && ws.repository.url === repo.url &&
      ws.repository.commit_sha === repo.commit_sha && ws.repository.ref_resolved === repo.ref_resolved,
      "repository does not match the report");
    need(ws.analyzed_at === repo.analyzed_at, "analyzed_at does not match the report");
    need(ws.report_schema_version === ws.report.schema_version,
      "report_schema_version does not match the report");
    need(isStr(ws.notes) && ws.notes.length <= MAX_NOTES_CHARS,
      `notes must be text of at most ${MAX_NOTES_CHARS} characters`);
    objArray(ws.next_steps, "next_steps", (s, w) => need(typeof s.done === "boolean", `${w}.done must be true or false`));
    need(ws.next_steps.length === ws.report.next_steps.length &&
      ws.next_steps.every((s, i) => s.text === ws.report.next_steps[i].text),
      "next_steps do not match the report's suggested next steps");
    return ws;
  }

  function workspaceFilename(ws) {
    const safe = (s) => s.replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 60);
    const r = ws.report.repository;
    return `maira-workspace-${safe(r.owner)}-${safe(r.name)}-${r.commit_sha.slice(0, 7)}.json`;
  }

  const api = { FORMAT, FORMAT_VERSION, SUPPORTED_REPORT_SCHEMAS, MAX_WORKSPACE_BYTES, MAX_NOTES_CHARS,
    WorkspaceError, validateReport, buildWorkspace, serializeWorkspace, parseWorkspace, workspaceFilename };
  if (typeof module === "object" && module.exports) module.exports = api;
  root.MairaWorkspace = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
