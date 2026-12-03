"use strict";
// Runs the real static UI scripts (workspace.js + app.js) against a minimal
// fake DOM so pytest can check workspace export/import without a browser.
// Usage: node ui_harness.js <static_dir> <scenario> <report.json> [workspace-file]
// Prints one JSON object with the observations for the scenario.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const [staticDir, scenario, reportPath, filePath] = process.argv.slice(2);
const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));
const htmlSets = [];

class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.listeners = {};
    this.hidden = false; this.disabled = false; this.checked = false;
    this.value = ""; this.className = ""; this.id = ""; this._text = "";
  }
  set innerHTML(v) { htmlSets.push(String(v)); throw new Error("innerHTML is forbidden"); }
  set outerHTML(v) { htmlSets.push(String(v)); throw new Error("outerHTML is forbidden"); }
  insertAdjacentHTML(_p, v) { htmlSets.push(String(v)); throw new Error("insertAdjacentHTML is forbidden"); }
  set textContent(v) { this.children = []; this._text = String(v); }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  appendChild(c) { this.children.push(c); c.parent = this; return c; }
  replaceChildren(...cs) { this.children = []; this._text = ""; cs.forEach((c) => this.appendChild(c)); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  dispatch(type, extra = {}) {
    const ev = { target: this, preventDefault() {}, ...extra };
    return Promise.all((this.listeners[type] || []).map((fn) => fn(ev)));
  }
  click() { if (this.tagName === "A") clicked.push({ href: this.href, download: this.download }); return this.dispatch("click"); }
  focus() {}
  find(pred) {
    if (pred(this)) return [this];
    return this.children.flatMap((c) => (c instanceof FakeElement ? c.find(pred) : []));
  }
}
class FakeText { constructor(t) { this._t = String(t); } get textContent() { return this._t; } }

const byId = {};
const clicked = [];
const blobs = {};
const fetches = [];
const document = {
  body: new FakeElement("body"),
  getElementById: (id) => (byId[id] ||= Object.assign(new FakeElement("div"), { id })),
  createElement: (t) => new FakeElement(t),
  createTextNode: (t) => new FakeText(t),
};
// Start each element as index.html does, so initially hidden sections stay hidden.
for (const m of fs.readFileSync(path.join(staticDir, "index.html"), "utf8").matchAll(/<[a-z]+\b[^>]*>/g)) {
  const id = /\bid="([\w-]+)"/.exec(m[0]);
  if (id) document.getElementById(id[1]).hidden = /\shidden(\s|>)/.test(m[0]);
}
let blobCount = 0;
class Blob { constructor(parts) { this._text = parts.join(""); } }
const URL_ = {
  createObjectURL: (b) => { const u = `blob:fake/${++blobCount}`; blobs[u] = b._text; return u; },
  revokeObjectURL: () => {},
};

let jobPolls = 0;
async function fetch(url, opts = {}) {
  fetches.push({ url, method: opts.method || "GET", body: opts.body || null });
  const reply = (status, body) => ({ ok: status < 400, status, json: async () => body });
  if (url === "/api/config") return reply(200, { scanning_available: true, ai_available: false });
  if (url === "/api/jobs" && opts.method === "POST") return reply(202, { id: "job1", status: "queued" });
  if (url.startsWith("/api/jobs/")) {
    jobPolls++;
    return reply(200, { id: "job1", status: "done", stage: "done", report });
  }
  return reply(404, {});
}

const ctx = vm.createContext({
  document, fetch, Blob, URL: URL_, TextEncoder, console,
  setTimeout: (fn, ms) => setTimeout(fn, Math.min(ms, 1)),
});
ctx.window = ctx;
for (const f of ["workspace.js", "app.js"]) {
  vm.runInContext(fs.readFileSync(path.join(staticDir, f), "utf8"), ctx, { filename: f });
}
const $ = document.getElementById;
const tick = () => new Promise((r) => setTimeout(r, 5));

function fakeFile(text, size) {
  return { size: size ?? Buffer.byteLength(text), text: async () => text };
}

function snapshot() {
  const boxes = $("report").find((e) => e.tagName === "INPUT" && e.type === "checkbox");
  return {
    report_hidden: $("report").hidden,
    workspace_hidden: $("workspace").hidden,
    report_text: $("report").textContent,
    origin_text: $("ws-origin").textContent,
    status_text: $("status").hidden ? "" : $("status").textContent,
    notes: $("ws-notes").value,
    step_states: boxes.map((b) => b.checked),
    reanalyze_hidden: $("ws-reanalyze").hidden,
    status_classes: $("report").find((e) => /\bbadge\b/.test(e.className)).map((e) => e.className),
  };
}

async function analyzeThenExport() {
  $("url").value = report.repository.url;
  await $("job-form").dispatch("submit");
  await tick();
  const boxes = $("report").find((e) => e.tagName === "INPUT" && e.type === "checkbox");
  if (boxes.length) { boxes[0].checked = true; await boxes[0].dispatch("change"); }
  $("ws-notes").value = "Seed sweep planned.\n<script>alert(1)</script>";
  await $("ws-download").dispatch("click");
  const last = clicked[clicked.length - 1];
  return { after_analysis: snapshot(), download: last || null, exported: last ? blobs[last.href] : null };
}

async function restore(text, size) {
  $("ws-file").files = [fakeFile(text, size)];
  await $("ws-file").dispatch("change");
  await tick();
  return snapshot();
}

(async () => {
  await tick(); // let loadConfig() finish
  let out = {};
  if (scenario === "export") {
    out = await analyzeThenExport();
  } else if (scenario === "restore") {
    out = { restored: await restore(fs.readFileSync(filePath, "utf8")) };
    await $("ws-reanalyze").dispatch("click");
    out.form_after_reanalyze = { url: $("url").value, ref: $("ref").value, status: $("status").textContent };
  } else if (scenario === "restore-oversized-size") {
    out = { restored: await restore("{}", 3 * 1024 * 1024) };
  } else if (scenario === "analyze-then-invalid") {
    await analyzeThenExport();
    out = { restored: await restore(fs.readFileSync(filePath, "utf8")) };
  } else if (scenario === "restore-invalid") {
    out = { restored: await restore(fs.readFileSync(filePath, "utf8")) };
  } else {
    throw new Error("unknown scenario " + scenario);
  }
  out.fetches = fetches;
  out.job_polls = jobPolls;
  out.html_sets = htmlSets;
  process.stdout.write(JSON.stringify(out));
})().catch((e) => { process.stderr.write(String(e.stack || e)); process.exit(1); });
