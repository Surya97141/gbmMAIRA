<img src="maira/gbmlg.jpeg" width="720" alt="MAIRA — Point · Scan · Discover · Build"/>

# MAIRA — ML Agentic Intelligence for Research Automation

MAIRA helps machine-learning researchers and students see what their experiments
already show and what is still missing: absent baselines, single-seed results,
undocumented hyperparameters and similar reproducibility gaps. It works from the files a
project already has (folders, result CSV/JSON/NPZ files, checkpoints), so the project
doesn't need extra logging code or tracking accounts.

## Try MAIRA

Two ways to evaluate MAIRA. They complement each other: one is a quick look, the other is
the complete app.

| | **Quick online demo** | **Run the full app locally in a VM** |
|---|---|---|
| Choose it if | you have two minutes and want to see what MAIRA produces | you want to use the complete app yourself, reproducibly, on any public repository |
| What you get | Landing page + a **recorded** sample report; later, a link to the live app | The full FastAPI app and UI: real scans, cancellation, workspace save/restore |
| Status | **Not live.** No online app or landing page has been deployed yet | Documented step by step for VirtualBox and VMware |
| Cost | $0 (planned: GitHub Pages + Render free tier) | $0 (VirtualBox, or VMware Workstation/Fusion Pro, + Ubuntu) |

Either way, MAIRA **analyzes** a repository's files. It never executes the repository's
code, installs its dependencies, runs its notebooks or loads its model files.

### Quick online demo

**There is no live URL yet.** The full app is not deployed, and the landing page is not
published. No online feature has been tested against a live service.

* **What exists today:** the landing page and sample walkthrough in `site/`. Build it
  locally with `python site/build_site.py --out _site` and open `_site/index.html`. It
  explains the project and walks through a **recorded** report for
  `DLR-RM/rl-baselines3-zoo` (commit `d802099`, 2026-12-04). It is labelled as a
  sample, not a live scan.
* **Next step (owner):** publish the landing page with GitHub Pages and deploy the full
  app to a Render free web service. The [setup steps](docs/DEMO_HOSTING.md#setup-steps-owner-only-none-of-these-has-been-done)
  need the owner's accounts. Once both are deployed and verified, their URLs go here.
* **What to expect once live:** after 15 idle minutes the app sleeps, and the first
  visit takes about a minute or more to wake it. It has 0.1 CPU, so scans run one at a
  time. AI hypotheses are off. Reports are lost when the service restarts, so download
  the workspace file to keep one. Details are in
  [$0 hosting plan](#0-hosting-plan-limits-and-data-handling) below.

### Run the full app locally in a VM

Step-by-step guide: **[docs/VM_SETUP.md](docs/VM_SETUP.md)** (VirtualBox or VMware).
There is **no prebuilt VM image**: you create an Ubuntu Server 24.04 VM and install
MAIRA in it.

1. Create a VM: 2 vCPUs, 4 GB RAM, 20 GB disk, NAT networking. Install Ubuntu Server
   24.04 LTS.
2. In the VM: `sudo apt install -y docker.io docker-buildx git`, clone this repository,
   then `sudo docker build -f Dockerfile.hosted -t maira-hosted .`
3. Start it: `sudo docker run -d --name maira --read-only --tmpfs /tmp:size=256m
   --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --memory 2560m
   --cpus 2 -p 8000:8000 maira-hosted`. A Python venv route without Docker is in the
   guide.
4. Forward host `127.0.0.1:8000` to guest port 8000 (VirtualBox), or open the guest's IP
   (VMware). Then browse to <http://127.0.0.1:8000>.
5. Paste `https://github.com/DLR-RM/rl-baselines3-zoo` and choose **Analyze
   repository**.
6. Stop it with `sudo docker stop maira`, and start it again with `sudo docker start
   maira`.

The guest commands were tested in a clean Ubuntu 24.04 userland; an actual
VirtualBox/VMware VM was not. The guide lists exactly what was tested.

### Try it in under a minute (once the app is running)

1. Open the app (<http://127.0.0.1:8000> in the VM setup above, or the
   [Quick start](#quick-start) on any Linux machine).
2. Paste `https://github.com/DLR-RM/rl-baselines3-zoo`, a public reinforcement-learning
   repository. A scan took 4 s with full CPU and 41 s in a container limited to 0.1 CPU.
3. Read the report: project type with the files behind it, reproducibility checks
   (found / not found and where it searched), gaps and next steps.
4. Optionally add notes and choose **Download workspace**. You can restore the file later
   in the browser, with no new scan. The sample's workspace file (`site/sample/*.json`)
   can be restored the same way.

### What the hosted app does and does not do

* **Does:** fetch a public github.com repository at one pinned commit, extract evidence
  from metric files and Python/notebook syntax trees, classify the project with cited
  signals, check reproducibility evidence, list gaps and next steps, and save or
  restore workspaces. It also cancels scans and shows what was not analyzed.
* **Does not:** execute, install or import repository code, run notebooks or load
  model files. It analyzes files; it never runs them. It doesn't verify that results
  reproduce, accept private repositories or other hosts, or keep reports for you.
* **In the planned free demo:** every feature above is enabled. AI hypotheses are off
  (no provider or key is configured).
* **In the VM setup:** all of the above. AI is off unless you configure a provider
  ([HOSTED.md](docs/HOSTED.md#environment-variables)).

### $0 hosting plan, limits and data handling

Details, sources (checked 2026-12-04) and local measurements are in
[docs/DEMO_HOSTING.md](docs/DEMO_HOSTING.md).

* **Hosts:** GitHub Pages for the landing page and a Render free web service for the
  full app, both on provider-supplied URLs (`*.github.io`, `*.onrender.com`).
  Hugging Face Docker Spaces were ruled out because creating one now needs a paid
  plan. Fly.io, Cloud Run and others need a card or billing account.
* **Availability:** Render spins the service down after 15 idle minutes. The next
  visit waits about a minute for Render, plus about 25 s of app start-up. Render may
  restart free services at any time, and 750 free instance hours per month cover one
  service.
* **Resources:** 0.1 CPU and 512 MB. One scan runs at a time and others queue. Very
  large repositories can hit the 150 s hard limit. Each scan still runs in its own
  resource-limited worker process. If the host can't apply those limits, scanning is
  disabled rather than run unisolated.
* **Rate limits:** the host's proxy headers are undocumented, so client IPs aren't
  trusted from them. Limits are then probably shared by all visitors: a site-wide
  cap of 20 analyses per hour in `render.yaml`.
* **Data handling** (from the code; the in-app privacy notice is a draft pending legal
  review):
  * Reports exist only in server memory. Anyone with the random job ID can open one
    for up to 1 hour, and all are lost on restart.
  * Downloaded repository files are deleted when the scan ends, including on cancel
    or timeout.
  * IP addresses are used only for in-memory rate limiting and are never stored with
    a report. The host's logs (and its proxy's) can contain IPs; their retention is
    set by the host.
  * Nothing is sent to any AI provider. No cookies, analytics or third-party scripts.

---

## What is in this repository

The repository contains **two separate tools**:

| | **Local CLI** (`maira/`) | **Hosted static analyzer** (`maira_hosted/`) |
|---|---|---|
| Input | A project folder on your own machine | A public GitHub repository URL (optional branch, tag or commit) |
| Runs | In your terminal | As a small web service (FastAPI) with a browser UI |
| AI | Required for `--scan`: Groq, Anthropic or Gemini API key, or a local Ollama model (no key) | Optional and off by default; when the server has a key, data is sent only if the user ticks a consent box |
| Writes files | Yes: reports, JSON summaries and generated experiment scripts (after you approve them) go into the scanned project | No; returns a JSON report shown in the browser |
| Executes project code | No | No |
| Status | Usable locally | Runs locally; **not deployed yet** (plan: [docs/DEMO_HOSTING.md](docs/DEMO_HOSTING.md)) |

> **Project status:** no public deployment exists yet, no license has been chosen
> (see [License](#license)), and no benchmark of analysis accuracy has been run.

---

## Quick start

### No-secrets demo: hosted analyzer on your machine (Linux, Python ≥ 3.12)

This path needs no API key. With no AI provider configured, the server produces only the
deterministic, evidence-based report and tells the user that AI is unavailable.

```bash
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
python -m venv .venv-hosted && . .venv-hosted/bin/activate
pip install -r requirements-hosted.txt
uvicorn maira_hosted.app:create_app --factory --no-proxy-headers --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and paste the URL of any **public** GitHub ML repository.
The page explains each step. Each report section names the module that produced it, so
you can move from the result to the code. The server needs outbound access to
`api.github.com` and `codeload.github.com`. Scanning is disabled on non-Linux platforms
because the per-job resource limits depend on Linux.

### Local CLI

```bash
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
pip install -r requirements.txt          # dependencies only; run with python maira/cli.py
# or: pip install .                      # installs the `maira` command
python maira/cli.py --help
python maira/cli.py --about              # works without any provider
python maira/cli.py --scan /path/to/ml/project
```

On the first `--scan`, a setup wizard asks you to choose an LLM provider. It saves the
choice, including any API key **in plain text**, to `.config.json` next to the CLI code
(`maira/.config.json` in a source checkout; git-ignored).
Use `--reset` to choose again. To stay fully local with no key, install
[Ollama](https://ollama.com) and pick it in the wizard. Optional provider SDKs:
`pip install anthropic` or `pip install google-genai` (or `pip install ".[anthropic]"`
/ `".[gemini]"`).

---

## What a report verifies, and what it does not

Both tools perform **static analysis**: they read files and never run the project, install
its dependencies, execute notebooks or load model weights.

**A report can tell you:**
- which result files, metric fields and recorded values exist (hosted reports cite the
  exact path and commit SHA);
- whether common reproducibility signals were found. The hosted analyzer looks for
  declared and pinned dependencies, a fixed seed, reproduction instructions, tests, CI,
  dataset documentation and committed results. The CLI also scores multiple seed runs,
  baselines, evaluation episodes, checkpoints and evaluation logs;
- which gaps and next steps follow from fixed rules applied to that evidence.

**A report does not tell you:**
- that the code runs, installs, or reproduces its reported numbers;
- that recorded metrics are correct, or were produced by the code in the repository;
- anything about files that were skipped (large files, Git LFS objects, submodules and
  symlinks are listed as "not analyzed" in hosted reports).

"Not found" means MAIRA searched the listed places and found nothing. It does not prove
the item is missing. AI output, where enabled, is advice: the hosted analyzer labels it
"unverified" and drops any hypothesis that cites files, fields or numbers that aren't in
the evidence (see `maira_hosted/ai.py`).

---

## Saving and restoring a hosted analysis (workspace files)

The hosted analyzer keeps nothing for you between visits. To come back to a report, save
it as a **workspace file**:

1. After an analysis finishes, write notes in the **Workspace** panel and tick suggested
   next steps as you complete them.
2. Select **Download workspace (.json)**. The file holds the report exactly as the server
   returned it, the repository URL, the resolved ref and commit SHA, the analysis time,
   the report schema version, your notes and the next-step states. Its format is
   versioned (`"format": "maira-workspace"`, `"format_version": 1`).
3. Later, choose the file under **Or restore a saved analysis**. The page reads it in the
   browser and shows the saved report, notes and ticked steps.

Restoring is not a new analysis. It sends nothing to the server, starts no job, and does
not check the repository again, so the project may have changed since the saved commit.
The restored report is labelled as saved and not re-checked. To check the repository as it
is now, use **Analyze this repository again…**. It fills in the form, and you submit a new
analysis yourself, with the usual AI consent choice.

Limits:
- Nothing is saved automatically. Notes and ticks exist only in the open page until you
  download the workspace, and there is no syncing between devices or browsers.
- Files over 2 MiB, files that aren't valid JSON, unknown format or report schema
  versions, and files with missing or inconsistent required fields are rejected with
  an error. Imported content is shown as plain text only.
- A workspace file contains no API keys, server settings or repository files. It does
  contain the report's evidence: file paths, metric values and any AI hypotheses you
  consented to. Treat it like the report itself when you share it.
- Workspace files are not signed, so a restored file shows only what the file says. The
  page cannot confirm that the server produced it.
- Restoring does not continue or re-run any analysis, experiment or AI request.

---

## For reviewers: where to find the evidence

```bash
python -m venv .venv-test && . .venv-test/bin/activate
pip install -r requirements-hosted.txt pytest pandas
python -m pytest -c pytest.ini            # hosted analyzer + CLI regression tests
```

Without `pandas`, the two CLI tests that need it are skipped and the rest still run.

| Claim | Implementation | Tests |
|---|---|---|
| Only canonical public `github.com` URLs and safe refs are accepted | `maira_hosted/url_validation.py` | `tests/hosted/test_url_validation.py` |
| Private repos rejected; snapshot pinned to a commit; hostile archives bounded | `maira_hosted/fetcher.py` | `tests/hosted/test_fetcher.py`, `test_bounds.py` |
| Evidence is extracted without executing code; NPZ never unpickled | `maira_hosted/extract.py` | `tests/hosted/test_extract.py`, `tests/cli/test_npz_no_pickle.py` |
| Project type comes with cited signals; uncertain types fall back to limited mode | `maira_hosted/classify.py`, `checks.py` | `tests/hosted/test_classify_and_report.py` |
| AI output is consented, grounded and kept separate | `maira_hosted/ai.py` | `tests/hosted/test_ai_grounding.py`, `test_ai_enforcement.py` |
| Each scan runs in a resource-limited process; per-client rate limits | `maira_hosted/worker.py`, `jobs.py` | `tests/hosted/test_isolation.py`, `test_rate_limits.py` |
| Workspace export/import is validated, rendered as text and never calls the job API | `maira_hosted/static/workspace.js`, `static/app.js` | `tests/hosted/test_workspace.py` (needs `node`) |
| Deployment guide matches the code's settings | `docs/HOSTED.md`, `Dockerfile.hosted` | `tests/hosted/test_deployment_docs.py` |
| Privacy notice claims match the code (retention, logging, no cookies) | `maira_hosted/static/index.html` | `tests/hosted/test_privacy_notice.py` |
| VM guide matches the image, app flags and documented settings; README offers both paths | `docs/VM_SETUP.md`, `README.md` | `tests/hosted/test_vm_docs.py` |
| Landing page links only a configured app; sample is real, labelled and escaped; demo stays on the free plan with AI off | `site/`, `render.yaml` | `tests/hosted/test_site.py` |

The hosted architecture, isolation model, environment variables and production
requirements are in [docs/HOSTED.md](docs/HOSTED.md). The local CLI has only the NPZ
safety tests above; its analysis stages have no automated tests yet.

---

## Local CLI in more detail

### Pipeline

| Step | What happens | Module |
|------|-------------|--------|
| Scan | Walks the folder (skipping virtual environments) and finds result files, checkpoints and code | `scanner/project_scanner.py` |
| Parse | Reads up to 8 result files (NPZ, then CSV, then JSON) to keep LLM prompts small | `scanner/result_parser.py` |
| Classify | Keyword rules over folder names and result fields: RL / CV / NLP / tabular | `scanner/schema_detector.py` |
| Dependency graph | Blocks suggested experiments whose preconditions (baseline, seed, protocol) aren't met | `dependency_graph.py` |
| Hyperparameter map | Relates hyperparameter variants found in folder and file names to outcome changes | `hyperparam_map.py` |
| Curve diagnosis | Labels a training curve PLATEAUED / STILL_RISING / COLLAPSED / OSCILLATING / HEALTHY | `curve_diagnosis.py` |
| Reproducibility score | 10 checks, 14 points, grade A–F; reads `.py` files as text to look for seeds and eval settings | `reproducibility.py` |
| Dataset architect | Proposes train/val/test splits with a written justification | `dataset/dataset_architect.py` |
| Research advisor | Sends a summary to the chosen LLM for next-step recommendations | `advisor/llm_advisor.py` |
| Code writer | Drafts experiment scripts; nothing is saved until you approve | `runner/code_writer.py` |
| Auto-detect + memory | On later runs, notices new result files and records the change against the baseline | `auto_detect.py`, `memory.py` |

**Known limitations.** Project-type detection is keyword-based, not learned. Several
dependency-graph rules (baseline file names, latency sweeps) were written for the
author's reinforcement-learning project and may not apply elsewhere. LLM advice can be
wrong and is not checked against the evidence the way hosted AI output is.

**What the CLI writes.** It doesn't change your existing files. In the scanned project it
writes `maira_report.md`, `maira_research_advice.json` and `maira_dataset_decisions.json`
at the root. It also writes other `maira_*.json` summaries and approved scripts
(`maira/generated/`) under a `maira/` subfolder. Provider config (`.config.json`) and
cross-run memory (`.memory.json`) live next to the CLI's own code in `maira/`.

**What leaves your machine.** With Groq, Anthropic or Gemini, a summary of folder names,
result-file fields and values is sent to that provider. With Ollama, nothing leaves your
machine.

### Commands

```bash
python maira/cli.py --scan /path/to/project      # full analysis
python maira/cli.py --about                      # overview + provider table
python maira/cli.py --status                     # current config + memory summary
python maira/cli.py --scan /path/to/project --reset   # choose a different provider
```

### Python API

```python
import maira                       # after `pip install .`

result = maira.scan("/path/to/project")     # no LLM call
print(result.project_type, result.gaps)

maira.configure("groq", api_key="...")      # or use the setup wizard
advice  = maira.advise(result)
scripts = maira.generate(result, gaps=[result.gaps[0]])
maira.run("/path/to/project")               # whole pipeline
```

### Example output (format only)

```
  Type:       REINFORCEMENT_LEARNING
  Confidence: HIGH
  Experiment gaps (3 found):
    [HIGH  ] multiple_seeds
    [MEDIUM] ppo_vs_maddpg

  Shape:     ✓  HEALTHY — good
  Score:     10/14  [██████████████░░░░░░]   Grade: C
  [✗] +0/2  Multiple seed runs (≥2)
```

This excerpt shows the layout of a CLI report. It is not a benchmark or a reproducible
result.

---

## Repository layout

```
maira/                 Local CLI (packaged as `maira-ml`, command `maira`)
  cli.py, __init__.py  Entry point and Python API
  scanner/ dataset/ advisor/ runner/ reporter/
  dependency_graph.py, hyperparam_map.py, curve_diagnosis.py,
  reproducibility.py, auto_detect.py, memory.py, setup_wizard.py
maira_hosted/          Hosted static analyzer (FastAPI app + static UI)
docs/HOSTED.md         Hosted architecture, limits and deployment requirements
docs/DEMO_HOSTING.md   $0 public demo plan (GitHub Pages + Render free), not deployed yet
docs/VM_SETUP.md       Run the full app in a local VirtualBox/VMware VM (no prebuilt image)
Dockerfile.hosted      Container image for the hosted analyzer (not published)
render.yaml            Render free-plan Blueprint for the demo (applied by the owner)
site/                  Static landing page, recorded sample report, and its builder
tests/                 pytest suite (tests/hosted, tests/cli)
```

---

## License

**No license has been chosen yet.** The repository has no `LICENSE` file, so no license
is granted to reuse the code. Adding one is a pending decision for the repository owner.
