<img src="maira/gbmlg.jpeg" width="720" alt="MAIRA — Point · Scan · Discover · Build"/>

# MAIRA

*ML Agentic Intelligence for Research Automation*

When you run a lot of ML experiments, it gets hard to tell what your results actually
support. Did you run more than one seed? Is there a baseline? Are the hyperparameters
written down anywhere? MAIRA looks at the files a project already has (folders, result
CSV/JSON/NPZ files, checkpoints, code) and tells you what they show and what's missing.
You don't have to add logging code or sign up for a tracking service.

Live demo: <https://surya97141.github.io/gbmMAIRA/>

## Try MAIRA

There's no shared public server. You can look at a recorded report on the demo page, or
run the full app yourself, either in a GitHub Codespace or in a local VM. In every case
MAIRA only reads files: it never executes the repository's code, installs its
dependencies, runs its notebooks or loads its model files.

### Quick online demo

The [demo page](https://surya97141.github.io/gbmMAIRA/) is hosted on GitHub Pages. It
has a short overview, a walkthrough of a real report for `DLR-RM/rl-baselines3-zoo`
(recorded on 2026-12-04 at commit `d802099`, so it's a sample, not a live scan) and the
workspace file for that report, which you can load into the full app.

The full app is deliberately not deployed to a public server. A shared server would let
anyone on the internet start scans on it, and the free hosts I looked at can't apply the
container hardening described in [docs/HOSTED.md](docs/HOSTED.md). The reasoning, and the
hosts I compared, are in [docs/DEMO_HOSTING.md](docs/DEMO_HOSTING.md).

To build the page locally: `python site/build_site.py --out _site`, then open
`_site/index.html`.

### Run it yourself in Codespaces

[Open MAIRA in a new codespace](https://codespaces.new/Surya97141/gbmMAIRA?quickstart=1).
You need a GitHub account, and it runs on your own Codespaces quota.

The codespace installs `requirements-hosted.txt` and starts the app with
`.devcontainer/start-maira.sh`, using the same server flags as `Dockerfile.hosted`. It
should open in a new tab after a few seconds; if it doesn't, open the PORTS tab and click
port 8000. The port is private to you, AI features are off, and every scan still runs in
its own resource-limited process.

Delete the codespace at <https://github.com/codespaces> when you're done.

### Run the full app locally in a VM

The full guide is in [docs/VM_SETUP.md](docs/VM_SETUP.md) (VirtualBox or VMware). There
is no prebuilt VM image; you install Ubuntu and build MAIRA yourself. Short version:

1. Create an Ubuntu Server 24.04 VM with 2 vCPUs, 4 GB RAM, 20 GB disk and NAT
   networking.
2. Inside it: `sudo apt install -y docker.io docker-buildx git`, clone this repo, then
   `sudo docker build -f Dockerfile.hosted -t maira-hosted .`
3. Start it:

   ```bash
   sudo docker run -d --name maira --read-only --tmpfs /tmp:size=256m \
     --cap-drop ALL --security-opt no-new-privileges --pids-limit 128 --memory 2560m \
     --cpus 2 -p 8000:8000 maira-hosted
   ```

4. Forward host port 8000 to the guest (VirtualBox) or use the guest's IP (VMware), and
   open <http://127.0.0.1:8000>.
5. `sudo docker stop maira` stops it; `sudo docker start maira` brings it back.

I tested the guest commands in a clean Ubuntu 24.04 userland, not in an actual
VirtualBox or VMware VM. The guide says exactly what was tested.

### Your first scan

Paste `https://github.com/DLR-RM/rl-baselines3-zoo` and click **Analyze repository**.
With a full CPU it takes around 5 seconds (about 40 seconds on a 0.1 CPU container). You
get:

- the project type, with the files that led to it;
- reproducibility checks, each marked found or not found, with where it looked;
- gaps and suggested next steps.

You can add notes, tick off steps and download everything as a workspace file, then load
it again later without re-scanning. The sample workspace from the demo page works the
same way.

## What's in this repo

There are two separate tools:

- **The hosted analyzer** (`maira_hosted/`) is a small FastAPI service with a browser UI.
  You give it a public GitHub repository URL (optionally a branch, tag or commit) and it
  returns a report. It doesn't write anything to disk that outlives the scan. AI
  hypotheses are optional, off unless the server has a key, and only used when the user
  ticks a consent box.
- **The local CLI** (`maira/`) runs in your terminal against a project folder on your
  machine. It needs an LLM for `--scan` (Groq, Anthropic, Gemini, or a local Ollama model
  with no key). It writes its reports and, if you approve them, generated experiment
  scripts into the project.

Neither tool runs the project's code.

The project has no public deployment of the full app (by design, see above) and has
not been benchmarked for analysis accuracy yet.

## Quick start

### Hosted analyzer on your own machine

Linux and Python 3.12 or newer. No API key needed: without one, you get the
evidence-based report and the page tells you AI is unavailable.

```bash
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
python -m venv .venv-hosted && . .venv-hosted/bin/activate
pip install -r requirements-hosted.txt
uvicorn maira_hosted.app:create_app --factory --no-proxy-headers --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> and paste any public GitHub ML repository. Each section of
the report names the module that produced it, so it's easy to go from a result to the
code. The server needs outbound access to `api.github.com` and `codeload.github.com`.
Scanning is turned off on non-Linux systems because the per-scan resource limits rely
on Linux.

### Local CLI

```bash
git clone https://github.com/Surya97141/gbmMAIRA
cd gbmMAIRA
pip install -r requirements.txt     # then run with python maira/cli.py
# or: pip install .                 # installs the `maira` command
python maira/cli.py --help
python maira/cli.py --about         # works without any provider
python maira/cli.py --scan /path/to/ml/project
```

The first `--scan` runs a setup wizard to pick an LLM provider. It saves your choice,
including any API key, **in plain text** in `maira/.config.json` (git-ignored). Use
`--reset` to pick again. If you want everything to stay on your machine, install
[Ollama](https://ollama.com) and choose it in the wizard. Provider SDKs are optional:
`pip install anthropic` or `pip install google-genai` (or `pip install ".[anthropic]"` /
`".[gemini]"`).

## What a report can and can't tell you

Both tools do static analysis. They read files; they don't run the project, install
its dependencies, execute notebooks or load model weights.

A report can tell you which result files, metric fields and values exist (hosted reports
cite the exact path and commit), and whether common reproducibility signals are there:
declared and pinned dependencies, a fixed seed, instructions for reproducing results,
tests, CI, dataset documentation and committed results. The CLI also scores multiple seed
runs, baselines, evaluation episodes, checkpoints and evaluation logs. Gaps and next steps
come from fixed rules applied to that evidence.

It can't tell you whether the code runs or reproduces its numbers, whether the recorded
metrics are correct, or anything about files it skipped. Large files, Git LFS objects,
submodules and symlinks are listed as "not analyzed".

"Not found" means MAIRA looked in the listed places and found nothing, not that the
thing definitely doesn't exist. AI output, when it's enabled, is a suggestion: the
hosted analyzer labels it as unverified and throws away any hypothesis that cites files,
fields or numbers that aren't in the evidence (`maira_hosted/ai.py`).

## Saving and restoring an analysis

The hosted app doesn't keep anything between visits, so if you want to come back to a
report, download it as a workspace file:

1. When a scan finishes, add notes in the Workspace panel and tick off next steps.
2. Click **Download workspace (.json)**. The file has the report exactly as the server
   returned it, the repository URL, the resolved ref and commit, when it was analyzed,
   your notes and your ticks. The format is versioned (`"format": "maira-workspace"`,
   `"format_version": 1`).
3. Later, pick the file under **Or restore a saved analysis**.

Restoring happens entirely in your browser. Nothing is sent to the server and the
repository isn't checked again, so it may have changed since. The page says so. To scan
it again, use **Analyze this repository again…**, which fills in the form for you.

A few things to know:

- Nothing is saved automatically, and nothing syncs between browsers or devices.
- Files over 2 MiB, invalid JSON, unknown versions and files with missing or
  inconsistent fields are rejected. Restored content is only ever shown as plain text.
- A workspace file has no API keys, server settings or repository files, but it does
  contain the report's evidence (paths, metric values, any AI hypotheses you agreed to).
  Share it the way you'd share the report.
- Workspace files aren't signed, so the page can't prove the server produced one.

## Tests

```bash
python -m venv .venv-test && . .venv-test/bin/activate
pip install -r requirements-hosted.txt pytest pandas
python -m pytest -c pytest.ini
```

Without `pandas`, the two CLI tests that need it are skipped. CI runs the suite on
Python 3.12 and 3.15. If you want to check a specific claim, this is where to look:

| Claim | Code | Tests |
|---|---|---|
| Only canonical public `github.com` URLs and safe refs are accepted | `maira_hosted/url_validation.py` | `tests/hosted/test_url_validation.py` |
| Private repos are rejected, snapshots are pinned to a commit, hostile archives are bounded | `maira_hosted/fetcher.py` | `test_fetcher.py`, `test_bounds.py` |
| Evidence is extracted without running code; NPZ files are never unpickled | `maira_hosted/extract.py` | `test_extract.py`, `tests/cli/test_npz_no_pickle.py` |
| The project type comes with cited signals; uncertain types fall back to a limited mode | `maira_hosted/classify.py`, `checks.py` | `test_classify_and_report.py` |
| AI output needs consent, is grounded in the evidence and kept separate | `maira_hosted/ai.py` | `test_ai_grounding.py`, `test_ai_enforcement.py` |
| Each scan runs in a resource-limited process; rate limits per client | `maira_hosted/worker.py`, `jobs.py` | `test_isolation.py`, `test_rate_limits.py` |
| Workspace import/export is validated and shown as text only | `maira_hosted/static/workspace.js` | `test_workspace.py` (needs `node`) |
| The deployment guide and privacy notice match the code | `docs/HOSTED.md`, `static/index.html` | `test_deployment_docs.py`, `test_privacy_notice.py` |
| The VM guide, demo page and Codespaces setup match the app | `docs/VM_SETUP.md`, `site/`, `.devcontainer/` | `test_vm_docs.py`, `test_site.py`, `test_codespaces.py` |

The architecture, isolation model, environment variables and production requirements
are in [docs/HOSTED.md](docs/HOSTED.md). The CLI only has the NPZ safety tests so far;
its analysis stages aren't tested yet.

## The CLI in more detail

### How it works

| Step | What it does | Module |
|------|-------------|--------|
| Scan | Walks the folder (skipping virtual environments) and finds result files, checkpoints and code | `scanner/project_scanner.py` |
| Parse | Reads up to 8 result files (NPZ, then CSV, then JSON) so LLM prompts stay small | `scanner/result_parser.py` |
| Classify | Keyword rules over folder names and result fields: RL, CV, NLP or tabular | `scanner/schema_detector.py` |
| Dependency graph | Holds back suggested experiments whose preconditions (baseline, seed, protocol) aren't met | `dependency_graph.py` |
| Hyperparameter map | Links hyperparameter variants in folder and file names to changes in results | `hyperparam_map.py` |
| Curve diagnosis | Labels a training curve PLATEAUED, STILL_RISING, COLLAPSED, OSCILLATING or HEALTHY | `curve_diagnosis.py` |
| Reproducibility score | 10 checks worth 14 points, graded A–F; reads `.py` files as text to find seeds and eval settings | `reproducibility.py` |
| Dataset architect | Proposes train/val/test splits and explains why | `dataset/dataset_architect.py` |
| Research advisor | Sends a summary to your LLM and asks for next steps | `advisor/llm_advisor.py` |
| Code writer | Drafts experiment scripts; nothing is saved until you approve it | `runner/code_writer.py` |
| Auto-detect + memory | On later runs, notices new result files and compares them with the baseline | `auto_detect.py`, `memory.py` |

Known limitations: project-type detection is keyword-based, not learned. Some of the
dependency-graph rules (baseline file names, latency sweeps) came from my own
reinforcement-learning project and may not fit yours. LLM advice can be wrong, and the
CLI doesn't check it against the evidence the way the hosted app does.

The CLI doesn't change your existing files. It adds `maira_report.md`,
`maira_research_advice.json` and `maira_dataset_decisions.json` at the project root, and
other `maira_*.json` summaries plus approved scripts (`maira/generated/`) in a `maira/`
subfolder. Its provider config (`.config.json`) and memory between runs (`.memory.json`)
live in the CLI's own `maira/` folder.

With Groq, Anthropic or Gemini, a summary of folder names, result fields and values goes
to that provider. With Ollama, nothing leaves your machine.

### Commands

```bash
python maira/cli.py --scan /path/to/project           # full analysis
python maira/cli.py --about                           # overview and provider table
python maira/cli.py --status                          # current config and memory summary
python maira/cli.py --scan /path/to/project --reset   # switch provider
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

### What the output looks like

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

This is just to show the layout, not a benchmark result.

## Repository layout

```
maira/                 Local CLI (packaged as `maira-ml`, command `maira`)
  cli.py, __init__.py  Entry point and Python API
  scanner/ dataset/ advisor/ runner/ reporter/
  dependency_graph.py, hyperparam_map.py, curve_diagnosis.py,
  reproducibility.py, auto_detect.py, memory.py, setup_wizard.py
maira_hosted/          Hosted analyzer (FastAPI app and static UI)
docs/HOSTED.md         Architecture, limits and deployment requirements
docs/DEMO_HOSTING.md   How the demo is hosted, and why there's no public server
docs/VM_SETUP.md       Running the full app in a VirtualBox or VMware VM
Dockerfile.hosted      Container image for the hosted analyzer
.devcontainer/         Codespaces setup
render.yaml            Render config, kept as an option; not used
site/                  Demo page, recorded sample report and the script that builds them
tests/                 pytest suite (tests/hosted, tests/cli)
```

## License

MIT. See [LICENSE](LICENSE).
