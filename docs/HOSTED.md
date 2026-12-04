# MAIRA hosted service: architecture and deployment guide

Users paste a public GitHub repository URL (optional branch, tag or commit) and get an
evidence-grounded research-analysis report. Nothing in this guide has been deployed.

For the $0 public demo (GitHub Pages landing page + Render free web service, not yet
deployed), see [DEMO_HOSTING.md](DEMO_HOSTING.md).

## Architecture

```
Browser ──POST /api/jobs──▶ FastAPI web process (maira_hosted.app)
   ▲   ◀─GET /api/jobs/{id}─   │  client IP (trusted proxies only), request throttle,
   │   ──DELETE /api/jobs/{id}─▶  2 KiB body cap, URL/ref validation, per-client job limit
   │                           ▼
   │        JobManager: MAIRA_MAX_CONCURRENT_JOBS supervisor threads, queue cap,
   │                    TTL + count + byte caps on finished results, cancellation
   │                           ▼  one fresh process per job (multiprocessing "spawn")
   │        worker process  ── RLIMIT_AS / RLIMIT_CPU / RLIMIT_FSIZE / RLIMIT_NOFILE,
   │        (killed on cancel  core dumps off, scrubbed environment
   │         or wall-time)     1. fetch    api.github.com: private==false? size ok? ref → SHA
   │                                       codeload.github.com: tar.gz (byte cap) to a temp dir
   │                                       bounded tar reader (not tarfile): members read IN
   │                                       MEMORY; symlinks/hardlinks/devices/unsafe paths/.git
   │                                       skipped; oversized pax/GNU headers, sparse files,
   │                                       base-256 fields, unknown types → archive rejected
   │                           2. extract  CSV/TSV/JSON metrics (JSON ≤ 1 MiB), NPZ headers
   │                                       (declared size checked; allow_pickle=False),
   │                                       Python/notebooks via ast.parse only ≤ 256 KiB
   │                                       (regex imports above that); never executed
   │                           3. classify weighted signals, each with a file path
   │                           4. checks   reproducibility checks → gaps → next steps
   │                           5. ai (opt) evidence-only JSON → strict grounding validator
   └──────── report JSON (size-capped) rendered with textContent only
```

| Module | Responsibility |
|---|---|
| `url_validation.py` | canonical `https://github.com/<owner>/<repo>` only; safe refs |
| `fetcher.py` | visibility check, SHA pinning, bounded tar reader, limits |
| `extract.py` | static evidence extraction with pre-parse size checks |
| `classify.py` | SUPERVISED_LEARNING / REINFORCEMENT_LEARNING / UNKNOWN with cited signals |
| `checks.py` | reproducibility checks, evidence-based gaps, next steps |
| `ai.py` | provider adapters (env keys only), SDK check, payload, grounding validator |
| `analyze.py` | pipeline + report size enforcement |
| `worker.py` | per-job isolated process with hard limits, wall-time kill, cancellation |
| `jobs.py` | queue, concurrency, rate limiter, cancellation, retention caps |
| `app.py`, `static/` | API, trusted-proxy client IPs, body/request limits, UI |

### Isolation model

* Every scan runs in its own short-lived process started with the `spawn` method, so
  it inherits no threads or state from the web process. Before importing any parser it
  sets `RLIMIT_AS` (`MAIRA_WORKER_MEMORY_MB`), `RLIMIT_CPU` (`MAIRA_WORKER_CPU_SECONDS`),
  `RLIMIT_FSIZE` (download cap + 1 MiB), `RLIMIT_NOFILE=64` and `RLIMIT_CORE=0`, and
  keeps only the environment variables it needs.
* The supervising thread kills the process (SIGKILL) when the job exceeds
  `MAIRA_MAX_JOB_SECONDS`, when the user cancels it (`DELETE /api/jobs/{id}`), or on
  shutdown. That limit covers fetch, analysis and the AI call.
* A memory error, CPU kill, disk-write limit, crash or timeout ends that job with a
  `resource_limit` error. Other jobs and the API are unaffected.
* The supervisor creates each job's scratch directory (`maira-job-*` under
  `MAIRA_WORK_DIR`) and deletes it once the worker has exited. A killed worker
  can't run its own cleanup, so this is what stops cancelled or timed-out jobs
  from leaving downloaded tarballs behind and slowly filling the tmpfs.
* At most `MAIRA_MAX_CONCURRENT_JOBS` worker processes exist at once.
* Hard limits need Linux. On any other platform the server starts with scanning
  disabled: `/api/config` reports `scanning_available: false` and `POST /api/jobs`
  returns 503. There is no switch to run scans unisolated.
* The workers are not a sandbox for executing untrusted code, and none is executed. They
  bound the cost of *parsing* hostile data. Network egress and filesystem isolation must
  come from the container (see below).

### Report guarantees
* Observed facts cite repository-relative paths and field names. Absent items say
  "not found" together with what was searched.
* If the project type is uncertain, `limited_mode=true`: only an artifact summary is
  produced, with no paradigm-specific advice, and the AI step is skipped (nothing is
  sent).
* AI output is shown separately as "AI hypotheses (unverified)", and the server enforces
  it:
  * The whole response must be one JSON object `{"hypotheses": [...]}` with no extra
    keys. Prose, truncated output (the provider hit its token limit) and refusals are
    discarded.
  * A hypothesis is dropped if it:
    * cites a path that isn't in the snapshot or a field that wasn't extracted;
    * names a file that doesn't exist;
    * uses any number (integer, decimal, percentage) that isn't in the evidence;
    * gives advice specific to another paradigm, for example reward, PPO or episode
      advice for a supervised project, or cross-validation advice for an RL project,
      unless the term is part of an extracted field name.
* No experiment scripts are generated or executed.

### Data sent to the AI provider (only after opt-in)
The consent text in the UI is generated from `ai.PAYLOAD_DISCLOSURE`, which a test
keeps in sync with the payload. What is sent:

* the project type;
* classification signals (file paths with the matching import, call or field);
* result-file paths, column/field names, and extracted metric values with their row
  label (for example a model name or run id);
* values of keys such as dataset, model, target and seed from JSON files;
* reproducibility check statuses with their file paths;
* gap statements;
* up to 400 file paths and 400 field names.

Raw file contents, source code, notebook cells, README text, dependency lists and model
files are never sent. The payload is shrunk structurally to fit 24,000 characters, so it
is always complete JSON.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MAIRA_AI_PROVIDER` | unset | `anthropic` or `groq`. AI is available only if the provider, its key **and** its SDK are present; otherwise the UI says AI is unavailable and the reason is logged at startup |
| `ANTHROPIC_API_KEY` / `GROQ_API_KEY` | unset | Server-managed provider key. Read from the environment only; never logged or returned |
| `MAIRA_AI_MODEL` | `claude-opus-5-5` / `llama-3.3-70b-versatile` | Model override |
| `MAIRA_AI_TIMEOUT_SECONDS` | `30` | Single provider request timeout. No retries; refusals trigger the provider's server-side fallback |
| `MAIRA_AI_DAILY_LIMIT` | `200` | AI calls per UTC day (process-wide). Taken when a consenting job starts |
| `MAIRA_GITHUB_TOKEN` | unset | Optional token **with no scopes**, used only to raise the GitHub API rate limit from 60/h to 5000/h |
| `MAIRA_TRUSTED_PROXIES` | unset | Comma-separated proxy IPs/CIDRs whose `X-Forwarded-For` is honoured. `*` and ranges wider than /8 (IPv4) or /32 (IPv6) are refused |
| `MAIRA_JOBS_PER_CLIENT_PER_HOUR` | `5` | Job submissions per client (IPv4 address or IPv6 /64) |
| `MAIRA_REQUESTS_PER_CLIENT_PER_MINUTE` | `120` | All requests (polling, static, API) per client; `/healthz` exempt |
| `MAIRA_MAX_CONCURRENT_JOBS` | `2` | Worker processes at once |
| `MAIRA_MAX_PENDING_JOBS` | `20` | Queued + running jobs (HTTP 429 "busy" when full) |
| `MAIRA_MAX_FINISHED_JOBS` | `200` | Finished results kept for polling (oldest evicted). Independently, a finished result expires 1 hour after the job ends (fixed, `JobManager.ttl_seconds`) |
| `MAIRA_MAX_RETAINED_REPORT_BYTES` | 64 MiB | Total size of finished results kept (oldest evicted) |
| `MAIRA_WORK_DIR` | system temp | Where the tarball is spooled (use a size-limited tmpfs) |
| `MAIRA_WORKER_MEMORY_MB` | `1024` | Per-worker address-space limit (`RLIMIT_AS`). Worker baseline is ~350 MiB of address space |
| `MAIRA_WORKER_CPU_SECONDS` | `120` | Per-worker CPU-time limit (`RLIMIT_CPU`) |
| `MAIRA_MAX_JOB_SECONDS` | `150` | Hard wall-clock limit per job (worker killed). Must be ≥ scan + AI timeouts |
| `MAIRA_MAX_SCAN_SECONDS` | `90` | Cooperative fetch + analysis budget, checked between steps |
| `MAIRA_HTTP_TIMEOUT_SECONDS` | `20` | GitHub API / archive request timeout |
| `MAIRA_MAX_REPO_KIB` | `100000` | GitHub-reported repository size pre-check |
| `MAIRA_MAX_DOWNLOAD_BYTES` | 60 MiB | Compressed archive cap (also bounds `RLIMIT_FSIZE`) |
| `MAIRA_MAX_EXTRACTED_BYTES` | 300 MiB | Sum of file sizes in the archive |
| `MAIRA_MAX_FILES` / `MAIRA_MAX_ENTRIES` | 5000 / 20000 | File / archive entry caps |
| `MAIRA_MAX_FILE_BYTES` | 2 MiB | Larger files become metadata-only |
| `MAIRA_MAX_RETAINED_BYTES` | 40 MiB | In-memory content budget per job |
| `MAIRA_MAX_TAR_METADATA_BYTES` | 64 KiB | Largest pax / GNU long-name header accepted |
| `MAIRA_MAX_PYTHON_PARSE_BYTES` | 256 KiB | Larger Python/notebook sources use regex import detection instead of `ast.parse` |
| `MAIRA_MAX_JSON_BYTES` | 1 MiB | Larger JSON files are not parsed |
| `MAIRA_MAX_JSON_LEAVES` / `MAIRA_MAX_JSON_DEPTH` | 5000 / 12 | JSON traversal caps |
| `MAIRA_MAX_CSV_ROWS` | `20000` | CSV/TSV rows read |
| `MAIRA_MAX_NPZ_MEMBERS` / `MAIRA_MAX_NPZ_ARRAY_BYTES` | 64 / 8 MiB | NPZ member count; largest array whose values are read |
| `MAIRA_MAX_REPORT_BYTES` | 512 KiB | Report size cap |

Copy these into an env file or your platform's secret store. **Never commit keys.**

## Running locally (Linux)

```bash
python -m venv .venv-hosted && . .venv-hosted/bin/activate
pip install -r requirements-hosted.txt pytest
# optional: pip install -r requirements-ai-anthropic.txt
python -m pytest -c pytest.ini tests/hosted
uvicorn maira_hosted.app:create_app --factory --no-proxy-headers --host 127.0.0.1 --port 8000
```

## Container image

```bash
docker build -f Dockerfile.hosted -t maira-hosted .                                # no AI
docker build -f Dockerfile.hosted --build-arg MAIRA_AI_SDK=anthropic -t maira-hosted .

# Example run (see the isolation checklist below)
docker run --read-only --tmpfs /tmp:size=256m --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 128 --memory 2560m --cpus 2 \
  -p 8000:8000 --env-file maira.env maira-hosted
```

`--memory` must cover the web process (~150 MiB) plus `MAIRA_MAX_CONCURRENT_JOBS ×
MAIRA_WORKER_MEMORY_MB` of address space; actual RSS is normally far lower.

The image has a `HEALTHCHECK` that requests `/healthz` (exempt from rate limits) every 30 s.
Podman keeps it only with `podman build --format docker`. The `.dockerignore` is an
allowlist: only the requirement files and `maira_hosted/` go into the build context, so
a local `maira.env` never reaches the builder.

`MAIRA_AI_SDK` must match `MAIRA_AI_PROVIDER`. If they differ, the server logs
"AI configured but unavailable" and the UI reports AI unavailable. It never offers
an AI step that would fail.

## Production requirements (not provided by the application itself)

1. **Container isolation.** Run with a read-only root filesystem, a size-limited tmpfs
   for `MAIRA_WORK_DIR`, `--cap-drop ALL`, no-new-privileges, a PID limit, and memory/CPU
   limits. Size the memory as roughly the web process (~150 MiB) plus
   `MAIRA_MAX_CONCURRENT_JOBS × MAIRA_WORKER_MEMORY_MB`. Restrict egress to
   `api.github.com`, `codeload.github.com` and the AI provider's API host.
2. **TLS and a reverse proxy.** Terminate TLS at the proxy. Keep uvicorn's
   `--no-proxy-headers` (as in `Dockerfile.hosted`) and set `MAIRA_TRUSTED_PROXIES` to
   the proxy's address(es). The proxy must **append** the connecting address to
   `X-Forwarded-For`, or replace the header with it. It must never pass a client-supplied
   value through unchanged. Without `MAIRA_TRUSTED_PROXIES` every
   request appears to come from the proxy, and all users share one rate limit. Add
   edge bot/abuse protection; the app's per-IP limits are not a defence against
   distributed abuse.
3. **Single instance only.** Jobs, rate limits, the AI quota and finished results live
   in one process's memory. Each replica would have its own limits, and a job id would
   be found only on the replica that created it. To scale out, move this state to
   Redis or a database plus a worker queue.
4. **Logging.** Everything goes to stdout/stderr; the app writes no log files. What is
   logged with the shipped `CMD`:
   * uvicorn access log: the **socket peer** address (behind a proxy, the proxy's address,
     because of `--no-proxy-headers`), method, path (job ids appear in
     `/api/jobs/{id}`), status. Request bodies, which hold the repository URL, are
     not logged.
   * App warnings and errors: misconfiguration, AI provider failures and crashed jobs
     (job id and exception class name only). The app's INFO lines (`job queued
     id=… repo=…`, `job finished id=… status=… seconds=…`) are emitted only if the
     operator raises the `maira_hosted` log level to INFO. The default root level is
     WARNING.
   * The resolved client IP is never logged by the app.
   Log retention belongs to the host and the reverse proxy, which will usually log
   client IPs too. Pick a retention period and put it in the privacy notice.
5. **Privacy notice and terms.** See below.

## Privacy notice

`static/index.html` has a "Privacy and data handling" section that describes how the
software behaves with AI disabled. `tests/hosted/test_privacy_notice.py` pins each claim
to the code. Summary of the verified facts:

| Data | Where | How long |
|---|---|---|
| Repository URL, ref, resolved commit, report | process memory (`JobManager`) | up to 1 h after the job ends, fewer under the count/byte caps, lost on restart. Expired entries are removed on the next request (pruning is lazy). Anyone with the 128-bit random job id can read or cancel the job until then |
| Repository tarball | `MAIRA_WORK_DIR` (`maira-job-*`) | deleted when the job ends, including on cancel and kill. If the whole server dies, until the tmpfs is cleared |
| Client IPv4 address / IPv6 /64 + request times | process memory (rate limiters) | dropped after 1 h without job submissions (60 s for the request limiter), on the next request. Never stored with the job |
| Access log lines | stdout, then wherever the host sends it | set by the host, not by the app |
| Sent to GitHub | repository owner/name and commit, from the **server's** address, with the optional scopeless token | n/a |
| Sent to an AI provider | nothing unless AI is configured **and** the user ticks consent | provider's policy |

Not collected: accounts, cookies, analytics or third-party resources (CSP `default-src
'self'`), browser storage, workspace notes or restored workspace files (browser only).

**Still needed before a public launch (not engineering; legal review required):**
the operator's identity and a contact for privacy requests; the actual log retention
period of the chosen host and proxy; whether a lawful-basis statement or region-specific
rights text is needed (for example under GDPR) for the audience; terms of use. If AI is
ever enabled, the notice must also name the provider and link its data-retention policy.
The UI marks the notice as a draft until this is done. The notice is not a legal
guarantee.
