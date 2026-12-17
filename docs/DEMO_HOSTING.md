# $0 demo: hosting plan

**Status: landing page live at <https://surya97141.github.io/gbmMAIRA/>** (GitHub Pages, since 2026-12-18). There is
**no shared public server** for the full app, by design. The full app runs only in an
environment that belongs to the reviewer.

| Part | Where it runs | What a reviewer gets |
|---|---|---|
| Landing page + recorded sample report (`site/`) | GitHub Pages (free for public repositories) | Loads instantly, explains the project, links to the two ways of running the full app |
| The **full** FastAPI analyzer (`maira_hosted/`) | The reviewer's own GitHub Codespace (`.devcontainer/`) | Real scans of any public GitHub repository, the complete UI, workspace download and restore, cancellation. AI is off |
| The same, offline | A local VM ([VM_SETUP.md](VM_SETUP.md)) | The same, with the full container hardening from `docs/HOSTED.md` |

## Why no shared public server (decided 2026-12-18)

A public server lets anyone on the internet start scans on it, and every free host
checked below lacks parts of the `docs/HOSTED.md` hardening: read-only root filesystem,
dropped capabilities and egress limited to GitHub. Visitors would also share one rate
limit, so one person could use up the demo for everyone. The hosts that would allow
that hardening (a VM on Oracle Cloud or Google Cloud) need a card on file, which
creates a billing risk.

Codespaces avoids all of this:
* **Nothing public to attack.** A forwarded Codespaces port is private by default: only
  the signed-in codespace owner can open it.
* **No cost to the owner.** A codespace that a visitor creates on a public repository
  belongs to the visitor's account and uses the visitor's own Codespaces quota.
* **Same app, same isolation.** The codespace runs the same `maira_hosted` package with
  the same uvicorn flags as `Dockerfile.hosted`. Each scan still runs in its own process
  with RLIMIT_AS/CPU/FSIZE/NOFILE limits, a wall-time kill and a scrubbed environment.
  If those limits can't be applied, scanning is disabled.

Re-check GitHub's current Codespaces terms (free quota, idle timeout, port visibility)
before publishing: <https://docs.github.com/en/codespaces>.

## Run it yourself: GitHub Codespaces

The landing page's **Run it yourself in Codespaces** button opens
`https://codespaces.new/Surya97141/gbmMAIRA?quickstart=1` (`quickstart=1` resumes the
visitor's existing codespace instead of creating a second one).

What `.devcontainer/` does:

| File | Purpose |
|---|---|
| `devcontainer.json` | Image `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm`, 2-core machine, installs `requirements-hosted.txt` (no AI SDK), forwards port 8000 and opens it in the browser. Sets `MAIRA_JOBS_PER_CLIENT_PER_HOUR=20`: every request reaches the app from the Codespaces port forwarder, and only the owner can reach it |
| `start-maira.sh` | Runs on attach. Starts uvicorn on `127.0.0.1:8000` with the `Dockerfile.hosted` flags (including `--no-proxy-headers`), or reports that it is already running |
| `README.md` | Opened in the editor: how to open the app, keep the port private and stop the codespace |

**Verified on 2026-12-18:** the `devcontainer.json` image run locally with podman (as
the image's `vscode` user, repository mounted read-only), the `postCreateCommand`
install, then `start-maira.sh`. `/api/config` reported `"scanning_available": true` and
`"ai_available": false`, and a `DLR-RM/rl-baselines3-zoo` scan finished in about 6 s
(REINFORCEMENT_LEARNING, HIGH confidence). A second run of the script detected the
running app.

**Not verified:** an actual GitHub Codespace (creation time, the port-forwarding
proxy, the automatic browser tab). Do the smoke test in the setup steps below.

## Optional: always-on app on Render (not planned)

Kept for reference only. Nothing here is deployed, and the plan above does not use
it. It was the earlier plan for a shared public app; `render.yaml` still describes it.

### Hosts compared (checked 2026-12-04)

Free-tier terms change often. Re-check the sources before deploying.

| Candidate | Result | Source |
|---|---|---|
| Hugging Face Spaces (Docker) | **Not $0.** CPU-basic hardware (2 vCPU, 16 GB) has no hourly cost, but "Gradio and Docker Spaces run on compute and require a paid plan to create" (PRO for personal accounts). Only Static Spaces stay free | [Spaces overview](https://huggingface.co/docs/hub/spaces-overview), [hardware](https://huggingface.co/docs/hub/spaces-gpus), [pricing](https://huggingface.co/pricing), [forum thread](https://discuss.huggingface.co/t/docker-sdk-now-marked-as-paid-when-creating-a-new-space/177580) |
| Render free web service | **Chosen.** Docker from a custom Dockerfile path, 0.1 CPU / 512 MB, `*.onrender.com` URL. The docs mention a payment method only for overages | [Free instances](https://render.com/docs/free), [Docker](https://render.com/docs/docker), [web services](https://render.com/docs/web-services), [Blueprint spec](https://render.com/docs/blueprint-spec), [health checks](https://render.com/docs/health-checks) |
| Fly.io | Not chosen: "All organizations … require a credit card on file" | [Pricing](https://fly.io/docs/about/pricing/) |
| Google Cloud Run | Not chosen: "A Google Cloud billing account is required to access the Google Cloud Free Tier" | [Free features](https://cloud.google.com/free/docs/free-cloud-features) |
| Koyeb | Not chosen: the pricing page shows no free web-service tier | [Pricing](https://www.koyeb.com/pricing) |
| Oracle Cloud Always Free | Not evaluated: the FAQ page refused automated access (HTTP 403), so its terms are unverified | [FAQ](https://www.oracle.com/cloud/free/faq/) |
| GitHub Pages | Landing page only (static hosting; it cannot run the FastAPI app) | public repository, Actions-based Pages |

Render's free-tier facts used below, from the pages above:
* 0.1 CPU and 512 MB RAM. One instance, with no scaling.
* "Render spins down a Free web service that goes 15 minutes without receiving any
  inbound traffic." Waking takes "about one minute", and Render shows a loading page
  in the meantime.
* 750 free instance hours per workspace per month. Spun-down time doesn't count, and
  one service running all month uses at most 744 h. When the hours or the included
  bandwidth run out, free services are suspended until the next month unless a
  payment method is on file. **Don't add one, so it can never be billed.**
* Ephemeral filesystem. Render "might restart a Free web service at any time".
  Render may suspend free services that create "an uncommonly high volume" of
  outbound traffic.
* `PORT` defaults to 10000. Setting `PORT` tells Render which port the server uses.
* A new web service's default plan is **paid**. `render.yaml` sets `plan: free`
  explicitly, and a test enforces it.
* Not documented: whether a card is needed to create a free service, how the proxy
  sets `X-Forwarded-For`, and its source IPs.

### What was verified locally, and what was not

Verified on 2026-12-04, with `Dockerfile.hosted` built by podman. The container ran
with Render-free-sized limits (`--cpus 0.1 --memory 512m --memory-swap 512m`) plus
the hardening flags from `docs/HOSTED.md`:

| Check | Result |
|---|---|
| Container start until `/healthz` answers, at 0.1 CPU | 25 s |
| `rl-baselines3-zoo` scan, `MAIRA_MAX_CONCURRENT_JOBS=1` | done in 41 s, REINFORCEMENT_LEARNING, HIGH confidence |
| `gbmMAIRA` / `minGPT` scans (default concurrency) | done in 32 s / 21 s (limited mode: no SL/RL signals) |
| Two scans at once (`pytorch/examples`, `rl-baselines3-zoo`) | both done in 70–73 s; peak container memory 121 MB of 512 MB; no OOM kill |
| `/tmp` after scans and a cancelled job | empty |

**Not verified:** anything on Render itself. That includes Render's actual CPU speed,
whether its runtime allows the per-worker `setrlimit` calls, its proxy headers and
source IPs, cold-start time, and whether account creation asks for a card. If the
rlimits can't be applied, the app fails closed: `/api/config` reports scanning
disabled and `POST /api/jobs` returns 503. It never runs scans without isolation.

### What a reviewer can and cannot do on the demo

Can:
* Analyze any public github.com repository (branch, tag or commit) with the complete
  report: classification with cited signals, reproducibility checks, gaps, next
  steps and "not analyzed" lists.
* Cancel a scan, add notes, tick next steps, download a workspace file and restore it
  later, including the sample workspace from the landing page.

Cannot, or should expect:
* AI hypotheses: off. No provider, key or SDK is configured.
* After 15 idle minutes the first request takes about a minute (Render) plus about
  25 s of app start-up, measured locally at 0.1 CPU.
* One scan runs at a time. Others queue (up to 20 pending). Large repositories can
  hit the 150 s hard time limit at 0.1 CPU and end with a `resource_limit` error.
* Reports live only in memory: up to 1 hour, and lost whenever Render restarts or
  spins down the service. Download the workspace to keep one.
* Rate limits are probably shared by everyone (see below). When the site-wide cap is
  reached, the app answers "Too many analyses" until the hour rolls over.

### Trade-offs compared with `docs/HOSTED.md` production requirements

The demo is **not** a production deployment. Compared with the production checklist:

| Requirement | On Render free |
|---|---|
| Per-worker isolation (spawned process, RLIMIT_AS/CPU/FSIZE/NOFILE, wall-time kill, scrubbed env) | Unchanged: enforced by the app, or scanning is disabled |
| Read-only root FS, `--cap-drop ALL`, no-new-privileges, PID limit | Not configurable; Render's own container isolation applies |
| Egress limited to GitHub | Not available. The app only ever requests `api.github.com` and `codeload.github.com`; repository URLs are validated to that form |
| Trusted proxy for client IPs | Not set, because the proxy's behaviour is undocumented. Visitors probably share the proxy's rate-limit buckets. `MAIRA_JOBS_PER_CLIENT_PER_HOUR=20` makes that a site-wide cap (the per-client default is 5); remove it to return to 5 |
| Single instance | Yes: free services don't scale |
| Log retention | Render keeps the logs. The app logs no client IPs or request bodies (`docs/HOSTED.md`, Logging) |

The privacy notice in the app (still marked as a draft pending legal review) stays
accurate here. It says that a reverse proxy, in this case Render's, may log visitor
IPs, and that log retention is decided by the host.

### Render setup (only if you ever want a shared public app)
1. Create a Render account. **Don't add a payment method.** If Render asks for
   one before it will create a free service, stop: the plan is no longer $0.
2. Either create a **Blueprint** from this repository (it reads `render.yaml`), or
   create a **Web Service** by hand with these settings:
   * Language Docker, Dockerfile Path `./Dockerfile.hosted`, Instance Type **Free**;
   * Health Check Path `/healthz`;
   * environment variables `PORT=8000`, `MAIRA_MAX_CONCURRENT_JOBS=1`,
     `MAIRA_JOBS_PER_CLIENT_PER_HOUR=20`.
   Before confirming, check that the plan shows **Free**.
3. Wait for the deploy. Open `https://<service>.onrender.com/api/config` and check for
   `"scanning_available": true` and `"ai_available": false`.
4. Smoke test: analyze `https://github.com/DLR-RM/rl-baselines3-zoo`, cancel a second
   scan, and restore the sample workspace from the landing page.
5. Check the service logs for the peer addresses of your requests (see
   `docs/HOSTED.md`, Logging). Keep `MAIRA_TRUSTED_PROXIES` unset unless Render
   documents its proxy addresses and header behaviour.
6. Set `app_url` in `site/config.json` to the verified `https://….onrender.com` URL
   (the landing page then shows "Open the full app" instead of the Codespaces button)
   and add it to `README.md`. `tests/hosted/test_site.py` fails if the two disagree.

## Setup steps (owner only)

Steps 1 and 2 were done on 2026-12-18. Step 3 has not been done yet.

### 1. Make the repository public (done)
GitHub Pages on a free account, and codespaces created by other people, both need a
public repository. Before switching, check that the history holds no secrets.

### 2. Landing page on GitHub Pages (done)
1. Merge the branch into `main` (the workflow only runs from `main`).
2. In the repository, open **Settings → Pages → Build and deployment → Source** and
   select **GitHub Actions**.
3. Run the **Reviewer site (GitHub Pages)** workflow (it also runs on pushes that
   change `site/`). GitHub prints the page URL in the run summary. For a project
   site it has the form `https://<owner>.github.io/<repository>/`.
4. Open the URL and check that the landing page and `sample/` load.

### 3. Smoke-test Codespaces
1. On the landing page, choose **Run it yourself in Codespaces** and create the codespace.
2. Check that the app opens in a new tab (or from the **PORTS** tab), that the port is
   shown as **Private**, and that the page shows scanning available and AI off.
3. Analyze `https://github.com/DLR-RM/rl-baselines3-zoo`, cancel a second scan, and
   restore the sample workspace from the landing page.
4. Open the forwarded URL in a private browser window: GitHub should ask you to sign in
   instead of showing the app.
5. Delete the codespace at <https://github.com/codespaces>.

### 4. Link everything
1. Leave `app_url` in `site/config.json` as `null`: the landing page then shows the
   Codespaces button. Set it only if a shared app is ever deployed.
2. Add the verified landing-page URL to the top of `README.md` (done).
3. Put the landing-page URL on your resume.

## Refreshing the sample report

`site/sample/` holds one real workspace file, saved from a local scan with AI off.
To replace it, run the full app, analyze a repository, choose **Download workspace**,
and put that file (only that file) in `site/sample/`. The walkthrough page is
generated from it by `site/build_site.py`. Never edit report values by hand.
