# You are running MAIRA in your own GitHub Codespace

This codespace belongs to **your** GitHub account: it runs on your Codespaces quota,
and nobody else can reach it. The repository owner pays nothing and sees nothing.

## Open the app

The app starts by itself in the terminal below (`.devcontainer/start-maira.sh`) and
opens in a new browser tab when it is ready, after about 10 to 30 seconds.
If no tab opens, open the **PORTS** tab and click the globe icon next to **MAIRA (8000)**.

Then paste a public GitHub repository URL, for example
`https://github.com/DLR-RM/rl-baselines3-zoo`, and choose **Analyze**.

If you closed the terminal, start the app again with:

    bash .devcontainer/start-maira.sh

## Keep it private

Port 8000 is **private** by default: only you, signed in to GitHub, can open it.
Do not change its visibility to Public.

## What runs here

* The same FastAPI app as `Dockerfile.hosted`, with the same per-scan isolation:
  each scan runs in its own process with CPU, memory, file-size and time limits.
* AI hypotheses are off: no AI SDK is installed and no key is set.
* MAIRA only reads repository files. It never runs repository code, installs its
  dependencies, runs notebooks or loads model files.
* Up to 20 analyses per hour (`MAIRA_JOBS_PER_CLIENT_PER_HOUR` in `devcontainer.json`).

## When you are done

Stop or delete the codespace at <https://github.com/codespaces> so it stops using your
quota. Codespaces also stop by themselves after a period of inactivity (30 minutes by
default). Reports live in memory only: choose **Download workspace** to keep one.
