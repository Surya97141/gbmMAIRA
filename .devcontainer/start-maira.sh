#!/usr/bin/env bash
# Starts the MAIRA hosted app inside a GitHub Codespace (or any dev container).
# Same uvicorn flags as Dockerfile.hosted, but bound to 127.0.0.1: Codespaces
# forwards the port privately, to the codespace owner only. AI stays off: no AI SDK
# is installed and no provider or key is set.
set -euo pipefail
cd "$(dirname "$0")/.."

if python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status != 200)" 2>/dev/null; then
  echo "MAIRA is already running: open the PORTS tab and the 'MAIRA' port (8000)."
  exit 0
fi

echo "Starting MAIRA on port 8000. The app opens in a new browser tab when it is ready;"
echo "if it does not, open the PORTS tab and click the globe icon next to 'MAIRA'."
exec python -m uvicorn maira_hosted.app:create_app --factory --host 127.0.0.1 --port 8000 \
  --no-proxy-headers --no-server-header --limit-concurrency 64 \
  --timeout-keep-alive 5 --h11-max-incomplete-event-size 16384
