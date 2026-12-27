#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# The local identity helper uses modern Node ES modules.
if ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) >= 22 ? 0 : 1)' 2>/dev/null; then
  nvm_script="${NVM_DIR:-$HOME/.nvm}/nvm.sh"
  if [[ -s "$nvm_script" ]]; then
    source "$nvm_script" --no-use
    nvm use --silent 22
  fi
fi

# Visual page for typing a topic and watching the graph.
exec "$ROOT/.venv/bin/uvicorn" reel_workflow.web:app --host 127.0.0.1 --port 4317
