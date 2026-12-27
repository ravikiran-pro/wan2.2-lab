#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  python3 -m venv "$ROOT/.venv"
fi

"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"
if [[ ! -f "$ROOT/.env" && -f "$ROOT/.env.example" ]]; then
  cp "$ROOT/.env.example" "$ROOT/.env"
fi
echo "Reel workflow ready. Put XAI_API_KEY in .env, then run:"
echo "  $ROOT/.venv/bin/python -m reel_workflow \"why airport coffee costs more\" --seconds 40"
