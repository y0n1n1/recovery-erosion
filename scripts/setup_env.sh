#!/usr/bin/env bash
# Idempotent: creates .venv with pinned requirements (uses uv when available for speed).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -f .venv/.ready ]; then
  python3 -m pip install -q uv 2>/dev/null || true
  if python3 -m uv --version >/dev/null 2>&1; then
    python3 -m uv venv -q --python python3 .venv
    VIRTUAL_ENV=.venv python3 -m uv pip install -q -r requirements.txt
  else
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r requirements.txt
  fi
  touch .venv/.ready
fi
export HF_HUB_ENABLE_HF_TRANSFER=0
