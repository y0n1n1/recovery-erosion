#!/usr/bin/env bash
# GPU smoke test. Prints PASS/FAIL per check and a final "SMOKE: PASS|FAIL <reason>" line.
set -uo pipefail
cd "$(dirname "$0")/.."
if bash scripts/setup_env.sh > smoke_setup.log 2>&1; then echo "CHECK install: PASS"; else
  echo "CHECK install: FAIL"; tail -20 smoke_setup.log; echo "SMOKE: FAIL install"; exit 1; fi
.venv/bin/python scripts/smoke.py
