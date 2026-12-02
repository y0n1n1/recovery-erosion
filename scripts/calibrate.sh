#!/usr/bin/env bash
# Base-model pass@1 per level -> config/bands.json -> pushed to HF (config/bands.json).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup_env.sh
.venv/bin/python -m rerosion.calibrate 2>&1 | grep -v -E "^(INFO|WARNING|\[rank)" | tail -20
.venv/bin/python - <<'PY'
from rerosion.logging_hf import push_file, push_folder
ok = push_file("config/bands.json", "config/bands.json", "calibration: bands.json")
push_folder("config", "config", "config snapshot")
push_file("rerosion/maze.py", "rerosion/maze.py", "maze generator snapshot")
print("CALIBRATE PUSH:", "PASS" if ok else "FAIL")
PY
