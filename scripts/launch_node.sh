#!/usr/bin/env bash
# Usage: bash scripts/launch_node.sh <i>   -> runs arms 2i (GPU 0) and 2i+1 (GPU 1) from config/arms.yaml, then exits.
set -euo pipefail
cd "$(dirname "$0")/.."
I=${1:?node index}
bash scripts/setup_env.sh
.venv/bin/python -c "from rerosion.logging_hf import download_file; import sys; sys.exit(0 if download_file('config/bands.json','config/bands.json') else 1)" \
  || { echo "LAUNCH: FAIL could not fetch config/bands.json from HF"; exit 1; }
mkdir -p logs pids
for GPU in 0 1; do
  IDX=$((2 * I + GPU))
  read -r ARM SEED < <(.venv/bin/python -c "import yaml;o=yaml.safe_load(open('config/arms.yaml'))['order'];a,s=o[$IDX];print(a,s)")
  RUN="${ARM}_s${SEED}"
  CUDA_VISIBLE_DEVICES=$GPU nohup .venv/bin/python -m rerosion.train --arm "$ARM" --seed "$SEED" > "logs/$RUN.log" 2>&1 &
  echo $! > "pids/$RUN.pid"
  echo "LAUNCHED $RUN gpu=$GPU pid=$!"
done
sleep 90
for f in logs/*.log; do echo "== $f"; grep -E "\[train\]|\[eval\]|Error|error" "$f" | tail -3 || true; done
echo "LAUNCH: done (runs continue in background; self-stop at deadline in config/base.yaml)"
