#!/usr/bin/env bash
# Usage: supervise.sh ARM SEED GPU BACKEND. Runs one training run; if it crashes before the deadline,
# restarts it (resuming from its checkpoint) with backend=hf, up to 3 attempts.
set -uo pipefail
cd "$(dirname "$0")/.."
ARM=$1; SEED=$2; GPU=$3; BACKEND=$4
RUN="${ARM}_s${SEED}"
for attempt in 1 2 3; do
  echo "[supervise] $RUN attempt=$attempt backend=$BACKEND gpu=$GPU" >> "logs/$RUN.log"
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m rerosion.train --arm "$ARM" --seed "$SEED" \
    --set "deadline=$DEADLINE" "backend=$BACKEND" ${EXTRA_SET:-} >> "logs/$RUN.log" 2>&1
  grep -q "^STOPPED $RUN" "logs/$RUN.log" && exit 0
  echo "[supervise] $RUN crashed (see logs/$RUN.log); restarting with backend=hf" | tee -a "logs/$RUN.log"
  BACKEND=hf
  sleep 5
done
