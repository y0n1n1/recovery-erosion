#!/usr/bin/env bash
# Whole experiment on one multi-GPU node: setup -> calibration (+ preflight in parallel) -> one training
# run per GPU until $DEADLINE (Europe/London) -> analysis -> results.tgz. Re-run after preemption: it resumes.
# Usage: bash launch.sh [NODE]. Node k runs entries k*NGPU.. of the arms.yaml order (default 0).
set -uo pipefail
cd "$(dirname "$0")"
export DEADLINE=${DEADLINE:-17:45}
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
FIRST_RUN=$(( ${1:-0} * NGPU ))
PY=.venv/bin/python
mkdir -p runs logs
log() { echo "[$(TZ=Europe/London date +%H:%M)] $*"; }

log "setup (pinned deps)"
bash scripts/setup_env.sh > logs/setup.log 2>&1 || { tail -30 logs/setup.log; echo "SETUP FAILED"; exit 1; }
$PY -c "from huggingface_hub import snapshot_download as d; d('${MODEL:-Qwen/Qwen3-0.6B}')" > logs/download.log 2>&1 || true

CAL=""
if [ ! -f config/bands.json ]; then
  log "calibration on GPU 0, preflight on GPU 1"
  ( CUDA_VISIBLE_DEVICES=0 $PY -m rerosion.calibrate --out config/bands.json.tmp ${CAL_ARGS:-} --set ${EXTRA_SET:-} \
      > runs/calibrate.log 2>&1 && mv config/bands.json.tmp config/bands.json ) &
  CAL=$!
fi
if [ ! -f logs/preflight.done ]; then
  CUDA_VISIBLE_DEVICES=$((NGPU > 1 ? 1 : 0)) PREFLIGHT_SET="${EXTRA_SET:-}" $PY scripts/preflight.py > logs/preflight.log 2>&1
fi
grep -E "^(CHECK|PREFLIGHT)" logs/preflight.log
BACKEND=$(cat logs/preflight.done 2>/dev/null || echo hf)
[ -n "$CAL" ] && wait "$CAL"
[ -f config/bands.json ] || { tail -30 runs/calibrate.log; echo "CALIBRATION FAILED"; exit 1; }
grep -E "^ *[0-9]+ |^bands:|^CALIBRATE" runs/calibrate.log

log "training $NGPU runs from order entry $FIRST_RUN (backend=$BACKEND) until $DEADLINE London"
PIDS=()
for ((g = 0; g < NGPU; g++)); do
  read -r ARM SEED < <($PY -c "import yaml;a,s=yaml.safe_load(open('config/arms.yaml'))['order'][$((FIRST_RUN + g))];print(a,s)")
  bash scripts/supervise.sh "$ARM" "$SEED" "$g" "$BACKEND" &
  PIDS+=($!)
done
while kill -0 "${PIDS[@]}" 2>/dev/null; do
  sleep "${PROGRESS_EVERY:-600}"
  log "progress"; for f in logs/[ABC]_s*.log; do echo "  $(basename "$f" .log): $(grep -E '^\[(train|eval)\]' "$f" | tail -1 | cut -c1-140)"; done
done
wait
grep -h "^STOPPED" logs/[ABC]_s*.log

log "analysis"
$PY analysis/analyze.py --runs runs --out runs/analysis > logs/analysis.log 2>&1 || tail -20 logs/analysis.log
cp logs/*.log runs/ 2>/dev/null; cp config/bands.json runs/
tar czf results.tgz runs
echo "ALL DONE -> results.tgz"
