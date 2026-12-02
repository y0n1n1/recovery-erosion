#!/usr/bin/env bash
# Whole experiment on one multi-GPU node: setup -> calibration (+ preflight in parallel) -> one training
# run per GPU for $TRAIN_MINUTES (default 60, counted from first training start; or until $DEADLINE HH:MM London)
# -> analysis -> results.tgz. Re-run after preemption: it resumes with the same end time.
# Usage: bash launch.sh [NODE]. Node k runs entries k*NGPU.. of the arms.yaml order (default 0).
set -uo pipefail
cd "$(dirname "$0")"
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
FIRST_RUN=$(( ${1:-0} * NGPU ))
PY=.venv/bin/python
mkdir -p runs logs
log() { echo "[$(TZ=Europe/London date +%H:%M)] $*"; }

# Local disk for venv and model cache: the workspace may be a slow network filesystem.
# A candidate must be writable, have >=30 GB free, not be a network mount, and allow executing files.
can_exec() { mkdir -p "$1/rerosion" 2>/dev/null && cp /bin/true "$1/rerosion/.exec_test" 2>/dev/null && "$1/rerosion/.exec_test"; }
for d in /dev/shm /tmp /var/tmp "$HOME"; do
  fstype=$(df -T "$d" 2>/dev/null | awk 'NR==2{print $2}'); free_gb=$(df -BG --output=avail "$d" 2>/dev/null | awk 'NR==2{print $1+0}')
  if [[ ${free_gb:-0} -ge 30 && $fstype != fuse* && $fstype != nfs* ]] && can_exec "$d"; then export FAST_DIR=$d/rerosion; break; fi
done
export HF_HOME=${HF_HOME:-${FAST_DIR:-$HOME/.cache}/hf}
log "local cache dir: ${FAST_DIR:-none (using repo dir)}"

log "setup (pinned deps)"
{ bash scripts/setup_env.sh || { [ -L .venv ] && rm .venv && echo "[setup] retrying in repo dir" && FAST_DIR= bash scripts/setup_env.sh; }; } > logs/setup.log 2>&1 \
  || { tail -30 logs/setup.log; echo "SETUP FAILED"; exit 1; }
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

if [ -z "${DEADLINE:-}" ]; then
  [ -f logs/train_until ] || TZ=Europe/London date -d "+${TRAIN_MINUTES:-60} min" +%H:%M > logs/train_until
  DEADLINE=$(cat logs/train_until)
fi
export DEADLINE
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
