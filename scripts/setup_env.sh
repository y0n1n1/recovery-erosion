#!/usr/bin/env bash
# Idempotent: makes .venv contain the pinned requirements, verified by importing them.
# Tries uv (fast), then plain pip; fails loudly if neither yields a working environment.
set -uo pipefail
cd "$(dirname "$0")/.."
REQS=${REQS:-requirements.txt}
VENV="$PWD/.venv"
DEFAULT_CHECK='import torch, transformers, vllm, yaml, numpy, matplotlib; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
CHECK=${SETUP_CHECK:-$DEFAULT_CHECK}
export UV_LINK_MODE=copy
if [ -n "${FAST_DIR:-}" ]; then  # keep the venv on local disk, reachable as .venv
  export UV_CACHE_DIR=$FAST_DIR/uv-cache
  mkdir -p "$FAST_DIR"
  [ -L "$VENV" ] && rm "$VENV"
  [ -e "$VENV" ] || ln -s "$FAST_DIR/venv" "$VENV"
  VENV=$(readlink -f "$VENV")
fi
works() { "$VENV/bin/python" -c "$CHECK"; }

find_uv() {
  command -v uv && return
  python3 -m pip install -q uv 2>/dev/null || python3 -m pip install -q --user --break-system-packages uv 2>/dev/null
  python3 -m uv --version >/dev/null 2>&1 && { echo "python3 -m uv"; return; }
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1
  [ -x "$HOME/.local/bin/uv" ] && echo "$HOME/.local/bin/uv"
}

works 2>/dev/null && exit 0
echo "[setup] python: $(python3 --version)"
UV=$(find_uv)
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV" || { rm -rf "$VENV"; [ -n "$UV" ] && $UV venv --python python3 "$VENV"; }
if [ -n "$UV" ] && $UV pip install --python "$VENV/bin/python" -r "$REQS" && works; then
  exit 0
fi
echo "[setup] uv path failed; trying pip"
"$VENV/bin/python" -m ensurepip -q 2>/dev/null
"$VENV/bin/python" -m pip install -q --upgrade pip && "$VENV/bin/python" -m pip install -r "$REQS" && works && exit 0
echo "[setup] FAILED: .venv cannot import the requirements"
exit 1
