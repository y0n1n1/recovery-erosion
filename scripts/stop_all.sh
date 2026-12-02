#!/usr/bin/env bash
# SIGTERM every run on this node; runs write final logs, push to HF and print STOPPED lines.
set -uo pipefail
cd "$(dirname "$0")/.."
for p in pids/*.pid; do [ -f "$p" ] && kill -TERM "$(cat "$p")" 2>/dev/null; done
for _ in $(seq 1 60); do
  alive=0; for p in pids/*.pid; do [ -f "$p" ] && kill -0 "$(cat "$p")" 2>/dev/null && alive=1; done
  [ $alive = 0 ] && break; sleep 5
done
for f in logs/*.log; do
  run=$(basename "$f" .log)
  grep -h "^STOPPED" "$f" || echo "STOPPED $run step=$(grep -o 'step=[0-9]*' "$f" | tail -1 | cut -d= -f2) (no clean exit)"
done
