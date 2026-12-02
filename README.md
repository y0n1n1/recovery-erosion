# Recovery erosion in agentic RL

Tests whether RL on a multi-turn maze agent erodes its ability to recover from mistakes, because
mistake-containing successes vanish from its own training data. Arms: A = GRPO, B = GRPO + recovery-only
replay, C = GRPO + all-success replay (`config/arms.yaml`).

## GPU command sheet (Quadrillion)
```
# Box 0 (1x RTX PRO 6000)
export HF_TOKEN=<token>; git clone https://github.com/y0n1n1/recovery-erosion && cd recovery-erosion && bash scripts/smoke.sh
bash scripts/calibrate.sh
# Fleet node i (2x RTX PRO 6000), 0-indexed:
export HF_TOKEN=<token>; git clone https://github.com/y0n1n1/recovery-erosion && cd recovery-erosion && bash scripts/launch_node.sh i
# 17:55 on every node (runs also self-stop at 17:54 London):
bash scripts/stop_all.sh
```
Logs: HF dataset `gabrielgramicelli/recovery-erosion-logs`, `runs/<run_id>/{train_steps,train_episodes,eval,showcase,events}.jsonl`.

## Implementation notes / deviations from the plan
- Training loop is custom (vLLM colocated for rollouts, HF model for gradients, weights reloaded into vLLM
  every step). If vLLM fails to start, runs fall back to HF `generate` automatically (logged as `backend`).
- Policy keeps fp32 master weights with bf16 autocast: lr 1e-6 updates are below bf16 resolution.
- Episodes are stored as exact token sequences (no re-templating); loss only on sampled assistant tokens.
  Single on-policy step, so the PPO ratio is 1 and the clip is inactive (kept for form).
- Turn budget: `min(2*shortest+4, max(24, shortest+4))`. The plan's hard cap of 24 made most 7x7/8x8
  perfect mazes unsolvable (shortest path up to 57).
- Resumed runs re-log steps after the last checkpoint; analysis keeps the last record per step.

## CPU
`pip install -r requirements.txt` (or CPU torch + transformers) then `pytest tests`;
analysis: `python analysis/analyze.py --download`.
