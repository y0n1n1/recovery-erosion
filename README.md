# Recovery erosion in agentic RL

Tests whether RL on a multi-turn maze agent erodes its ability to recover from mistakes, because
mistake-containing successes vanish from its own training data. Arms: A = GRPO, B = GRPO + recovery-only
replay, C = GRPO + all-success replay (`config/arms.yaml`).

## Run (one 8-GPU node)
```
git clone https://github.com/y0n1n1/recovery-erosion && cd recovery-erosion && bash launch.sh
# second node, same machine type: ... && bash launch.sh 1   (runs the next NGPU arms in config/arms.yaml)
```
setup -> calibration (GPU 0, writes `config/bands.json`) + preflight (GPU 1) -> one run per GPU from
`config/arms.yaml` order for `TRAIN_MINUTES` (default 60, fixed at first training start; `DEADLINE=HH:MM` overrides) -> `runs/analysis/summary.md` -> `results.tgz`.
Re-running resumes every stage. Logs: `runs/<run_id>/{train_steps,train_episodes,eval,showcase,events}.jsonl`.
Optional: with `HF_TOKEN` set, runs also mirror logs to HF dataset `gabrielgramicelli/recovery-erosion-logs`.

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
analysis: `python analysis/analyze.py --runs runs --out runs/analysis`.
