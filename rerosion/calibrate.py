"""Measure base-model pass@1 per difficulty level and write config/bands.json.

python -m rerosion.calibrate [--per-level 100] [--samples 4]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import torch

from .data import LEVELS, calibration_specs, pick_bands
from .rollout import ChatFormat, HFGenerator, run_episodes
from .train import ROOT, build_policy, load_config, try_vllm


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=100)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "config/bands.json"))
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args(argv)
    cfg = load_config(args.overrides)
    torch.manual_seed(0)

    generator = try_vllm(cfg, seed=0)
    if generator is None:
        model, tok = build_policy(cfg, "cuda" if torch.cuda.is_available() else "cpu")
        generator = HFGenerator(model, tok, 2 * cfg["hf_gen_batch_size"])
        if torch.cuda.is_available():  # HF fallback on GPU is ~10x slower than vLLM: shrink the sample to fit the budget
            args.per_level, args.samples = min(args.per_level, 25), min(args.samples, 2)
            print(f"[calibrate] HF fallback: per_level={args.per_level} samples={args.samples}", flush=True)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"])
    fmt = ChatFormat(tok)

    t0 = time.time()
    level_specs = calibration_specs(args.per_level)
    eps = run_episodes(generator, fmt, [s for _, s in level_specs for _ in range(args.samples)],
                       cfg["max_new_tokens"], cfg["temperature"])
    succ, n, invalid, turns = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    level_of = {s.maze_seed: lvl for lvl, s in level_specs}
    for ep in eps:
        lvl = level_of[ep.spec.maze_seed]
        succ[lvl] += ep.reward
        n[lvl] += 1
        invalid[lvl] += ep.env.actions.count("INVALID")
        turns[lvl] += len(ep.env.actions)
    pass1 = {lvl: succ[lvl] / n[lvl] for lvl in n}
    bands = pick_bands(pass1)
    levels = [{"level": l, "size": s, "loop_frac": f, "pass1": pass1[l], "invalid_rate": invalid[l] / max(turns[l], 1)}
              for l, (s, f) in enumerate(LEVELS)]
    with open(args.out, "w") as f:
        json.dump({"bands": bands, "levels": levels, "per_level": args.per_level, "samples": args.samples,
                   "backend": generator.name, "seconds": time.time() - t0}, f, indent=1)

    print(f"{'level':>5} {'size':>4} {'loop':>5} {'pass@1':>7} {'invalid':>8}")
    for l in levels:
        print(f"{l['level']:>5} {l['size']:>4} {l['loop_frac']:>5} {l['pass1']:>7.3f} {l['invalid_rate']:>8.3f}")
    print("bands:", " | ".join(f"b{b['band']}=L{b['level']}({b['size']},{b['loop_frac']}) p={b['base_pass1']:.2f}"
                               for b in bands))
    print(f"CALIBRATE: done in {time.time() - t0:.0f}s backend={generator.name} -> {args.out}")


if __name__ == "__main__":
    main()
