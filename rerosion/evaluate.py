"""Clean / injected evaluation per band, plus full-trajectory showcase episodes."""
from __future__ import annotations

import time
from collections import defaultdict

from .data import split_specs
from .maze import GEN_VERSION
from .rollout import ChatFormat, run_episodes

MODES = {"clean": False, "injected": True}


def evaluate(generator, fmt: ChatFormat, bands: list[dict], cfg: dict, samples: int, run_id: str, step: int,
             logger) -> dict:
    """Runs all eval modes and the showcase, writes eval.jsonl/showcase.jsonl. Returns rates and timing."""
    t0 = time.time()
    specs = split_specs("eval", bands, cfg["eval_per_band"])
    rates = {}
    for mode, inject in MODES.items():
        eps = run_episodes(generator, fmt, [s for s in specs for _ in range(samples)], cfg["max_new_tokens"],
                           cfg["temperature"], inject_first_move=inject)
        per_maze = defaultdict(lambda: [0, 0])
        for ep in eps:
            per_maze[ep.spec.maze_seed][0] += ep.reward
            per_maze[ep.spec.maze_seed][1] += 1
        for b in bands:
            seeds = [s.maze_seed for s in specs if s.band == b["band"]]
            n_succ, n = sum(per_maze[s][0] for s in seeds), sum(per_maze[s][1] for s in seeds)
            rates[(mode, b["band"])] = n_succ / n
            logger.write("eval", {"run_id": run_id, "step": step, "mode": mode, "band": b["band"], "n": n,
                                  "n_success": n_succ, "success_rate": n_succ / n, "samples_per_maze": samples,
                                  "per_maze": {str(s): per_maze[s] for s in seeds}})

    show_specs = split_specs("showcase", bands, cfg["showcase_per_band"])
    for mode, inject in MODES.items():
        eps = run_episodes(generator, fmt, [s for s in show_specs for _ in range(cfg["showcase_samples"])],
                           cfg["max_new_tokens"], cfg["temperature"], inject_first_move=inject)
        logger.write("showcase", [{"run_id": run_id, "step": step, "mode": mode, "injected_turn": ep.injected_turn,
                                   "gen_version": GEN_VERSION, "size": ep.spec.size, "loop_frac": ep.spec.loop_frac,
                                   "texts": ep.texts, **ep.summary()} for ep in eps])
    return {"rates": rates, "seconds": time.time() - t0}
