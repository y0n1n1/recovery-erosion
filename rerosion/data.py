"""Difficulty levels, bands and the fixed, disjoint seed ranges for every data split."""
from __future__ import annotations

import json
from pathlib import Path

from .maze import MazeSpec

LEVELS = [(size, loop) for size in (4, 5, 6, 7, 8) for loop in (0.0, 0.15)]
BAND_TARGETS = (0.05, 0.20, 0.35, 0.50, 0.70)

SEED_BASE = {"train": 1_000_000, "eval": 2_000_000, "showcase": 3_000_000, "calibration": 4_000_000}
SPLIT_SIZE = {"train": 1000, "eval": 30, "showcase": 4}
_STRIDE = 100_000  # per band/level offset inside a split; must exceed every split size


def load_bands(path: str | Path) -> list[dict]:
    """bands.json: list of {band, size, loop_frac, base_pass1}, ordered hardest (band 0) to easiest."""
    return json.loads(Path(path).read_text())["bands"]


def split_specs(split: str, bands: list[dict], per_band: int | None = None) -> list[MazeSpec]:
    n = per_band if per_band is not None else SPLIT_SIZE[split]
    return [
        MazeSpec(SEED_BASE[split] + b["band"] * _STRIDE + i, b["size"], b["loop_frac"], b["band"])
        for b in bands
        for i in range(n)
    ]


def calibration_specs(per_level: int) -> list[tuple[int, MazeSpec]]:
    return [
        (lvl, MazeSpec(SEED_BASE["calibration"] + lvl * _STRIDE + i, size, loop))
        for lvl, (size, loop) in enumerate(LEVELS)
        for i in range(per_level)
    ]


def pick_bands(pass1_by_level: dict[int, float]) -> list[dict]:
    """Choose 5 distinct levels whose base pass@1 is closest to BAND_TARGETS (greedy, hardest target first)."""
    remaining = dict(pass1_by_level)
    bands = []
    for band, target in enumerate(BAND_TARGETS):
        lvl = min(remaining, key=lambda l: (abs(remaining[l] - target), l))
        size, loop = LEVELS[lvl]
        bands.append({"band": band, "level": lvl, "size": size, "loop_frac": loop,
                      "base_pass1": remaining.pop(lvl), "target": target})
    return bands
