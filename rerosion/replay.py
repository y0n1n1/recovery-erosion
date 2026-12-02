"""FIFO buffers of successful training episodes, replayed with an NLL term (arms B and C)."""
from __future__ import annotations

import random
from collections import defaultdict, deque

from .rollout import Episode

KEEP_POLICIES = {
    "none": lambda ep: False,
    "recovery": lambda ep: ep.env.contains_recovery,
    "success": lambda ep: ep.reward == 1,
}


class ReplayBuffer:
    """Stores (token_ids, assistant_mask, maze_seed). An arm without replay is a buffer that keeps nothing."""

    def __init__(self, policy: str, capacity: int):
        self.policy = policy
        self.keep = KEEP_POLICIES[policy]
        self.items: deque = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.items)

    def add(self, episodes: list[Episode]) -> None:
        for ep in episodes:
            if self.keep(ep):
                self.items.append({"token_ids": ep.token_ids, "assistant_mask": ep.assistant_mask,
                                   "maze_seed": ep.spec.maze_seed})

    def sample(self, n: int, rng: random.Random) -> list[dict]:
        """Seed-uniform sampling: pick a maze_seed uniformly, then one of its stored episodes."""
        if not self.items:
            return []
        by_seed = defaultdict(list)
        for item in self.items:
            by_seed[item["maze_seed"]].append(item)
        seeds = sorted(by_seed)
        return [rng.choice(by_seed[rng.choice(seeds)]) for _ in range(n)]

    def state_dict(self) -> dict:
        return {"policy": self.policy, "items": list(self.items)}

    def load_state_dict(self, state: dict) -> None:
        self.items.extend(state["items"])
