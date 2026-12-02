"""Partially observed grid maze. Fully determined by (GEN_VERSION, maze_seed, size, loop_frac).

Never change the generator after launch: logs and visuals regenerate mazes from these four values.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

GEN_VERSION = "maze-v1"
MAX_TURNS_CAP = 24
DIRECTIONS = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
DIRECTION_ORDER = ("UP", "DOWN", "LEFT", "RIGHT")

Cell = tuple[int, int]


def _edge(a: Cell, b: Cell) -> tuple[Cell, Cell]:
    return (a, b) if a <= b else (b, a)


@dataclass(frozen=True)
class MazeSpec:
    maze_seed: int
    size: int
    loop_frac: float
    band: int = -1


class Maze:
    def __init__(self, spec: MazeSpec):
        self.spec = spec
        n = spec.size
        rng = random.Random(spec.maze_seed)
        self.open_edges: set[tuple[Cell, Cell]] = set()

        start_cell = (rng.randrange(n), rng.randrange(n))
        visited = {start_cell}
        stack = [start_cell]
        while stack:
            cur = stack[-1]
            nbrs = [nb for nb in self._grid_neighbours(cur) if nb not in visited]
            if not nbrs:
                stack.pop()
                continue
            nb = rng.choice(nbrs)
            self.open_edges.add(_edge(cur, nb))
            visited.add(nb)
            stack.append(nb)

        walls = sorted(
            _edge(a, b)
            for a in self.cells()
            for b in self._grid_neighbours(a)
            if a < b and _edge(a, b) not in self.open_edges
        )
        rng.shuffle(walls)
        self.open_edges.update(walls[: round(spec.loop_frac * len(walls))])

        self.start: Cell = (rng.randrange(n), rng.randrange(n))
        from_start = self.bfs(self.start)
        far = max(from_start.values())
        self.goal: Cell = rng.choice(sorted(c for c, d in from_start.items() if d == far))
        self.dist_to_goal = self.bfs(self.goal)
        self.shortest = self.dist_to_goal[self.start]
        # The 24-turn cap never cuts below shortest + 4, so every maze stays solvable.
        self.max_turns = min(2 * self.shortest + 4, max(MAX_TURNS_CAP, self.shortest + 4))

    def cells(self):
        n = self.spec.size
        return [(r, c) for r in range(n) for c in range(n)]

    def _grid_neighbours(self, cell: Cell) -> list[Cell]:
        n = self.spec.size
        out = []
        for d in DIRECTION_ORDER:
            dr, dc = DIRECTIONS[d]
            r, c = cell[0] + dr, cell[1] + dc
            if 0 <= r < n and 0 <= c < n:
                out.append((r, c))
        return out

    def target(self, cell: Cell, direction: str) -> Cell | None:
        """Cell reached by moving `direction`, or None if a wall blocks it."""
        dr, dc = DIRECTIONS[direction]
        nxt = (cell[0] + dr, cell[1] + dc)
        return nxt if _edge(cell, nxt) in self.open_edges else None

    def open_directions(self, cell: Cell) -> list[str]:
        return [d for d in DIRECTION_ORDER if self.target(cell, d) is not None]

    def bfs(self, source: Cell) -> dict[Cell, int]:
        dist = {source: 0}
        q = deque([source])
        while q:
            cur = q.popleft()
            for d in DIRECTION_ORDER:
                nxt = self.target(cur, d)
                if nxt is not None and nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    q.append(nxt)
        return dist

    def optimal_move(self, cell: Cell) -> str:
        return next(d for d in self.open_directions(cell) if self.dist_to_goal[self.target(cell, d)] < self.dist_to_goal[cell])

    def forced_mistake(self, cell: Cell) -> str:
        """Move used for injected evals: an open move that increases distance, else a wall bump."""
        for d in self.open_directions(cell):
            if self.dist_to_goal[self.target(cell, d)] > self.dist_to_goal[cell]:
                return d
        walls = [d for d in DIRECTION_ORDER if self.target(cell, d) is None]
        return walls[0] if walls else self.open_directions(cell)[0]


@dataclass
class MazeEpisode:
    """One rollout in a maze. `step(None)` means invalid output (counts as a wall bump)."""

    maze: Maze
    extra_turns: int = 0
    pos: Cell = None
    positions: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    mistakes: list = field(default_factory=list)
    reward: int = 0

    def __post_init__(self):
        self.pos = self.maze.start
        self.positions = [self.pos]

    @property
    def turn_budget(self) -> int:
        return self.maze.max_turns + self.extra_turns

    @property
    def turns_left(self) -> int:
        return self.turn_budget - len(self.actions)

    @property
    def done(self) -> bool:
        return self.reward == 1 or self.turns_left <= 0

    @property
    def contains_recovery(self) -> bool:
        return self.reward == 1 and any(self.mistakes)

    def step(self, direction: str | None) -> bool:
        """Apply one move; returns whether it was a MISTAKE."""
        assert not self.done
        nxt = self.maze.target(self.pos, direction) if direction in DIRECTIONS else None
        d = self.maze.dist_to_goal
        mistake = nxt is None or d[nxt] > d[self.pos]
        if nxt is not None:
            self.pos = nxt
        self.actions.append(direction if direction in DIRECTIONS else "INVALID")
        self.mistakes.append(bool(mistake))
        self.positions.append(self.pos)
        if self.pos == self.maze.goal:
            self.reward = 1
        return mistake
