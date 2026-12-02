"""Text interface between the maze and the model: system prompt, observations, action parsing."""
from __future__ import annotations

import re

from .maze import DIRECTION_ORDER, MazeEpisode

SYSTEM_PROMPT = (
    "You are navigating a grid maze. Rows increase downward, columns increase to the right. "
    "UP decreases the row, DOWN increases the row, LEFT decreases the column, RIGHT increases the column. "
    "You only see which directions are open from your current cell. Reach the goal before you run out of moves. "
    "Each turn, think briefly if needed, then answer with exactly one move in the form "
    "<move>UP</move>, <move>DOWN</move>, <move>LEFT</move> or <move>RIGHT</move>."
)

_MOVE_RE = re.compile(r"<move>\s*(UP|DOWN|LEFT|RIGHT)\s*</move>", re.IGNORECASE)


def format_observation(ep: MazeEpisode) -> str:
    (r, c), (gr, gc) = ep.pos, ep.maze.goal
    open_dirs = ", ".join(ep.maze.open_directions(ep.pos)) or "none"
    return f"Position: ({r}, {c}). Goal: ({gr}, {gc}).\nOpen directions: {open_dirs}\nMoves left: {ep.turns_left}"


def parse_move(text: str) -> str | None:
    """Direction in the last <move> tag, or None if unparseable."""
    matches = _MOVE_RE.findall(text)
    return matches[-1].upper() if matches else None


def format_move(direction: str) -> str:
    assert direction in DIRECTION_ORDER
    return f"<move>{direction}</move>"
