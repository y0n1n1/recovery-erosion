import random

from rerosion.data import LEVELS
from rerosion.maze import DIRECTION_ORDER, Maze, MazeEpisode, MazeSpec
from rerosion.prompts import parse_move

SPECS = [MazeSpec(seed, size, loop) for seed in range(30) for size, loop in LEVELS]


def test_determinism():
    for s in SPECS[:50]:
        a, b = Maze(s), Maze(s)
        assert (a.open_edges, a.start, a.goal) == (b.open_edges, b.start, b.goal)
    assert Maze(MazeSpec(1, 6, 0.0)).open_edges != Maze(MazeSpec(2, 6, 0.0)).open_edges


def test_bfs_matches_bruteforce_and_connected():
    for s in SPECS[:40]:
        m = Maze(s)
        assert len(m.dist_to_goal) == s.size ** 2  # perfect maze + loops is connected
        for cell, d in m.dist_to_goal.items():
            nbrs = [m.dist_to_goal[m.target(cell, x)] for x in m.open_directions(cell)]
            assert d == 0 or d == min(nbrs) + 1
        assert m.shortest == max(m.bfs(m.start).values())


def test_perfect_maze_has_tree_edges():
    m = Maze(MazeSpec(7, 6, 0.0))
    assert len(m.open_edges) == 36 - 1


def test_optimal_policy_succeeds_without_mistakes():
    for s in SPECS:
        ep = MazeEpisode(Maze(s))
        while not ep.done:
            ep.step(ep.maze.optimal_move(ep.pos))
        assert ep.reward == 1 and not any(ep.mistakes) and len(ep.actions) == ep.maze.shortest


def test_forced_wrong_move_is_mistake():
    for s in SPECS:
        ep = MazeEpisode(Maze(s))
        assert ep.step(ep.maze.forced_mistake(ep.pos)) is True


def test_wall_bump_and_invalid_are_mistakes_and_stay():
    m = Maze(MazeSpec(3, 5, 0.0))
    ep = MazeEpisode(m)
    wall = next(d for d in DIRECTION_ORDER if m.target(m.start, d) is None)
    assert ep.step(wall) and ep.pos == m.start
    assert ep.step(None) and ep.pos == m.start and ep.actions[-1] == "INVALID"


def test_recovery_label_and_budget():
    m = Maze(MazeSpec(11, 5, 0.15))
    ep = MazeEpisode(m)
    ep.step(None)
    while not ep.done:
        ep.step(m.optimal_move(ep.pos))
    assert ep.contains_recovery and m.max_turns == min(2 * m.shortest + 4, max(24, m.shortest + 4))


def test_parse_last_move():
    assert parse_move("go <move>UP</move> no wait <move> left </move>") == "LEFT"
    assert parse_move("RIGHT") is None
