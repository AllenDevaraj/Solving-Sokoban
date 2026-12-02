"""A* optimality and pruning soundness, checked against plain breadth-first search."""

from collections import deque

import numpy as np

from pushbench.data.manifest import load_split
from pushbench.data.sokoban_gen import generate_xsb
from pushbench.environments import make_env
from pushbench.environments.base import PuzzleSpec, actions_from_string
from pushbench.solvers.search import astar, sokoban_push_distances


def bfs_length(env, limit=300_000):
    start = env._initial_state()
    seen = {start}
    q = deque([(start, 0)])
    while q:
        s, d = q.popleft()
        if env.is_solved(s):
            return d
        for a in range(4):
            n, moved, _ = env._transition(s, a)
            if moved and n not in seen:
                seen.add(n)
                q.append((n, d + 1))
        if len(seen) > limit:
            return "limit"
    return None


def _env(name, text, **kw):
    env = make_env(name, [PuzzleSpec("x", name, "t", text)], obs_hw=(10, 10), max_steps=10_000, **kw)
    env.reset()
    return env


def replay_solves(env, plan):
    env.reset()
    te = False
    for a in actions_from_string(plan):
        _, _, te, _, _ = env.step(a)
    return te


def test_astar_matches_bfs_on_generated_sokoban():
    rng = np.random.default_rng(5)
    checked = 0
    while checked < 25:
        x = generate_xsb(rng, 7, 7, int(rng.integers(1, 4)))
        if x is None:
            continue
        env = _env("sokoban", x)
        r = astar(env)
        b = bfs_length(env)
        assert r.status == "solved" and r.length == b
        assert replay_solves(env, r.plan)
        checked += 1


def test_astar_matches_bfs_on_pushpush():
    """Corner pruning must never cut an optimal solution (A* length == BFS length)."""
    specs = load_split("pushpush", "v1", "val")[::6]
    for s in specs:
        env = _env("pushpush", s.text)
        r = astar(env)
        b = bfs_length(env)
        if b == "limit":
            continue
        assert r.status == "solved" and r.length == b == s.meta["opt_len"], s.puzzle_id
        assert replay_solves(env, r.plan)


def test_pushpush_corner_box_is_unsolvable():
    env = _env("pushpush", "######\n#$  .#\n# @  #\n######")
    assert astar(env).status == "unsolvable" and bfs_length(env) is None


def test_unsolvable_detection_is_a_proof():
    # box in a corner that is not a target: dead
    text = "#####\n#$ .#\n# @ #\n#####"
    env = _env("sokoban", text)
    r = astar(env)
    assert r.status == "unsolvable" and bfs_length(env) is None


def test_push_distance_requires_room_behind_box():
    text = "#####\n#.$@#\n#####"  # box can be pushed left once onto target
    from pushbench.environments.sokoban import parse_xsb

    walls, targets, player, boxes = parse_xsb(text)
    d = sokoban_push_distances(walls, [tuple(t) for t in np.argwhere(targets)])
    assert d[1, 1] == 0 and d[1, 2] == 1
    assert d[1, 3] > 100  # pushing from col 3 needs the player at col 4, which is wall


def test_budget_is_reported_not_unsolvable():
    hard = load_split("sokoban", "v1", "test", tier="boxoban_medium")[0]
    env = _env("sokoban", hard.text)
    r = astar(env, max_expansions=50)
    assert r.status == "budget" and r.plan is None


def test_stored_optimal_lengths_are_consistent_with_plans():
    for s in load_split("sokoban", "v1", "val")[:30]:
        env = _env("sokoban", s.text)
        r = astar(env)
        assert r.length == s.meta["opt_len"]
