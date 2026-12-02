"""Push-level solver: move-optimal, and its deadlock pruning never cuts a solvable state."""

from collections import deque

import numpy as np
import pytest

from pushbench.data import pushpush_gen, sokoban_gen
from pushbench.environments import make_env
from pushbench.environments.base import PuzzleSpec, actions_from_string
from pushbench.solvers.push_solver import PushSolver, solve_env

GEN = {"sokoban": sokoban_gen.generate_xsb, "pushpush": pushpush_gen.generate_xsb}


def bfs_length(env, start=None, limit=400_000):
    s0 = env._initial_state() if start is None else start
    seen = {s0}
    q = deque([(s0, 0)])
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


def make(game, text):
    env = make_env(game, [PuzzleSpec("x", game, "t", text)], obs_hw=(10, 10), max_steps=10**6)
    env.reset()
    return env


@pytest.mark.parametrize("game", ["sokoban", "pushpush"])
def test_optimal_length_matches_bfs_and_plan_replays(game):
    rng = np.random.default_rng(11)
    done = 0
    while done < 25:
        x = GEN[game](rng, 7, 7, int(rng.integers(1, 4)))
        if x is None:
            continue
        env = make(game, x)
        r = solve_env(env)
        b = bfs_length(env)
        if b == "limit":
            continue
        assert r.status == "solved" and r.length == b
        env.reset()
        te = False
        for a in actions_from_string(r.plan):
            _, _, te, _, _ = env.step(a)
        assert te and len(r.plan) == r.length
        done += 1


@pytest.mark.parametrize("game", ["sokoban", "pushpush"])
def test_pruning_is_sound_on_random_states(game):
    """From states reached by random play (many of them deadlocked), the solver's verdict
    (solvable with length L / unsolvable) must equal exhaustive BFS."""
    rng = np.random.default_rng(5)
    checked = deadlocks = 0
    while checked < 120:
        x = GEN[game](rng, 7, 7, int(rng.integers(2, 4)))
        if x is None:
            continue
        env = make(game, x)
        s = env._initial_state()
        for _ in range(int(rng.integers(5, 40))):
            s, _, _ = env._transition(s, int(rng.integers(4)))
        b = bfs_length(env, start=s)
        if b == "limit":
            continue
        r = solve_env(env, start=s, max_expansions=10**6)
        if b is None:
            assert r.status == "unsolvable"
            deadlocks += 1
        else:
            assert r.status == "solved" and r.length == b
        checked += 1
    assert deadlocks > 10  # the check actually exercised unsolvable states


def test_freeze_deadlock_detects_2x2_block_and_spares_free_pair():
    walls = np.ones((7, 7), bool)
    walls[1:6, 1:6] = False
    s = PushSolver(walls, [(1, 1), (1, 2), (5, 5), (5, 4)])
    w = s.w
    block = {2 * w + 2, 2 * w + 3, 3 * w + 2, 3 * w + 3}
    assert s.freeze_deadlock(2 * w + 2, block)  # 2x2 boxes in open floor, off target
    pair = {2 * w + 2, 2 * w + 3}
    assert not s.freeze_deadlock(2 * w + 2, pair)


def test_boxoban_hard_solved_fast():
    from pushbench.data.manifest import load_split

    for spec in load_split("sokoban", "v2", "test", tier="boxoban_hard")[:5]:
        env = make("sokoban", spec.text)
        r = solve_env(env, max_expansions=200_000)
        assert r.status == "solved" and r.length == spec.meta["opt_len"] and r.seconds < 10
