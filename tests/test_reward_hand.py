"""Potential-based shaping: telescoping, terminal/timeout handling, potential values."""

import numpy as np
import pytest

from pushbench.data.manifest import load_split
from pushbench.environments import make_env
from pushbench.environments.base import RIGHT, PuzzleSpec, actions_from_string
from pushbench.rewards import make_reward
from pushbench.solvers.search import astar

OBS = {"sokoban": (10, 10), "pushpush": (10, 10)}


def env_with(name, specs, gamma=0.97, max_steps=60):
    return make_env(name, specs, obs_hw=OBS[name], max_steps=max_steps, reward_fn=make_reward("hand", name, gamma=gamma))


def test_sokoban_potential_values():
    text = "########\n#@ $  .#\n########"
    env = env_with("sokoban", [PuzzleSpec("c", "sokoban", "t", text)])
    env.reset()
    assert env.reward_fn.phi(env.state) == -3.0
    _, r, *_ = env.step(RIGHT)  # walk, potential unchanged
    assert r == pytest.approx(-0.01 + 0.97 * -3 + 3)
    _, r, *_ = env.step(RIGHT)  # push: potential -3 -> -2
    assert r == pytest.approx(-0.01 + 0.97 * -2 + 3)
    env.step(RIGHT)
    _, r, te, _, info = env.step(RIGHT)  # solved: phi(next) := 0
    assert te and r == pytest.approx(10 - 0.01 + 0 + 1)


def test_idle_safe_shaping_makes_idle_moves_cost_the_step():
    # shaping_gamma=1: a move that changes nothing gets 0 shaping (nets -step_cost); pushes and the
    # solve keep the same shaping size as the default hand reward
    text = "########\n#@ $  .#\n########"
    rf = make_reward("hand", "sokoban", gamma=0.97, shaping_gamma=1.0)
    env = make_env("sokoban", [PuzzleSpec("c", "sokoban", "t", text)], obs_hw=OBS["sokoban"], max_steps=60,
                   reward_fn=rf)
    env.reset()
    _, r, *_ = env.step(RIGHT)  # walk: potential unchanged
    assert r == pytest.approx(-0.01)
    _, r, *_ = env.step(RIGHT)  # push: potential -3 -> -2
    assert r == pytest.approx(-0.01 + 1.0)
    env.step(RIGHT)
    _, r, te, _, _ = env.step(RIGHT)  # solved: phi(next) := 0
    assert te and r == pytest.approx(10 - 0.01 + 1.0)
    from pushbench.environments.base import LEFT
    env.reset()
    _, r, *_ = env.step(LEFT)  # bump into the wall: nothing changes
    assert r == pytest.approx(-0.01)


def test_assignment_uses_min_cost_matching():
    import itertools

    from pushbench.rewards.hand import _per_target_push_dist

    text = "#########\n#.  $$ .#\n# $ @  .#\n#########"
    env = env_with("sokoban", [PuzzleSpec("m", "sokoban", "t", text)])
    env.reset()
    lv = env.level
    maps = [_per_target_push_dist(lv.walls, t) for t in lv.target_list]
    boxes = sorted(env.state.boxes)
    brute = min(sum(maps[t][b] for b, t in zip(boxes, perm)) for perm in itertools.permutations(range(len(maps))))
    assert env.reward_fn.phi(env.state) == -float(brute)


@pytest.mark.parametrize("name", ["sokoban", "pushpush"])
def test_shaping_telescopes_on_random_and_optimal_episodes(name):
    gamma = 0.95
    specs = load_split(name, "v1", "val")[:15]
    env = env_with(name, specs, gamma=gamma)
    rng = np.random.default_rng(0)
    for i, spec in enumerate(specs):
        for mode in ("random", "optimal"):
            env.reset(options={"puzzle_index": i})
            phi0 = env.reward_fn.phi(env.state)
            if mode == "optimal":
                plan = astar(env).plan
                actions = actions_from_string(plan)
            else:
                actions = rng.integers(4, size=env.max_steps)
            disc_shaping, t = 0.0, 0
            for a in actions:
                _, _, te, tr, info = env.step(int(a))
                disc_shaping += gamma ** t * info["reward_components"]["shaping"]
                t += 1
                if te or tr:
                    break
            phi_T = 0.0 if te else env.reward_fn.phi(env.state)
            assert disc_shaping == pytest.approx(gamma ** t * phi_T - phi0, abs=1e-9)
            if mode == "optimal":
                assert te


def test_solved_states_have_zero_potential_even_without_override():
    for name in ("sokoban", "pushpush"):
        spec = load_split(name, "v1", "val")[0]
        env = env_with(name, [spec])
        env.reset()
        plan = astar(env).plan
        for a in actions_from_string(plan):
            env.step(a)
        assert env.is_solved(env.state) and env.reward_fn.phi(env.state) == 0.0


def test_pushpush_potential_is_manhattan_assignment():
    text = "########\n#@$  . #\n#   $ .#\n########"
    env = env_with("pushpush", [PuzzleSpec("pp", "pushpush", "t", text)])
    env.reset()
    # boxes (1,2),(2,4); targets (1,5),(2,6): best = 3 + 2
    assert env.reward_fn.phi(env.state) == -5.0
