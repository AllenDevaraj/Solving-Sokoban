"""Generated-reward plumbing: code checks, restricted views, output validation."""

import numpy as np
import pytest

from pushbench.data.manifest import load_split
from pushbench.environments import make_env
from pushbench.environments.base import RIGHT, PuzzleSpec
from pushbench.reward_search.sandbox import RewardCodeError, check_source, load_candidate
from pushbench.rewards.generated import GeneratedReward

GOOD_SOKOBAN = '''
def prepare(static):
    return {"n": static["n_boxes"]}

def compute_reward(prev, next, event, static, cache):
    progress = next["boxes_on_target"] - prev["boxes_on_target"]
    bonus = 10.0 if event["success"] else 0.0
    return bonus + progress - 0.01, {"bonus": bonus, "progress": progress, "step": -0.01}
'''

GOOD_PUSHPUSH = '''
def prepare(static):
    return {"targets": np.argwhere(static["targets"])}

def compute_reward(prev, next, event, static, cache):
    d = lambda s: float(np.abs(s["boxes"][:, None, :] - cache["targets"][None]).sum(-1).min(1).sum())
    shaping = d(prev) - d(next)
    return (10.0 if event["success"] else 0.0) + 0.1 * shaping, {"shaping": shaping}
'''


@pytest.mark.parametrize("src", [
    "import os\ndef compute_reward(p, n, e, s, c):\n    return 0.0, {}",
    "def compute_reward(p, n, e, s, c):\n    return open('x').read(), {}",
    "def compute_reward(p, n, e, s, c):\n    return p.__class__, {}",
    "def compute_reward(p, n, e, s, c):\n    np.save('x', 1)\n    return 0.0, {}",
    "def compute_reward(p, n, e, s, c):\n    while True:\n        pass",
    "x = __import__('os')\ndef compute_reward(p, n, e, s, c):\n    return 0.0, {}",
    "def reward(p, n, e, s, c):\n    return 0.0, {}",
    "print('hi')\ndef compute_reward(p, n, e, s, c):\n    return 0.0, {}",
])
def test_forbidden_code_rejected(src):
    with pytest.raises(RewardCodeError):
        load_candidate(src)


def test_good_code_accepted():
    check_source(GOOD_SOKOBAN)
    assert callable(load_candidate(GOOD_SOKOBAN)["compute_reward"])


def test_generated_reward_runs_in_sokoban_env():
    text = "#######\n#@$ ..#\n#  $  #\n#######"
    rf = GeneratedReward(GOOD_SOKOBAN, "sokoban")
    env = make_env("sokoban", [PuzzleSpec("g", "sokoban", "t", text)], obs_hw=(10, 10), max_steps=50, reward_fn=rf)
    env.reset()
    _, r, *_ = env.step(RIGHT)  # pushes box from col 2 to col 3: not a target
    assert r == pytest.approx(-0.01)
    _, r, _, _, info = env.step(RIGHT)  # box to col 4 = target
    assert r == pytest.approx(0.99) and info["reward_components"]["progress"] == 1.0


def test_generated_reward_runs_in_pushpush_env():
    specs = load_split("pushpush", "v1", "val")[:5]
    env = make_env("pushpush", specs, obs_hw=(10, 10), max_steps=40, reward_fn=GeneratedReward(GOOD_PUSHPUSH, "pushpush"))
    rng = np.random.default_rng(0)
    for i in range(5):
        env.reset(options={"puzzle_index": i})
        for _ in range(40):
            _, r, te, tr, info = env.step(int(rng.integers(4)))
            assert np.isfinite(r) and "shaping" in info["reward_components"]
            if te or tr:
                break


def test_views_are_read_only_and_leak_nothing():
    leaks = '''
def compute_reward(prev, next, event, static, cache):
    keys = set(prev) | set(next) | set(event) | set(static)
    bad = keys & {"puzzle_id", "id", "tier", "opt_len", "solution", "plan", "meta", "spec", "source"}
    if bad:
        raise ValueError(str(bad))
    static["walls"][0, 0] = False
    return 0.0, {}
'''
    spec = load_split("sokoban", "v1", "val")[0]
    env = make_env("sokoban", [spec], obs_hw=(10, 10), max_steps=10, reward_fn=GeneratedReward(leaks, "sokoban"))
    env.reset()
    with pytest.raises(ValueError, match="read-only"):
        env.step(0)


def test_non_finite_or_malformed_outputs_rejected():
    for body in ("return float('nan'), {}", "return 1e9, {}", "return 1.0", "return 1.0, {'a': 'x'}"):
        src = f"def compute_reward(prev, next, event, static, cache):\n    {body}\n"
        env = make_env("sokoban", [load_split("sokoban", "v1", "val")[0]], obs_hw=(10, 10), max_steps=5,
                       reward_fn=GeneratedReward(src, "sokoban"))
        env.reset()
        with pytest.raises(RewardCodeError):
            env.step(0)
