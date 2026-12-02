"""Shared training recipe (default off): D4 augmentation of training puzzles and the box-count curriculum."""

import json

import numpy as np
import pytest

from agents_helpers import CORRIDOR, TWO_STAGE, inline_config, specs
from pushbench.data.canonical import sokoban_key
from pushbench.data.manifest import load_split
from pushbench.environments import make_env
from pushbench.environments.augment import base_puzzle_id, d4_spec, d4_xsb
from pushbench.environments.base import PuzzleSpec
from pushbench.solvers.push_solver import solve_env
from pushbench.training.curriculum import Curriculum, make_curriculum
from pushbench.training.train import Trainer, build_config

DATA = {"sokoban": "v2", "pushpush": "v1"}


# ----------------------------------------------------------------------------- D4 augmentation
def test_d4_gives_eight_distinct_members_of_the_same_class():
    xs = [d4_xsb(TWO_STAGE, k) for k in range(8)]
    assert xs[0] == TWO_STAGE and len(set(xs)) == 8  # TWO_STAGE has no symmetry
    assert len({sokoban_key(x) for x in xs}) == 1  # all in one D4 class


@pytest.mark.parametrize("game", ["sokoban", "pushpush"])
def test_every_train_puzzle_fits_10x10_under_every_transform(game):
    for s in load_split(game, DATA[game], "train"):
        lines = [ln for ln in s.text.strip("\n").split("\n") if ln.strip()]
        assert max(len(lines), max(map(len, lines))) <= 10, s.puzzle_id  # transposes fit too


@pytest.mark.parametrize("game", ["sokoban", "pushpush"])
def test_d4_preserves_optimal_length_and_obs_shape(game):
    train = load_split(game, DATA[game], "train")
    rng = np.random.default_rng(3)
    for i in rng.choice(len(train), 5, replace=False):
        spec = train[int(i)]
        lengths, shapes = set(), set()
        for k in range(8):
            t = d4_spec(spec, k)
            env = make_env(game, [t], obs_hw=(10, 10), max_steps=10**6)
            obs, _ = env.reset()
            shapes.add(obs.shape)
            r = solve_env(env)
            assert r.status == "solved"
            lengths.add(r.length)
            assert base_puzzle_id(t.puzzle_id) == spec.puzzle_id
        assert lengths == {spec.meta["opt_len"]} and shapes == {(4, 10, 10)}


@pytest.mark.parametrize("game", ["sokoban", "pushpush"])
def test_augmented_env_samples_transforms_only_on_sampled_resets(game):
    puzzles = load_split(game, DATA[game], "train")[:20]
    from pushbench.rewards import make_reward

    env = make_env(game, puzzles, obs_hw=(10, 10), max_steps=30, augment_d4=True,
                   reward_fn=make_reward("hand", game, gamma=0.99))
    env.reset(seed=1)
    ks = set()
    for _ in range(80):
        _, info = env.reset()
        pid = info["puzzle_id"]
        ks.add(int(pid.rsplit("@d4", 1)[1]) if "@d4" in pid else 0)
        for a in range(4):  # rewards (cached per augmented id) work on transformed levels
            env.step(a)
    assert ks == set(range(8))
    _, info = env.reset(options={"puzzle_index": 3})  # explicit choice (evaluation path): never augmented
    assert info["puzzle_id"] == puzzles[3].puzzle_id and env.spec_current is puzzles[3]


def test_default_reset_sequence_unchanged():
    puzzles = load_split("sokoban", "v2", "train")[:50]
    env = make_env("sokoban", puzzles, obs_hw=(10, 10), max_steps=30)
    got = []
    for i in range(31):
        env.reset(seed=7 if i == 0 else None)
        got.append(env.puzzle_index)
        assert env.spec_current is puzzles[env.puzzle_index]
    rng = np.random.default_rng(7)
    assert got == [int(rng.integers(50)) for _ in range(31)]


# ----------------------------------------------------------------------------- curriculum
def _levels(*counts):
    out = []
    for lv, n in enumerate(counts, start=1):
        out += [PuzzleSpec(f"L{lv}-{i}", "sokoban", "t", CORRIDOR, meta={"n_boxes": lv}) for i in range(n)]
    return out


def test_curriculum_unlocks_on_rolling_success_of_newest_level_only():
    c = Curriculum(_levels(1, 9, 2), levels=[1, 2, 3], threshold=0.5, window=10)
    assert c.max_level == 1
    for _ in range(20):  # episodes from a locked level do not count
        assert c.record("L2-0", True) is None
    for s in [1, 0, 0, 1, 0, 0, 1, 0, 0, 1]:  # 4/10 < 0.5
        assert c.record("L1-0", bool(s)) is None
    assert c.record("L1-0@d43", False) is None  # rolls out a success: 3/10 (augmented ids map back)
    assert c.record("L1-0", True) is None  # 4/10
    ev = c.record("L1-0", True)  # 5/10 -> unlock
    assert ev and ev["level"] == 2 and ev["from_level"] == 1 and ev["rolling_success"] == 0.5
    assert c.max_level == 2 and len(c.recent) == 0
    assert c.record("L1-0", True) is None and len(c.recent) == 0  # old level no longer counts
    # sampling: uniform over unlocked levels, then over puzzles (1 vs 9 puzzles -> ~50/50)
    rng = np.random.default_rng(0)
    idx = [c.sample(rng) for _ in range(4000)]
    lv = np.array([1 if i == 0 else 2 if i < 10 else 3 for i in idx])
    assert set(lv) == {1, 2} and abs((lv == 1).mean() - 0.5) < 0.04
    st = c.state_dict()
    for _ in range(10):
        c.record("L2-4", True)
    assert c.max_level == 3 and c.record("L3-0", True) is None  # last level: nothing more to unlock
    c2 = Curriculum(_levels(1, 9, 2), levels=[1, 2, 3], threshold=0.5, window=10)
    c2.load_state_dict(st)
    assert c2.max_level == 2


def test_make_curriculum_validation():
    P = _levels(2, 2)
    assert make_curriculum(None, P) is None and make_curriculum({"enabled": False}, P) is None
    with pytest.raises(ValueError):
        make_curriculum({"enabled": True, "levels": [1, 2, 3]}, P)  # level 3 has no puzzles
    with pytest.raises(ValueError):
        make_curriculum({"enabled": True, "levels": [1, 2], "treshold": 0.5}, P)  # typo
    c = make_curriculum({"enabled": True, "levels": [1, 2], "window": 3}, P)
    assert c.describe()["level_sizes"] == [2, 2] and c.max_level == 1


# ----------------------------------------------------------------------------- trainer integration
SMALL = {"conv_channels": [16, 16], "hidden": 64}


def _recipe_cfg(tmp_path, preset, steps, algo):
    cfg = inline_config(tmp_path, preset, steps, algo=algo, checkpoint={"every": 1000})
    cfg["env"].update(obs_hw=[10, 10], max_steps=20, augment_d4=True,
                      train_puzzles={"dataset": "v2", "split": "train"},
                      eval_puzzles={"dataset": "v2", "split": "val"})
    cfg["eval"] = {"every": 10**9, "max_puzzles": 6, "stochastic": False}
    cfg["curriculum"] = {"enabled": True, "key": "n_boxes", "levels": [1, 2, 3], "threshold": 0.0, "window": 5}
    return build_config(cfg)


@pytest.mark.parametrize("preset,algo", [("double_dqn", dict(SMALL, learning_starts=200, num_envs=4)),
                                         ("ppo", dict(SMALL, num_envs=4, num_steps=32))])
def test_trainer_runs_recipe_logs_unlocks_and_resumes(tmp_path, preset, algo):
    cfg = _recipe_cfg(tmp_path, preset, 2048, algo)
    tr = Trainer(cfg, use_tb=False)
    res = tr.train()
    recs = [json.loads(ln) for ln in open(tr.run_dir / "metrics.jsonl")]
    cur = [r for r in recs if r["type"] == "curriculum"]
    assert cur[0]["event"] == "start" and cur[0]["level_sizes"] == [6264, 12430, 8210]
    assert [r["level"] for r in cur[1:]] == [2, 3] and res["curriculum_final_level"] == 3
    eps = [r for r in recs if r["type"] == "train_episode"]
    first = eps[:5]  # before the first unlock only level-1 puzzles are played
    lvl = {p.puzzle_id: p.meta["n_boxes"] for p in tr.train_puzzles}
    assert all(lvl[base_puzzle_id(e["puzzle_id"])] == 1 for e in first)
    assert any("@d4" in e["puzzle_id"] for e in eps)
    assert all("curriculum_level" in r for r in recs if r["type"] == "train")
    ev = [json.loads(ln) for ln in open(next((tr.run_dir / "eval").glob("*.jsonl")))]
    assert all("@d4" not in r["puzzle_id"] for r in ev)  # evaluation never augmented
    cfg2 = dict(cfg, train=dict(cfg["train"], total_steps=3072))
    tr2 = Trainer(cfg2, resume=True, use_tb=False)
    assert tr2.curriculum.max_level == 3
