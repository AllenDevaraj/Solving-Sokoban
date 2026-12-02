"""PushWorld adapter vs the vendored DeepMind reference implementation."""

import glob
import os

import numpy as np
import pytest
import yaml
from gymnasium.utils.env_checker import check_env

from pushbench.data.manifest import DATASETS
from pushbench.environments.base import DOWN, LEFT, RIGHT, UP, PuzzleSpec, actions_from_string
from pushbench.environments.pushworld import TO_PW_ACTION, PushWorldEnv, load_reference_puzzle
from third_party.pushworld.puzzle import Actions

RAW = DATASETS / "raw" / "pushworld"


def env_for(text, obs=(14, 14), max_goals=2, max_steps=100):
    return PushWorldEnv([PuzzleSpec("p", "pushworld", "t", text)], obs_hw=obs, max_steps=max_steps, max_goals=max_goals)


def test_action_mapping():
    assert TO_PW_ACTION == {UP: Actions.UP, DOWN: Actions.DOWN, LEFT: Actions.LEFT, RIGHT: Actions.RIGHT}


@pytest.mark.parametrize("level", ["level1", "level2", "level3", "level4"])
def test_official_solutions_replay_exactly(level):
    files = sorted(glob.glob(str(RAW / "puzzles" / level / "*.pwp")))
    assert files
    for f in files:
        name = os.path.basename(f)[:-4]
        plan = yaml.safe_load(open(RAW / "solutions" / level / f"{name}.yaml"))["plan"]
        env = env_for(open(f).read(), obs=(60, 60), max_goals=8, max_steps=10_000)
        env.reset()
        acts = actions_from_string(plan)
        for i, a in enumerate(acts):
            _, r, te, tr, _ = env.step(a)
            assert te == (i == len(acts) - 1), f"{name}: success at step {i} of {len(acts)}"


def _random_level0(n=40, seed=0):
    files = sorted(glob.glob(str(RAW / "level0" / "*" / "train" / "*.pwp")))
    rng = np.random.default_rng(seed)
    return [files[i] for i in rng.choice(len(files), n, replace=False)]


def test_differential_random_walks_against_reference():
    """Our env state equals the reference model's state after every random action."""
    rng = np.random.default_rng(1)
    for f in _random_level0():
        text = open(f).read()
        ref = load_reference_puzzle(text)
        env = env_for(text)
        env.reset()
        s = ref.initial_state
        for _ in range(200):
            a = int(rng.integers(4))
            s = ref.get_next_state(s, TO_PW_ACTION[a])
            _, _, te, tr, info = env.step(a)
            assert env.state == s
            assert te == ref.is_goal_state(s)
            if te or tr:
                break


def test_encoding_matches_reference_object_cells():
    rng = np.random.default_rng(2)
    for f in _random_level0(30, seed=3):
        text = open(f).read()
        env = env_for(text)
        env.reset()
        pz = env.level.puzzle
        for _ in range(30):
            obs, *_ = env.step(int(rng.integers(4)))
            for i, (obj, (x, y)) in enumerate(zip(pz.movable_objects, env.state)):
                ch = env.level.channel[i]
                for dx, dy in obj.cells:
                    assert obs[ch, y + dy, x + dx] == 1
            # each movable cell appears in exactly one movable channel
            mov_chs = [2, 3, 5, env.CH_OBSTACLE]
            total = sum(len(o.cells) for o in pz.movable_objects)
            assert int(obs[mov_chs].sum()) == total
            for x, y in pz.wall_positions:
                assert obs[0, y, x] == 1
            for k, (g, (gx, gy)) in enumerate(zip(pz._goals, pz.goal_state)):
                for dx, dy in g.cells:
                    assert obs[4 + 2 * k, gy + dy, gx + dx] == 1


def test_agent_wall_blocks_agent_but_not_objects():
    # Row 1: agent x=1, M1 x=2, agent-only wall at x=4. Objects may enter agent walls.
    text = "A  M1 .  AW .\nG1 .  .  .  ."
    env = env_for(text, obs=(6, 8))
    env.reset()
    env.step(RIGHT)
    env.step(RIGHT)
    assert env.state[0] == (3, 1) and env.state[1] == (4, 1)  # M1 now inside the agent-wall cell
    s = env.state
    _, _, _, _, info = env.step(RIGHT)  # agent would enter x=4 (agent wall): blocked, nothing moves
    assert env.state == s and not info["moved"]


def test_link_channels_preserve_object_identity():
    # Two touching vertical dominoes: M1 (goal object) and M2 (obstacle).
    text = "A  M1 M2 .  .\n.  M1 M2 .  G1\n.  .  .  .  G1"
    env = env_for(text, obs=(6, 7), max_goals=1)
    obs, _ = env.reset()
    assert obs[env.CH_LINK_R].sum() == 0  # adjacent cells of different objects are not linked
    assert {tuple(x) for x in np.argwhere(obs[env.CH_LINK_D])} == {(1, 2), (1, 3)}
    assert {tuple(x) for x in np.argwhere(obs[3])} == {(1, 2), (2, 2)}  # goal object 0
    assert {tuple(x) for x in np.argwhere(obs[4])} == {(2, 5), (3, 5)}  # its goal
    assert {tuple(x) for x in np.argwhere(obs[env.CH_OBSTACLE])} == {(1, 3), (2, 3)}


def test_too_many_goals_rejected():
    text = "A  M1 M2\nG1 G2 ."
    env = env_for(text, obs=(6, 6), max_goals=1)
    with pytest.raises(ValueError):
        env.reset()


def test_gymnasium_checker():
    check_env(env_for(open(_random_level0(1)[0]).read()), skip_render_check=True)
