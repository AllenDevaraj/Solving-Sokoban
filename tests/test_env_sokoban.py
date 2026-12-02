import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pushbench.environments.base import DOWN, LEFT, RIGHT, UP, PuzzleSpec
from pushbench.environments.sokoban import CH_BOX, CH_PLAYER, CH_TARGET, CH_WALL, SokobanEnv, parse_xsb, to_xsb

CORRIDOR = """
#######
#@ $ .#
#######
"""

TWO_BOX = """
#######
#     #
# $$@ #
#.   .#
#######
"""


def make(text, max_steps=50, obs=(10, 10), pid="p"):
    return SokobanEnv([PuzzleSpec(pid, "sokoban", "test", text)], obs_hw=obs, max_steps=max_steps)


def test_parse_roundtrip():
    walls, targets, player, boxes = parse_xsb(TWO_BOX)
    assert to_xsb(walls, targets, player, boxes) == TWO_BOX.strip("\n")
    assert player == (2, 4) and boxes == {(2, 2), (2, 3)} and targets.sum() == 2


def test_walk_push_and_solve():
    env = make(CORRIDOR)
    env.reset(seed=0)
    _, r, te, tr, info = env.step(RIGHT)  # walk
    assert info["moved"] and not info["pushed"] and r == 0 and not te
    _, r, te, tr, info = env.step(RIGHT)  # push box from col 3 to col 4
    assert info["pushed"] and env.state.boxes == {(1, 4)}
    _, r, te, tr, info = env.step(RIGHT)  # push onto target
    assert te and not tr and r == 1.0 and info["is_success"]
    assert info["episode"]["actions"] == "RRR" and info["episode"]["pushes"] == 2


def test_blocked_moves_leave_state_unchanged_but_count_steps():
    env = make(CORRIDOR)
    env.reset()
    s0 = env.state
    _, _, _, _, info = env.step(LEFT)  # into wall
    assert env.state == s0 and not info["moved"] and info["steps"] == 1
    env.step(UP)
    assert env.state == s0


def test_cannot_push_box_into_box_or_wall():
    env = make(TWO_BOX)
    env.reset()
    s0 = env.state
    env.step(LEFT)  # player (2,4) pushes box (2,3) into box (2,2): blocked
    assert env.state == s0
    env2 = make("#####\n#@$#\n#. #\n#####")
    env2.reset()
    s = env2.state
    env2.step(RIGHT)  # box against wall
    assert env2.state == s


def test_truncation_not_termination():
    env = make(CORRIDOR, max_steps=3)
    env.reset()
    for i in range(3):
        _, _, te, tr, info = env.step(LEFT)
    assert tr and not te and info["episode"]["success"] is False


def test_success_on_last_allowed_step_is_termination_not_truncation():
    env = make(CORRIDOR, max_steps=3)
    env.reset()
    for _ in range(3):
        _, _, te, tr, _ = env.step(RIGHT)
    assert te and not tr


def test_observation_channels_and_padding():
    env = make(CORRIDOR, obs=(5, 9))
    obs, _ = env.reset()
    assert obs.shape == (4, 5, 9) and obs.dtype == np.uint8
    assert obs[CH_WALL, 3:].all() and obs[CH_WALL, :, 7:].all()  # padding is wall
    assert obs[CH_PLAYER, 1, 1] == 1 and obs[CH_PLAYER].sum() == 1
    assert obs[CH_BOX, 1, 3] == 1 and obs[CH_TARGET, 1, 5] == 1
    assert (obs.sum(axis=0) >= 1)[obs[CH_WALL] == 0].sum() >= 0


def test_too_large_puzzle_rejected():
    env = make(CORRIDOR, obs=(3, 6))
    with pytest.raises(ValueError):
        env.reset()


def test_seeded_puzzle_sampling_is_reproducible_and_selectable():
    specs = [PuzzleSpec(f"p{i}", "sokoban", "t", CORRIDOR) for i in range(20)]
    a = SokobanEnv(specs, obs_hw=(10, 10))
    b = SokobanEnv(specs, obs_hw=(10, 10))
    ids_a = [a.reset(seed=7)[1]["puzzle_id"]] + [a.reset()[1]["puzzle_id"] for _ in range(10)]
    ids_b = [b.reset(seed=7)[1]["puzzle_id"]] + [b.reset()[1]["puzzle_id"] for _ in range(10)]
    assert ids_a == ids_b and len(set(ids_a)) > 1
    assert a.reset(options={"puzzle_id": "p13"})[1]["puzzle_id"] == "p13"
    assert a.reset(options={"puzzle_index": 4})[1]["puzzle_id"] == "p4"


def test_gymnasium_checker():
    check_env(make(TWO_BOX), skip_render_check=True)


def test_render_shape():
    env = make(TWO_BOX)
    env.reset()
    img = env.render()
    assert img.shape == (5 * 16, 7 * 16, 3) and img.dtype == np.uint8
