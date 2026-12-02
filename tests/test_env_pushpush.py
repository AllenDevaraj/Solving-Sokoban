"""PushPush mechanics: sliding boxes, Sokoban goal."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from pushbench.data.pushpush_gen import generate_xsb
from pushbench.environments import make_env
from pushbench.environments.base import DOWN, LEFT, RIGHT, UP, PuzzleSpec


def make(text, max_steps=50):
    return make_env("pushpush", [PuzzleSpec("p", "pushpush", "t", text)], obs_hw=(10, 10), max_steps=max_steps)


def test_box_slides_to_wall_and_player_moves_one_cell():
    env = make("#########\n#@$    .#\n#########")
    env.reset()
    _, r, te, _, info = env.step(RIGHT)
    assert env.state.boxes == {(1, 7)} and env.state.player == (1, 2)  # slid past nothing to the wall
    assert te and info["pushed"] and r == 1.0  # target is at the wall, so it is solved


def test_targets_do_not_stop_a_sliding_box():
    env = make("#########\n#@$ .   #\n#########")
    env.reset()
    env.step(RIGHT)
    assert env.state.boxes == {(1, 7)}  # passed over the target at col 4
    assert not env.is_solved(env.state)


def test_box_stops_against_another_box():
    env = make("#########\n#@$   $.#\n#.      #\n#########")
    env.reset()
    env.step(RIGHT)
    assert env.state.boxes == {(1, 5), (1, 6)}


def test_adjacent_box_blocks_push():
    env = make("########\n#@$$  .#\n#.     #\n########")
    env.reset()
    s = env.state
    _, _, _, _, info = env.step(RIGHT)
    assert env.state == s and not info["moved"]


def test_player_does_not_slide():
    env = make("#########\n#@     $#\n#      .#\n#########")
    env.reset()
    env.step(RIGHT)
    assert env.state.player == (1, 2)


def test_unenclosed_puzzle_rejected():
    with pytest.raises(ValueError):
        make("#####\n@$ .\n#####").reset()


def test_generated_puzzles_solvable_by_plan_replay():
    from pushbench.environments.base import actions_from_string
    from pushbench.solvers.search import astar

    rng = np.random.default_rng(3)
    done = 0
    while done < 15:
        x = generate_xsb(rng, 7, 8, int(rng.integers(1, 4)))
        if x is None:
            continue
        env = make(x, max_steps=500)
        env.reset()
        r = astar(env)
        assert r.status == "solved"
        env.reset()
        for a in actions_from_string(r.plan):
            _, _, te, _, _ = env.step(a)
        assert te
        done += 1


def test_gymnasium_checker():
    check_env(make("#########\n#@$   .$#\n#   .   #\n#########"), skip_render_check=True)
