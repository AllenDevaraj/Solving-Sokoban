"""Shared helpers for the agent tests (tiny inline Sokoban puzzles)."""

from pushbench.environments.base import PuzzleSpec

CORRIDOR = "#######\n#@    #\n#  $ .#\n#     #\n#######"  # optimal: D R R R (4 moves)
ONE_PUSH = "#######\n#  @  #\n#  $  #\n#  .  #\n#######"  # optimal: D (1 move)
TWO_STAGE = "#######\n#.    #\n# $   #\n#   @ #\n#######"


def specs(*texts, tier=""):
    return [PuzzleSpec(f"p{i}", "sokoban", "inline", t, tier=tier) for i, t in enumerate(texts)]


def inline_config(tmp_path, preset, total_steps, puzzles=(CORRIDOR,), **sections):
    cfg = {
        "experiment": "test",
        "results_dir": str(tmp_path),
        "algo_preset": preset,
        "env": {"name": "sokoban", "obs_hw": [5, 7], "max_steps": 50, "reward": "sparse",
                "value_range": [0.0, 1.0], "train_puzzles": {"inline": list(puzzles)}},
        "train": {"total_steps": total_steps, "seed": 0, "device": "cpu", "log_every": 1000},
        "eval": {"every": 10**9},
        "checkpoint": {"every": 10**9},
    }
    for k, v in sections.items():
        cfg[k] = {**cfg.get(k, {}), **v}
    return cfg
