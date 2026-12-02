"""Environment registry. ``make_env`` is the single entry point used by trainers."""

from __future__ import annotations

from typing import Sequence

from .base import ACTION_NAMES, NUM_ACTIONS, PuzzleEnv, PuzzleSpec, SparseReward, StepEvent


def env_class(env_name: str):
    if env_name == "sokoban":
        from .sokoban import SokobanEnv

        return SokobanEnv
    if env_name == "pushpush":
        from .pushpush import PushPushEnv

        return PushPushEnv
    raise KeyError(env_name)


def make_env(
    env_name: str,
    puzzles: Sequence[PuzzleSpec],
    obs_hw: tuple[int, int],
    max_steps: int,
    reward_fn=None,
    **kwargs,
) -> PuzzleEnv:
    return env_class(env_name)(puzzles, obs_hw=obs_hw, max_steps=max_steps, reward_fn=reward_fn, **kwargs)


__all__ = [
    "ACTION_NAMES", "NUM_ACTIONS", "PuzzleEnv", "PuzzleSpec", "SparseReward", "StepEvent",
    "env_class", "make_env",
]
