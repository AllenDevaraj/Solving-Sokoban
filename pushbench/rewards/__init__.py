"""Reward registry. ``make_reward(name, env_name, gamma=..., **kw)`` returns a fresh
RewardFunction instance (one per environment instance; they may cache per-puzzle data)."""

from __future__ import annotations

from ..environments.base import SparseReward


def make_reward(name: str, env_name: str, gamma: float = 0.99, **kwargs):
    if name == "sparse":
        return SparseReward()
    if name == "hand":
        from .hand import make_hand_reward

        return make_hand_reward(env_name, gamma=gamma, **kwargs)
    if name.startswith("generated:"):
        from .generated import load_generated_reward

        return load_generated_reward(name.split(":", 1)[1], env_name=env_name, gamma=gamma, **kwargs)
    raise KeyError(f"unknown reward {name!r}")
