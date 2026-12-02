"""Held-out evaluation: every puzzle exactly once, deterministic policy, fixed action limit.

Isolation from training: fresh environment instances are built here (never the
training envs), the policy is called under ``torch.no_grad`` by the agents'
``greedy`` methods (which also switch noisy nets to mean weights and restore the
previous mode), and no replay, optimizer or counter is touched.

The reward function does not affect evaluation metrics; the sparse reward is
used so evaluation never depends on shaping code.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..environments import make_env
from ..environments.base import PuzzleSpec

PolicyFn = Callable[[np.ndarray], np.ndarray]


def evaluate(
    policy_fn: PolicyFn,
    env_name: str,
    puzzles: Sequence[PuzzleSpec],
    obs_hw,
    action_limit: int,
    batch: int = 64,
    env_kwargs: dict | None = None,
) -> dict:
    """Runs ``policy_fn`` on each puzzle once. Returns {"records": [...], "summary": {...}}."""
    puzzles = list(puzzles)
    env_kwargs = env_kwargs or {}
    n_slots = min(batch, len(puzzles))
    envs = [make_env(env_name, puzzles, obs_hw=obs_hw, max_steps=action_limit, **env_kwargs) for _ in range(n_slots)]
    records: list[dict | None] = [None] * len(puzzles)
    next_puzzle = 0
    slot_puzzle = [-1] * n_slots
    obs = np.zeros((n_slots, *envs[0].observation_space.shape), dtype=np.uint8)

    def start(slot: int) -> bool:
        nonlocal next_puzzle
        if next_puzzle >= len(puzzles):
            slot_puzzle[slot] = -1
            return False
        o, info = envs[slot].reset(seed=0, options={"puzzle_index": next_puzzle})
        slot_puzzle[slot] = next_puzzle
        next_puzzle += 1
        if info["is_success"]:  # already solved at reset (should not happen for valid puzzles)
            records[slot_puzzle[slot]] = _record(puzzles[slot_puzzle[slot]], True, 0, 0, "")
            return start(slot)
        obs[slot] = o
        return True

    for s in range(n_slots):
        start(s)
    while any(p >= 0 for p in slot_puzzle):
        active = [s for s in range(n_slots) if slot_puzzle[s] >= 0]
        actions = np.asarray(policy_fn(obs[active]))
        for s, a in zip(active, actions):
            o, _, te, tr, info = envs[s].step(int(a))
            obs[s] = o
            if te or tr:
                ep = info["episode"]
                records[slot_puzzle[s]] = _record(puzzles[slot_puzzle[s]], ep["success"], ep["steps"], ep["pushes"], ep["actions"])
                start(s)
    for e in envs:
        e.close()
    return {"records": records, "summary": summarize(records)}


def _record(spec: PuzzleSpec, success, steps, pushes, actions) -> dict:
    return {
        "puzzle_id": spec.puzzle_id,
        "tier": spec.tier,
        "success": bool(success),
        "steps": int(steps),
        "pushes": int(pushes),
        "actions": actions,
    }


def summarize(records: Sequence[dict]) -> dict:
    n = len(records)
    succ = [r for r in records if r["success"]]
    out = {
        "n": n,
        "success_rate": len(succ) / n if n else float("nan"),
        "timeout_rate": (n - len(succ)) / n if n else float("nan"),
        "mean_steps_success": float(np.mean([r["steps"] for r in succ])) if succ else float("nan"),
        "mean_pushes_success": float(np.mean([r["pushes"] for r in succ])) if succ else float("nan"),
    }
    tiers = sorted({r["tier"] for r in records if r.get("tier")})
    if len(tiers) > 1:
        out["by_tier"] = {t: summarize([dict(r, tier="") for r in records if r["tier"] == t]) for t in tiers}
    return out


def random_policy(n_actions: int = 4, seed: int = 0) -> PolicyFn:
    rng = np.random.default_rng(seed)

    def policy(obs: np.ndarray) -> np.ndarray:
        return rng.integers(0, n_actions, size=len(obs))

    return policy
