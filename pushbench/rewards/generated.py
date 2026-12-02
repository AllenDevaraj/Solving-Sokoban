"""Wraps checked LLM-generated reward code as a RewardFunction.

The candidate sees only the read-only views from ``state_views`` (current
puzzle layout, object positions, step events). Output is validated on every
call: a finite float within bounds plus a dict of finite float components.
"""

from __future__ import annotations

from pathlib import Path

from ..reward_search.sandbox import check_output, load_candidate
from .state_views import VIEWS

GENERATED_DIR = Path(__file__).resolve().parent / "generated"


class GeneratedReward:
    def __init__(self, src: str, env_name: str, name: str = "generated", max_abs: float = 1e3):
        self.src = src
        self.name = name
        self.max_abs = max_abs
        self.ns = load_candidate(src)
        self._static_fn, self._state_fn, _ = VIEWS[env_name]
        self._prepare = self.ns.get("prepare")
        self._compute = self.ns["compute_reward"]
        self._per_puzzle: dict[str, tuple] = {}
        self._last_state = None
        self._last_view = None

    def reset(self, env, state):
        pid = env.spec_current.puzzle_id
        if pid not in self._per_puzzle:
            static = self._static_fn(env)
            cache = self._prepare(static) if callable(self._prepare) else {}
            if cache is None:
                cache = {}
            self._per_puzzle[pid] = (static, cache)
        self.static, self.cache = self._per_puzzle[pid]
        self._last_state, self._last_view = state, self._state_fn(env, state)

    def __call__(self, env, prev_state, next_state, event):
        prev = self._last_view if prev_state is self._last_state else self._state_fn(env, prev_state)
        nxt = self._state_fn(env, next_state)
        ev = dict(action=event.action, moved=event.moved, pushed=event.pushed, success=event.success,
                  truncated=event.truncated, step=env.steps, max_steps=env.max_steps)
        r, comps = check_output(self._compute(prev, nxt, ev, self.static, self.cache), self.max_abs)
        self._last_state, self._last_view = next_state, nxt
        return r, comps


def load_generated_reward(ref: str, env_name: str, gamma: float = 0.99, **kwargs) -> GeneratedReward:
    """``ref`` is a path, or a file name inside ``pushbench/rewards/generated/``."""
    path = Path(ref)
    if not path.exists():
        path = GENERATED_DIR / ref
    return GeneratedReward(path.read_text(), env_name=env_name, name=f"generated:{path.stem}", **kwargs)
