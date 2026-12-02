"""Shared Gymnasium interface for the pushing-puzzle environments.

Contract (Sokoban and PushPush follow it):

* Actions: ``Discrete(4)`` with ``UP=0, DOWN=1, LEFT=2, RIGHT=3``.
* Observations: ``uint8`` array of shape ``(C, H, W)`` holding binary grid
  channels, padded to a fixed ``(H, W)`` chosen per experiment. Cells outside
  the puzzle are encoded as walls.
* ``terminated`` is True only when the puzzle is solved. ``truncated`` is True
  only when the action limit is reached. Both are never True together.
* ``info`` always carries ``puzzle_id``, ``is_success``, ``steps``, ``pushes``,
  ``moved`` and ``pushed``, plus ``reward_components`` (a dict of floats for
  reward diagnostics). When an episode ends it also carries ``episode`` with
  summary statistics and the full action sequence for replay.
* Rewards come from a pluggable :class:`RewardFunction`; the environment only
  reports task events. Default reward is sparse (1 on success, else 0).
* ``reset(seed=..., options={"puzzle_index": i})`` or ``{"puzzle_id": s}``
  selects a puzzle explicitly; otherwise one is sampled uniformly with the
  environment's own RNG, so a seed fully determines the puzzle sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import gymnasium as gym
import numpy as np

UP, DOWN, LEFT, RIGHT = range(4)
NUM_ACTIONS = 4
ACTION_NAMES = ("U", "D", "L", "R")
# (d_row, d_col) per action
DELTAS = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)


@dataclass(frozen=True)
class PuzzleSpec:
    """A puzzle as stored in a dataset manifest."""

    puzzle_id: str
    env: str  # "sokoban" | "pushpush"
    source: str  # e.g. "boxoban/unfiltered", "generated/reverse/small"
    text: str  # XSB text
    tier: str = ""
    meta: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass
class StepEvent:
    """What happened in one transition, independent of any reward function."""

    action: int
    moved: bool  # agent changed position
    pushed: bool  # at least one non-agent object moved
    success: bool  # goal reached after this step
    truncated: bool  # action limit reached after this step


class RewardFunction(Protocol):
    """Reward plug-in. Instances are per-environment and may cache per-puzzle data."""

    name: str

    def reset(self, env: "PuzzleEnv", state: Any) -> None:
        """Called after every reset with the initial task state."""

    def __call__(
        self, env: "PuzzleEnv", prev_state: Any, next_state: Any, event: StepEvent
    ) -> tuple[float, dict[str, float]]:
        """Returns (reward, components)."""


class SparseReward:
    name = "sparse"

    def reset(self, env, state):  # noqa: D401 - protocol method
        pass

    def __call__(self, env, prev_state, next_state, event):
        r = 1.0 if event.success else 0.0
        return r, {"success": r}


class PuzzleEnv(gym.Env):
    """Base class: puzzle bookkeeping, seeding, episode statistics, reward plumbing.

    Subclasses implement ``_load(spec)``, ``_initial_state()``, ``_transition``,
    ``_is_solved``, ``_encode`` and ``num_channels``.
    """

    metadata = {"render_modes": ["rgb_array"]}
    env_name = "base"

    def __init__(
        self,
        puzzles: Sequence[PuzzleSpec],
        obs_hw: tuple[int, int],
        max_steps: int = 200,
        reward_fn: RewardFunction | None = None,
        render_mode: str | None = "rgb_array",
        augment_d4: bool = False,
        sampler=None,
    ) -> None:
        """``augment_d4`` and ``sampler`` are the training recipe hooks (default off): on a
        *sampled* reset (no explicit puzzle in ``options``), ``sampler(rng) -> index`` replaces
        the uniform draw and ``augment_d4`` applies a random rotation/reflection
        (see :mod:`.augment`, :mod:`pushbench.training.curriculum`)."""
        if not puzzles:
            raise ValueError("at least one puzzle is required")
        self.puzzles = list(puzzles)
        self._id_to_index = {p.puzzle_id: i for i, p in enumerate(self.puzzles)}
        if len(self._id_to_index) != len(self.puzzles):
            raise ValueError("duplicate puzzle ids")
        self.obs_hw = tuple(obs_hw)
        self.max_steps = int(max_steps)
        self.reward_fn = reward_fn if reward_fn is not None else SparseReward()
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)
        self.observation_space = gym.spaces.Box(
            0, 1, shape=(self.num_channels, *self.obs_hw), dtype=np.uint8
        )
        self._rng = np.random.default_rng()
        self._cache: dict[int, Any] = {}
        self.augment_d4 = bool(augment_d4)
        self.sampler = sampler
        self._aug_specs: dict[tuple[int, int], PuzzleSpec] = {}
        self.spec_current: PuzzleSpec | None = None
        self.state: Any = None

    # ----- subclass hooks -------------------------------------------------
    num_channels: int = 0

    def _load(self, spec: PuzzleSpec) -> Any:
        raise NotImplementedError

    def _initial_state(self) -> Any:
        raise NotImplementedError

    def _transition(self, state: Any, action: int) -> tuple[Any, bool, bool]:
        """Returns (next_state, moved, pushed)."""
        raise NotImplementedError

    def _is_solved(self, state: Any) -> bool:
        raise NotImplementedError

    def _encode(self, state: Any) -> np.ndarray:
        raise NotImplementedError

    # ----- gymnasium API --------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        if "puzzle_id" in options:
            index = self._id_to_index[options["puzzle_id"]]
        elif "puzzle_index" in options:
            index = int(options["puzzle_index"])
        elif self.sampler is not None:
            index = int(self.sampler(self._rng))
        else:
            index = int(self._rng.integers(len(self.puzzles)))
        self.puzzle_index = index
        self.spec_current = self.puzzles[index]
        key = index
        if self.augment_d4 and "puzzle_id" not in options and "puzzle_index" not in options:
            k = int(self._rng.integers(8))
            if k:
                key = (index, k)
                if key not in self._aug_specs:
                    from .augment import d4_spec

                    self._aug_specs[key] = d4_spec(self.spec_current, k)
                self.spec_current = self._aug_specs[key]
        if key not in self._cache:
            self._cache[key] = self._load(self.spec_current)
        self.level = self._cache[key]
        self.state = self._initial_state()
        self.steps = 0
        self.pushes = 0
        self.actions: list[int] = []
        self.return_ = 0.0
        self.reward_fn.reset(self, self.state)
        info = self._info(success=self._is_solved(self.state), moved=False, pushed=False)
        info["reward_components"] = {}
        return self._encode(self.state), info

    def step(self, action):
        action = int(action)
        if not 0 <= action < NUM_ACTIONS:
            raise ValueError(f"invalid action {action}")
        if self.state is None:
            raise RuntimeError("call reset() before step()")
        prev = self.state
        nxt, moved, pushed = self._transition(prev, action)
        self.state = nxt
        self.steps += 1
        self.pushes += int(pushed)
        self.actions.append(action)
        success = self._is_solved(nxt)
        truncated = (not success) and self.steps >= self.max_steps
        event = StepEvent(action, moved, pushed, success, truncated)
        reward, comps = self.reward_fn(self, prev, nxt, event)
        self.return_ += reward
        info = self._info(success=success, moved=moved, pushed=pushed)
        info["reward_components"] = comps
        if success or truncated:
            info["episode"] = {
                "puzzle_id": self.spec_current.puzzle_id,
                "success": bool(success),
                "steps": self.steps,
                "pushes": self.pushes,
                "return": self.return_,
                "actions": "".join(ACTION_NAMES[a] for a in self.actions),
            }
        return self._encode(nxt), float(reward), bool(success), bool(truncated), info

    def _info(self, success: bool, moved: bool, pushed: bool) -> dict:
        return {
            "puzzle_id": self.spec_current.puzzle_id,
            "is_success": bool(success),
            "steps": self.steps,
            "pushes": self.pushes,
            "moved": bool(moved),
            "pushed": bool(pushed),
        }

    # ----- helpers shared by solvers and reward functions ----------------
    def successors(self, state: Any):
        """Yields (action, next_state) for all actions; used by search baselines."""
        for a in range(NUM_ACTIONS):
            yield a, self._transition(state, a)[0]

    def is_solved(self, state: Any) -> bool:
        return self._is_solved(state)

    def encode(self, state: Any) -> np.ndarray:
        return self._encode(state)


def actions_from_string(plan: str) -> list[int]:
    return [ACTION_NAMES.index(ch) for ch in plan.upper()]
