"""Curriculum over training puzzles (part of the shared training recipe; default off).

Config block (top level of an experiment config)::

    curriculum: {enabled: true, key: n_boxes, levels: [1, 2, 3], threshold: 0.5, window: 200}

Training starts by sampling only puzzles whose ``meta[key]`` equals the first
level. When the success rate over the last ``window`` finished training
episodes *on the newest unlocked level* reaches ``threshold``, the next level is
unlocked. Resets sample a level uniformly among the unlocked ones, then a puzzle
uniformly within it, so earlier levels keep being practised. Evaluation is not
affected (it always uses the full validation set).

The same sampler object is shared by every training env of a run (each env
draws with its own seeded RNG), so an unlock applies to the next reset of every
env. Its state is saved in checkpoints for exact resume.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

from ..environments.augment import base_puzzle_id
from ..environments.base import PuzzleSpec

KEYS = {"enabled", "key", "levels", "threshold", "window"}


class Curriculum:
    def __init__(self, puzzles: Sequence[PuzzleSpec], key: str = "n_boxes", levels=(1, 2, 3),
                 threshold: float = 0.5, window: int = 200):
        self.key, self.levels = key, list(levels)
        self.threshold, self.window = float(threshold), int(window)
        if not self.levels or len(set(self.levels)) != len(self.levels):
            raise ValueError(f"curriculum levels must be non-empty and distinct: {self.levels}")
        if not 0.0 <= self.threshold <= 1.0 or self.window < 1:
            raise ValueError(f"bad curriculum threshold/window: {threshold}, {window}")
        self.groups = [[i for i, p in enumerate(puzzles) if p.meta.get(key) == lv] for lv in self.levels]
        empty = [lv for lv, g in zip(self.levels, self.groups) if not g]
        if empty:
            raise ValueError(f"curriculum levels {empty} have no training puzzles with meta[{key!r}]")
        self.level_of = {puzzles[i].puzzle_id: j for j, g in enumerate(self.groups) for i in g}
        self.excluded = len(puzzles) - len(self.level_of)  # puzzles outside every level: never sampled
        self.unlocked = 1
        self.recent: deque = deque(maxlen=self.window)

    @property
    def max_level(self):
        return self.levels[self.unlocked - 1]

    def sample(self, rng) -> int:
        """Puzzle index for an env reset: uniform over unlocked levels, then over puzzles in the level."""
        g = self.groups[int(rng.integers(self.unlocked))]
        return g[int(rng.integers(len(g)))]

    def record(self, puzzle_id: str, success: bool) -> dict | None:
        """Feeds one finished training episode. Returns an event dict when a level is unlocked."""
        if self.unlocked == len(self.levels):
            return None
        if self.level_of.get(base_puzzle_id(puzzle_id)) != self.unlocked - 1:
            return None  # only episodes on the newest unlocked level count
        self.recent.append(bool(success))
        if len(self.recent) < self.window:
            return None
        rate = sum(self.recent) / self.window
        if rate < self.threshold:
            return None
        self.unlocked += 1
        self.recent.clear()
        return {"event": "unlock", "level": self.max_level, "from_level": self.levels[self.unlocked - 2],
                "rolling_success": rate, "window": self.window}

    def describe(self) -> dict:
        return {"event": "start", "level": self.max_level, "key": self.key, "levels": self.levels,
                "level_sizes": [len(g) for g in self.groups], "excluded": self.excluded,
                "threshold": self.threshold, "window": self.window}

    def state_dict(self) -> dict:
        return {"unlocked": self.unlocked, "recent": list(self.recent)}

    def load_state_dict(self, d: dict) -> None:
        self.unlocked = int(d["unlocked"])
        self.recent = deque(d["recent"], maxlen=self.window)


def make_curriculum(cfg: dict | None, puzzles: Sequence[PuzzleSpec]) -> Curriculum | None:
    if not cfg or not cfg.get("enabled"):
        return None
    unknown = set(cfg) - KEYS
    if unknown:
        raise ValueError(f"unknown curriculum keys: {sorted(unknown)}")
    return Curriculum(puzzles, **{k: v for k, v in cfg.items() if k != "enabled"})
