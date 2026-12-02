"""D4 augmentation of training puzzles (4 rotations x optional mirror = 8 transforms).

Part of the shared training recipe (default off; ``env.augment_d4: true`` in an
experiment config turns it on for the *training* envs of every algorithm). A
rotated or mirrored Sokoban/PushPush puzzle is the same puzzle: optimal solution
length is unchanged (tested). Dataset splits are deduplicated up to D4, so an
augmented training puzzle can never coincide with a validation or test puzzle.

An augmented puzzle gets the id ``<puzzle_id>@d4<k>`` (k = 1..7), so per-puzzle
reward caches and episode logs keep transforms apart; :func:`base_puzzle_id`
maps it back.
"""

from __future__ import annotations

import re

import numpy as np

from .base import PuzzleSpec
from .sokoban import parse_xsb, to_xsb

N_TRANSFORMS = 8
_SUFFIX = "@d4"
_SUFFIX_RE = re.compile(r"@d4[1-7]$")


def d4_grid(grid: np.ndarray, k: int) -> np.ndarray:
    """Transform k in 0..7: rotate by 90 degrees (k // 2) times, then mirror left-right if k is odd."""
    g = np.rot90(grid, k // 2)
    return np.fliplr(g) if k % 2 else g


def d4_xsb(text: str, k: int) -> str:
    walls, targets, player, boxes = parse_xsb(text)
    grid = np.array([list(row) for row in to_xsb(walls, targets, player, boxes).split("\n")])
    return "\n".join("".join(row) for row in d4_grid(grid, k))


def d4_spec(spec: PuzzleSpec, k: int) -> PuzzleSpec:
    if k == 0:
        return spec
    text = d4_xsb(spec.text, k)
    meta = dict(spec.meta, d4=int(k))
    if "size" in meta:
        lines = text.split("\n")
        meta["size"] = [len(lines), len(lines[0])]
    return PuzzleSpec(f"{spec.puzzle_id}{_SUFFIX}{k}", spec.env, spec.source, text, spec.tier, meta)


def base_puzzle_id(puzzle_id: str) -> str:
    return _SUFFIX_RE.sub("", puzzle_id)
