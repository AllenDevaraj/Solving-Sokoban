"""Canonical keys for duplicate detection across splits.

Two puzzles get the same key when one is a rotation or reflection (D4) of the
other. Keys also normalise the player to the top-left cell of the region it can
walk to without pushing, since any start in that region is the same puzzle
(true for both Sokoban and PushPush, where the player never slides).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..environments.sokoban import parse_xsb


def _d4(grid: np.ndarray):
    g = grid
    for _ in range(4):
        yield g
        yield np.fliplr(g)
        g = np.rot90(g)


def sokoban_key(text: str) -> str:
    walls, targets, player, boxes = parse_xsb(text)
    h, w = walls.shape
    # player-reachable region without pushing
    seen = {player}
    q = deque([player])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < h and 0 <= n[1] < w and n not in seen and not walls[n] and n not in boxes:
                seen.add(n)
                q.append(n)
    grid = np.full((h, w), "#", dtype="<U1")
    for r in range(h):
        for c in range(w):
            if walls[r, c]:
                continue
            b, t = (r, c) in boxes, targets[r, c]
            grid[r, c] = "*" if b and t else "$" if b else "." if t else "p" if (r, c) in seen else " "
    # trim outer wall padding
    rows = np.where((grid != "#").any(axis=1))[0]
    cols = np.where((grid != "#").any(axis=0))[0]
    grid = grid[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return min("\n".join("".join(r) for r in g) for g in _d4(grid))


def canonical_key(env_name: str, text: str) -> str:
    if env_name in ("sokoban", "pushpush"):
        return sokoban_key(text)
    raise KeyError(env_name)
