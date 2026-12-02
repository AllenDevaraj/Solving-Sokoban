"""Sokoban puzzle generation by reverse play (after gym-sokoban / Racaniere et al. 2017).

1. Carve a room by a random walk inside a walled rectangle.
2. Put boxes on randomly chosen targets and the player on a free floor cell.
3. Play backwards: the player walks and sometimes pulls a box behind it. Every
   reverse state is solvable by replaying the pulls as pushes.
4. Keep the visited state with the largest total box displacement among those
   with no box left on a target.

Solvability and the optimal move count are then confirmed with forward A*
(``pushbench.solvers.search``); the builder discards anything A* does not solve.
"""

from __future__ import annotations

import numpy as np

from ..environments.sokoban import to_xsb

_MASKS = [
    np.array([[1]]),
    np.array([[1, 1]]),
    np.array([[1], [1]]),
    np.array([[1, 1], [1, 1]]),
    np.array([[1, 1, 1]]),
    np.array([[1], [1], [1]]),
]
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def carve_room(rng: np.random.Generator, h: int, w: int, floor_frac: float) -> np.ndarray:
    """Returns walls (bool) of an h x w room whose border is wall."""
    floor = np.zeros((h, w), dtype=bool)
    r, c = int(rng.integers(1, h - 1)), int(rng.integers(1, w - 1))
    target = int(floor_frac * (h - 2) * (w - 2))
    d = _DIRS[int(rng.integers(4))]
    for _ in range(2000):
        if floor.sum() >= target:
            break
        if rng.random() < 0.35:
            d = _DIRS[int(rng.integers(4))]
        nr, nc = r + d[0], c + d[1]
        if 1 <= nr < h - 1 and 1 <= nc < w - 1:
            r, c = nr, nc
        m = _MASKS[int(rng.integers(len(_MASKS)))]
        r2, c2 = min(r + m.shape[0], h - 1), min(c + m.shape[1], w - 1)
        floor[r:r2, c:c2] |= m[: r2 - r, : c2 - c].astype(bool)
    floor[0, :] = floor[-1, :] = floor[:, 0] = floor[:, -1] = False
    return ~floor


def reverse_play(rng: np.random.Generator, walls: np.ndarray, targets: list, player, n_walks: int,
                 walk_len: int, p_pull: float = 0.8):
    tset = set(targets)
    best, best_score = None, 0
    for _ in range(n_walks):
        boxes = set(targets)
        origin = {b: b for b in boxes}  # current position -> starting target
        p = player
        for _ in range(walk_len):
            dr, dc = _DIRS[int(rng.integers(4))]
            n = (p[0] + dr, p[1] + dc)
            if walls[n] or n in boxes:
                continue
            behind = (p[0] - dr, p[1] - dc)
            if behind in boxes and rng.random() < p_pull:
                boxes.remove(behind)
                boxes.add(p)
                origin[p] = origin.pop(behind)
            p = n
            if any(b in tset for b in boxes):
                continue
            score = sum(abs(b[0] - o[0]) + abs(b[1] - o[1]) for b, o in origin.items())
            if score > best_score:
                best, best_score = (p, frozenset(boxes)), score
    return best, best_score


def generate_xsb(rng: np.random.Generator, h: int, w: int, n_boxes: int, floor_frac: float = 0.6,
                 n_walks: int = 20, walk_len: int = 300) -> str | None:
    walls = carve_room(rng, h, w, floor_frac)
    free = [tuple(x) for x in np.argwhere(~walls)]
    if len(free) < n_boxes + 3:
        return None
    idx = rng.permutation(len(free))
    targets = [free[i] for i in idx[:n_boxes]]
    player = free[idx[n_boxes]]
    res, score = reverse_play(rng, walls, targets, player, n_walks, walk_len)
    if res is None:
        return None
    p, boxes = res
    tmask = np.zeros_like(walls)
    for t in targets:
        tmask[t] = True
    return to_xsb(walls, tmask, p, boxes)
