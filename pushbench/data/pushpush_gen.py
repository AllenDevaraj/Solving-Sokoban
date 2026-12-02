"""PushPush puzzle generation by reverse play.

Start from the solved state (boxes on targets) and play backwards. A reverse
push undoes a forward slide: if the player stands at q and, looking in
direction d, the first non-free cell is a box at p whose next cell p+d is
blocked (wall or box), then that box could have slid from q to p when pushed
by a player at q-d. The reverse step puts the box back at q and the player at
q-d (which must be free). Every reverse state is therefore solvable.

The state with the largest total box displacement and no box on a target is
kept; forward A* then confirms it and gives the optimal move count.
"""

from __future__ import annotations

import numpy as np

from ..environments.sokoban import to_xsb
from .sokoban_gen import carve_room

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def reverse_play(rng: np.random.Generator, walls: np.ndarray, targets: list, player, n_walks: int,
                 walk_len: int, p_pull: float = 0.5):
    tset = set(targets)
    best, best_score = None, 0
    for _ in range(n_walks):
        boxes = set(targets)
        origin = {b: b for b in boxes}
        p = player
        n_pulls = 0

        def free(x):
            return not walls[x] and x not in boxes

        for _ in range(walk_len):
            dr, dc = _DIRS[int(rng.integers(4))]
            if rng.random() < p_pull:
                s = (p[0] + dr, p[1] + dc)
                while free(s):
                    s = (s[0] + dr, s[1] + dc)
                prev = (p[0] - dr, p[1] - dc)
                beyond = (s[0] + dr, s[1] + dc)
                if s in boxes and (walls[beyond] or beyond in boxes) and free(prev):
                    boxes.remove(s)
                    boxes.add(p)
                    origin[p] = origin.pop(s)
                    p = prev
                    n_pulls += 1
                    if not any(b in tset for b in boxes):
                        score = sum(abs(b[0] - o[0]) + abs(b[1] - o[1]) for b, o in origin.items()) + n_pulls
                        if score > best_score:
                            best, best_score = (p, frozenset(boxes)), score
                    continue
            n = (p[0] + dr, p[1] + dc)
            if free(n):
                p = n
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
    res, _ = reverse_play(rng, walls, targets, player, n_walks, walk_len)
    if res is None:
        return None
    p, boxes = res
    tmask = np.zeros_like(walls)
    for t in targets:
        tmask[t] = True
    return to_xsb(walls, tmask, p, boxes)
