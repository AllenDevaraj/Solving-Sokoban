"""A* search over the environments' own transition functions.

Used for (a) verifying generated puzzles are solvable, (b) labelling difficulty
with optimal solution length, and (c) the planning reference baseline. Search
uses the transition model at inference time, so its results are reported
separately from RL.

Heuristics are admissible and consistent, so a solved result is move-optimal:

* Sokoban: sum over boxes of the minimum push distance to any target, where
  push distances come from a reverse BFS on the static walls that requires a
  free cell for the player behind the box. Each move pushes at most one box by
  one cell, so h drops by at most one per move.
* PushPush: number of boxes off target (a move changes at most one box).
  Weak but admissible; sliding makes push-distance bounds inadmissible because
  other boxes can act as stoppers.

States with a box that can never reach any target are pruned (Sokoban: dead
squares from the reverse push BFS; PushPush: boxes stuck in corners);
the pruning is sound, so ``status == "unsolvable"`` (search space exhausted) is a
proof. ``status == "budget"`` means unresolved, not unsolvable.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..environments.base import ACTION_NAMES, DELTAS, PuzzleEnv

INF = 1 << 30


@dataclass
class SearchResult:
    status: str  # "solved" | "unsolvable" | "budget"
    plan: str | None
    length: int | None
    expanded: int
    seconds: float

    def as_dict(self):
        return dict(status=self.status, plan=self.plan, length=self.length, expanded=self.expanded,
                    seconds=round(self.seconds, 4))


# --------------------------------------------------------------------- Sokoban
def sokoban_push_distances(walls: np.ndarray, targets) -> np.ndarray:
    """min pushes to bring a lone box from each cell to the nearest target (INF if impossible)."""
    h, w = walls.shape
    dist = np.full((h, w), INF, dtype=np.int64)
    q = deque()
    for t in targets:
        dist[t] = 0
        q.append(t)
    while q:
        pr, pc = q.popleft()
        for dr, dc in DELTAS:
            # box was at (qr, qc) = p - d and pushed by player standing at q - d
            qr, qc = pr - dr, pc - dc
            sr, sc = qr - dr, qc - dc
            if not (0 <= sr < h and 0 <= sc < w):
                continue
            if walls[qr, qc] or walls[sr, sc] or dist[qr, qc] != INF:
                continue
            dist[qr, qc] = dist[pr, pc] + 1
            q.append((qr, qc))
    return dist


def sokoban_heuristic(env) -> callable:
    lv = env.level
    dist = sokoban_push_distances(lv.walls, lv.target_list)

    def h(state):
        total = 0
        for b in state.boxes:
            d = dist[b]
            if d >= INF:
                return INF
            total += d
        return int(total)

    return h


# -------------------------------------------------------------------- PushPush
def pushpush_heuristic(env) -> callable:
    """Number of boxes off target (each move changes at most one box), with corner pruning.

    A box with walls on two orthogonal sides can never be pushed again (the player
    cannot stand opposite it in either axis), so such a box off target is a proof of
    unsolvability.
    """
    lv = env.level
    t, w = lv.targets, lv.walls

    def h(state):
        n = 0
        for b in state.boxes:
            if t[b]:
                continue
            r, c = b
            if (w[r - 1, c] or w[r + 1, c]) and (w[r, c - 1] or w[r, c + 1]):
                return INF
            n += 1
        return n

    return h


def heuristic_for(env) -> callable:
    if env.env_name == "sokoban":
        return sokoban_heuristic(env)
    if env.env_name == "pushpush":
        return pushpush_heuristic(env)
    raise KeyError(env.env_name)


# ------------------------------------------------------------------------ A*
def astar(env: PuzzleEnv, max_expansions: int = 200_000, time_limit: float | None = None,
          weight: float = 1.0, start=None) -> SearchResult:
    """A* from ``start`` (default: the puzzle's initial state). ``env.reset`` must have been called.

    ``weight > 1`` gives weighted A* (faster, no optimality guarantee).
    """
    t0 = time.perf_counter()
    start = env._initial_state() if start is None else start
    h = heuristic_for(env)
    h0 = h(start)
    if env.is_solved(start):
        return SearchResult("solved", "", 0, 0, time.perf_counter() - t0)
    if h0 >= INF:
        return SearchResult("unsolvable", None, None, 0, time.perf_counter() - t0)
    counter = itertools.count()
    g_best = {start: 0}
    parent = {start: (None, -1)}
    heap = [(weight * h0, 0, next(counter), start)]
    expanded = 0
    transition = env._transition
    solved = env._is_solved
    while heap:
        f, neg_g, _, s = heapq.heappop(heap)
        g = -neg_g
        if g != g_best.get(s):
            continue  # stale entry
        expanded += 1
        if expanded > max_expansions or (time_limit and (expanded & 1023) == 0 and time.perf_counter() - t0 > time_limit):
            return SearchResult("budget", None, None, expanded, time.perf_counter() - t0)
        for a in range(4):
            n, moved, _ = transition(s, a)
            if not moved:
                continue
            ng = g + 1
            if ng >= g_best.get(n, INF):
                continue
            hn = h(n)
            if hn >= INF:
                continue
            g_best[n] = ng
            parent[n] = (s, a)
            if solved(n):
                plan = []
                cur = n
                while parent[cur][0] is not None:
                    cur, act = parent[cur]
                    plan.append(ACTION_NAMES[act])
                plan.reverse()
                return SearchResult("solved", "".join(plan), len(plan), expanded, time.perf_counter() - t0)
            heapq.heappush(heap, (ng + weight * hn, -ng, next(counter), n))
    return SearchResult("unsolvable", None, None, expanded, time.perf_counter() - t0)
