"""Push-level A* for Sokoban and PushPush (move-optimal).

Instead of searching over every single step, a node is a state right after a
push: (box positions, player position). From a node, one BFS over free cells
gives the walking distance to every cell the player can reach; each legal push
is an edge whose cost is that walking distance + 1. Walking is never expanded as
separate nodes, which is what made the move-level search run out of budget.

Costs are exact move counts, so with an admissible, consistent heuristic the
first goal popped is move-optimal.

Heuristic
* Sokoban: minimum-cost assignment (Hungarian) of boxes to targets, cost = number
  of pushes a lone box needs (reverse BFS on static walls with a free cell behind
  the box). Each push moves one box one cell, so it drops by at most 1 per push,
  and each push costs >= 1 move. Infeasible assignments are pruned.
* PushPush: number of boxes off target (a push moves one box), since sliding makes
  lone-box push distances non-admissible (other boxes act as stoppers).

Sound deadlock pruning (never removes a solvable state)
* dead squares (Sokoban): a box where no target is reachable even alone;
* corners (PushPush): a box with walls on two orthogonal sides never moves again;
* freeze deadlocks (both games): after a push, the moved box is frozen if it is
  blocked on both axes by walls or by boxes that are themselves frozen (checked
  recursively, treating the box under test as a wall); a frozen group with any
  box off target is unsolvable. For Sokoban an axis is also blocked if both cells
  along it are dead squares.

``status == "unsolvable"`` (frontier exhausted) is a proof; ``"budget"`` is not.
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from .search import INF, SearchResult, sokoban_push_distances

_BIG = 10**6


class PushSolver:
    def __init__(self, walls: np.ndarray, targets, slide: bool = False):
        self.h, self.w = walls.shape
        self.n = self.h * self.w
        self.wall = [bool(x) for x in walls.ravel()]
        self.targets = frozenset(int(r) * self.w + int(c) for r, c in targets)
        self.slide = slide
        w = self.w
        self.dirs = ((-w, "U"), (w, "D"), (-1, "L"), (1, "R"))
        if not slide:
            per = [sokoban_push_distances(walls, [divmod(t, w)]).ravel() for t in sorted(self.targets)]
            self.dist = np.stack(per)  # (T, cells)
            self.dead = [bool(self.dist[:, i].min() >= INF) and i not in self.targets for i in range(self.n)]
        else:
            self.dist = None
            self.dead = [False] * self.n
            for i in range(self.n):
                if self.wall[i] or i in self.targets:
                    continue
                if (self.wall[i - w] or self.wall[i + w]) and (self.wall[i - 1] or self.wall[i + 1]):
                    self.dead[i] = True

    # ------------------------------------------------------------------ helpers
    def reach(self, player: int, boxes) -> dict:
        """Walking distance from the player to every reachable free cell."""
        dist = {player: 0}
        q = deque([player])
        wall = self.wall
        while q:
            c = q.popleft()
            d = dist[c] + 1
            for dd, _ in self.dirs:
                n = c + dd
                if n not in dist and not wall[n] and n not in boxes:
                    dist[n] = d
                    q.append(n)
        return dist

    def heuristic(self, boxes) -> int:
        if self.slide:
            return sum(1 for b in boxes if b not in self.targets)
        bl = list(boxes)
        cost = self.dist[:, bl].T  # (B, T)
        if len(bl) == 1:
            v = int(cost.min())
            return v if v < INF else _BIG
        cost = np.minimum(cost, _BIG)
        r, c = linear_sum_assignment(cost)
        return int(cost[r, c].sum())

    def _frozen(self, cell: int, boxes, treat_as_wall: set, group: set) -> bool:
        wall, dead, w = self.wall, self.dead, self.w
        treat_as_wall = treat_as_wall | {cell}

        def blocked_axis(a: int, b: int) -> bool:
            if wall[a] or wall[b] or a in treat_as_wall or b in treat_as_wall:
                return True
            if not self.slide and dead[a] and dead[b]:
                return True
            for x in (a, b):
                if x in boxes and self._frozen(x, boxes, treat_as_wall, group):
                    return True
            return False

        if blocked_axis(cell - 1, cell + 1) and blocked_axis(cell - w, cell + w):
            group.add(cell)
            return True
        return False

    def freeze_deadlock(self, cell: int, boxes) -> bool:
        group: set = set()
        if not self._frozen(cell, boxes, set(), group):
            return False
        return any(b not in self.targets for b in group)

    # ------------------------------------------------------------------ search
    def solve(self, player: tuple, boxes, max_expansions: int = 200_000, time_limit: float | None = None,
              weight: float = 1.0) -> SearchResult:
        t0 = time.perf_counter()
        w = self.w
        p0 = int(player[0]) * w + int(player[1])
        b0 = frozenset(int(r) * w + int(c) for r, c in boxes)
        if b0 <= self.targets:
            return SearchResult("solved", "", 0, 0, time.perf_counter() - t0)
        if any(self.dead[b] for b in b0):
            return SearchResult("unsolvable", None, None, 0, time.perf_counter() - t0)
        h0 = self.heuristic(b0)
        if h0 >= _BIG:
            return SearchResult("unsolvable", None, None, 0, time.perf_counter() - t0)
        start = (b0, p0)
        g_best = {start: 0}
        parent = {start: None}
        cnt = itertools.count()
        heap = [(weight * h0, 0, next(cnt), start)]
        expanded = 0
        wall, dead, targets = self.wall, self.dead, self.targets
        while heap:
            f, neg_g, _, s = heapq.heappop(heap)
            g = -neg_g
            if g != g_best.get(s):
                continue
            bx, p = s
            if bx <= targets:
                return SearchResult("solved", self._plan(s, parent), g, expanded, time.perf_counter() - t0)
            expanded += 1
            if expanded > max_expansions or (time_limit and (expanded & 255) == 0 and time.perf_counter() - t0 > time_limit):
                return SearchResult("budget", None, None, expanded, time.perf_counter() - t0)
            reach = self.reach(p, bx)
            for b in bx:
                for dd, ch in self.dirs:
                    stand = b - dd
                    if stand not in reach:
                        continue
                    nb = b + dd
                    if wall[nb] or nb in bx:
                        continue
                    if self.slide:
                        while not wall[nb + dd] and (nb + dd) not in bx:
                            nb += dd
                    if dead[nb]:
                        continue
                    nboxes = (bx - {b}) | {nb}
                    if self.freeze_deadlock(nb, nboxes):  # also when nb is on a target: it may freeze others
                        continue
                    ns = (nboxes, b)
                    ng = g + reach[stand] + 1
                    if ng >= g_best.get(ns, INF):
                        continue
                    hn = self.heuristic(nboxes)
                    if hn >= _BIG:
                        continue
                    g_best[ns] = ng
                    parent[ns] = (s, b, dd, ch)
                    heapq.heappush(heap, (ng + weight * hn, -ng, next(cnt), ns))
        return SearchResult("unsolvable", None, None, expanded, time.perf_counter() - t0)

    def _walk(self, src: int, dst: int, boxes) -> str:
        prev = {src: None}
        q = deque([src])
        while q:
            c = q.popleft()
            if c == dst:
                break
            for dd, ch in self.dirs:
                n = c + dd
                if n not in prev and not self.wall[n] and n not in boxes:
                    prev[n] = (c, ch)
                    q.append(n)
        out = []
        c = dst
        while prev[c] is not None:
            c, ch = prev[c]
            out.append(ch)
        return "".join(reversed(out))

    def _plan(self, s, parent) -> str:
        steps = []
        while parent[s] is not None:
            prev, b, dd, ch = parent[s]
            steps.append((prev, b, dd, ch))
            s = prev
        plan = []
        for (bx, p), b, dd, ch in reversed(steps):
            plan.append(self._walk(p, b - dd, bx))
            plan.append(ch)
        return "".join(plan)


def solve_env(env, max_expansions: int = 200_000, time_limit: float | None = None, weight: float = 1.0,
              start=None) -> SearchResult:
    """Push-level A* from the env's initial state (or ``start``, a SokobanState)."""
    lv = env.level
    s = env._initial_state() if start is None else start
    solver = PushSolver(lv.walls, lv.target_list, slide=(env.env_name == "pushpush"))
    return solver.solve(s.player, s.boxes, max_expansions=max_expansions, time_limit=time_limit, weight=weight)
