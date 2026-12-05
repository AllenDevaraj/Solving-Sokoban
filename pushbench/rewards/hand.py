"""Hand-designed reward: completion bonus + step cost + potential-based shaping.

    r = success_bonus * [solved] - step_cost + scale * (gamma * Phi(s') - Phi(s))

Potentials (both are 0 exactly when the puzzle is solved):

* Sokoban: Phi(s) = -(minimum-cost assignment of boxes to targets), where the
  cost of box b -> target t is the number of pushes a lone box needs to reach t
  given the static walls (reverse BFS that requires a free cell for the player
  behind the box). It is a progress heuristic and ignores box interactions.
* PushPush: Phi(s) = -(minimum-cost assignment of boxes to targets by
  Manhattan distance); see PushPushPotential for why not push distances.

Sokoban positions from which a lone box can never reach a target get distance
``max finite distance in that map + 2``, a mild, bounded deadlock signal.

Terminal and time-limit handling (Ng et al. 1999): on success the next-state
potential is defined as 0 (it already is 0 for both potentials). On time-limit
truncation the real next-state potential is used, because learners bootstrap
from that state. No other heuristic penalties are included.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..environments.base import DELTAS

INF = 1 << 30


def _per_target_push_dist(walls: np.ndarray, target) -> np.ndarray:
    h, w = walls.shape
    dist = np.full((h, w), INF, dtype=np.int64)
    dist[target] = 0
    q = deque([target])
    while q:
        pr, pc = q.popleft()
        for dr, dc in DELTAS:
            qr, qc = pr - dr, pc - dc
            sr, sc = qr - dr, qc - dc
            if not (0 <= sr < h and 0 <= sc < w) or walls[qr, qc] or walls[sr, sc] or dist[qr, qc] != INF:
                continue
            dist[qr, qc] = dist[pr, pc] + 1
            q.append((qr, qc))
    finite = dist[dist < INF]
    dist[dist >= INF] = (finite.max() if finite.size else 0) + 2
    return dist


class SokobanPotential:
    def prepare(self, env):
        lv = env.level
        return np.stack([_per_target_push_dist(lv.walls, t) for t in lv.target_list])  # (T, H, W)

    def __call__(self, cache, state) -> float:
        boxes = list(state.boxes)
        cost = cache[:, [b[0] for b in boxes], [b[1] for b in boxes]].T  # (B, T)
        if len(boxes) == 1:
            return -float(cost.min())
        r, c = linear_sum_assignment(cost)
        return -float(cost[r, c].sum())


class PushPushPotential:
    """-(min-cost assignment of boxes to targets by Manhattan distance).

    With sliding boxes, wall-aware push distances computed for a lone box are not
    meaningful (other boxes act as stoppers), so this is a plain geometric
    progress heuristic. It is 0 exactly when every box is on a target.
    """

    def prepare(self, env):
        return np.array(env.level.target_list)  # (T, 2)

    def __call__(self, cache, state) -> float:
        boxes = np.array(sorted(state.boxes))  # (B, 2)
        cost = np.abs(boxes[:, None, :] - cache[None, :, :]).sum(-1)
        r, c = linear_sum_assignment(cost)
        return -float(cost[r, c].sum())


class PotentialShapedReward:
    """``shaping_gamma`` (default: ``gamma``) is the discount inside the shaping term.

    With the default, a move that changes nothing earns ``(1 - gamma) * (-Phi(s))`` of shaping, which
    for gamma 0.99 and a few pushes left is +0.03 to +0.05, more than the 0.01 step cost, so idling
    nets a small positive reward. In Experiment B, removing it stopped Double DQN's late decline but did not
    raise its peak (LOG.md).
    ``shaping_gamma=1.0`` ("idle-safe") makes that term exactly 0, so an idle move nets ``-step_cost``
    and the total shaping keeps its size. The price: the shaping is no longer exactly potential-based
    for a discounted learner; it adds ``(1 - gamma) * Phi(s')`` per step, a penalty of exactly
    0.01 x (remaining push distance) that favours states close to the goal.
    """

    def __init__(self, potential, gamma: float, success_bonus: float = 10.0, step_cost: float = 0.01,
                 scale: float = 1.0, name: str = "hand", shaping_gamma: float | None = None):
        self.potential = potential
        self.gamma = float(gamma)
        self.shaping_gamma = self.gamma if shaping_gamma is None else float(shaping_gamma)
        self.success_bonus = float(success_bonus)
        self.step_cost = float(step_cost)
        self.scale = float(scale)
        self.name = name
        self._caches: dict[str, object] = {}
        self._cache = None

    def reset(self, env, state):
        pid = env.spec_current.puzzle_id
        if pid not in self._caches:
            self._caches[pid] = self.potential.prepare(env)
        self._cache = self._caches[pid]

    def phi(self, state) -> float:
        return self.potential(self._cache, state)

    def __call__(self, env, prev_state, next_state, event):
        phi_prev = self.phi(prev_state)
        phi_next = 0.0 if event.success else self.phi(next_state)
        shaping = self.scale * (self.shaping_gamma * phi_next - phi_prev)
        success = self.success_bonus if event.success else 0.0
        r = success - self.step_cost + shaping
        return r, {"success": success, "step": -self.step_cost, "shaping": shaping}


def make_hand_reward(env_name: str, gamma: float = 0.99, **kwargs):
    pot = {"sokoban": SokobanPotential, "pushpush": PushPushPotential}[env_name]()
    return PotentialShapedReward(pot, gamma=gamma, **kwargs)
