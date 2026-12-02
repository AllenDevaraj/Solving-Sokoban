"""Replay storage, n-step accumulation and prioritized sampling.

Every stored transition is ``(obs, action, reward, next_obs, discount)`` where
``reward`` is the (n-step) discounted return and ``discount`` is the factor to
apply to the bootstrap value of ``next_obs``:

* ``gamma ** k`` when the k-step window ended without a true termination
  (including time-limit truncation, which *does* bootstrap from the final obs);
* ``0`` when the window reached a true terminal state.

So the learner's target is always ``reward + discount * V(next_obs)`` and never
needs a separate ``done`` flag.
"""

from __future__ import annotations

from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape, obs_dtype=np.uint8):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.discounts = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward, next_obs, discount) -> int:
        i = self.pos
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.discounts[i] = discount
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _gather(self, idx: np.ndarray) -> dict:
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "discounts": self.discounts[idx],
            "indices": idx,
            "weights": np.ones(len(idx), dtype=np.float32),
        }

    def sample(self, batch_size: int, rng: np.random.Generator, **_) -> dict:
        idx = rng.integers(0, self.size, size=batch_size)
        return self._gather(idx)

    def update_priorities(self, indices, priorities) -> None:  # uniform: no-op
        pass

    # --- persistence (optional; used for exact resume) --------------------
    def state_dict(self) -> dict:
        n = self.size
        return {
            "obs": self.obs[:n].copy() if n < self.capacity else self.obs,
            "next_obs": self.next_obs[:n].copy() if n < self.capacity else self.next_obs,
            "actions": self.actions[:n], "rewards": self.rewards[:n],
            "discounts": self.discounts[:n], "pos": self.pos, "size": self.size,
        }

    def load_state_dict(self, d: dict) -> None:
        n = int(d["size"])
        self.obs[:n], self.next_obs[:n] = d["obs"][:n], d["next_obs"][:n]
        self.actions[:n], self.rewards[:n], self.discounts[:n] = d["actions"][:n], d["rewards"][:n], d["discounts"][:n]
        self.pos, self.size = int(d["pos"]), n


class SegmentTree:
    """Array-backed binary tree over a power-of-two number of leaves."""

    def __init__(self, capacity: int, op, neutral: float):
        self.n = 1
        while self.n < capacity:
            self.n *= 2
        self.op, self.neutral = op, neutral
        self.tree = np.full(2 * self.n, neutral, dtype=np.float64)

    def update_one(self, i: int, value: float) -> None:
        t, op = self.tree, self.scalar_op
        i = int(i) + self.n
        t[i] = value
        i //= 2
        while i >= 1:
            t[i] = op(t[2 * i], t[2 * i + 1])
            i //= 2

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        idx = np.asarray(idx, dtype=np.int64) + self.n
        self.tree[idx] = values
        # propagate up level by level (vectorised; duplicates are harmless)
        idx = np.unique(idx // 2)
        while idx.size and idx[0] >= 1:
            self.tree[idx] = self.op(self.tree[2 * idx], self.tree[2 * idx + 1])
            if idx[0] == 1:
                break
            idx = np.unique(idx // 2)

    def root(self) -> float:
        return float(self.tree[1])

    def leaf(self, idx) -> np.ndarray:
        return self.tree[np.asarray(idx) + self.n]


class SumTree(SegmentTree):
    scalar_op = staticmethod(float.__add__)

    def __init__(self, capacity: int):
        super().__init__(capacity, np.add, 0.0)

    def find_prefix(self, values: np.ndarray) -> np.ndarray:
        """For each value v in [0, total) returns the leaf index i with
        sum(p[:i]) <= v < sum(p[:i+1])."""
        idx = np.ones(len(values), dtype=np.int64)
        v = np.asarray(values, dtype=np.float64).copy()
        while idx[0] < self.n:
            left = 2 * idx
            go_right = v >= self.tree[left]
            v = np.where(go_right, v - self.tree[left], v)
            idx = np.where(go_right, left + 1, left)
        return idx - self.n


class MinTree(SegmentTree):
    scalar_op = staticmethod(min)

    def __init__(self, capacity: int):
        super().__init__(capacity, np.minimum, np.inf)


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional prioritized replay (Schaul et al. 2016).

    ``P(i) = p_i^alpha / sum_k p_k^alpha``; IS weight ``w_i = (N P(i))^-beta / max_j w_j``
    with the max taken over the whole buffer (via the min priority), so weights are
    in (0, 1]. New transitions get the running max priority.
    """

    def __init__(self, capacity: int, obs_shape, alpha: float = 0.6, eps: float = 1e-6, obs_dtype=np.uint8,
                 weight_norm: str = "buffer"):
        super().__init__(capacity, obs_shape, obs_dtype)
        self.alpha, self.eps = float(alpha), float(eps)
        if weight_norm not in ("buffer", "batch"):
            raise ValueError(weight_norm)
        # "buffer": divide by the largest weight in the whole buffer (Schaul et al.; OpenAI baselines).
        #   With near-zero TD errors the min priority ~ eps, so every weight can become tiny.
        # "batch": divide by the largest weight in the sampled batch (Dopamine's Rainbow).
        self.weight_norm = weight_norm
        self.sum_tree = SumTree(self.capacity)
        self.min_tree = MinTree(self.capacity)
        self.max_priority = 1.0  # raw (pre-alpha) priority

    def add(self, obs, action, reward, next_obs, discount) -> int:
        i = super().add(obs, action, reward, next_obs, discount)
        p = self.max_priority ** self.alpha
        self.sum_tree.update_one(i, p)
        self.min_tree.update_one(i, p)
        return i

    def sample(self, batch_size: int, rng: np.random.Generator, beta: float = 0.4) -> dict:
        total = self.sum_tree.root()
        # stratified: one uniform draw per equal-mass segment
        bounds = np.linspace(0.0, total, batch_size + 1)
        u = rng.uniform(bounds[:-1], bounds[1:])
        u = np.minimum(u, np.nextafter(total, 0.0))
        idx = self.sum_tree.find_prefix(u)
        idx = np.minimum(idx, self.size - 1)  # guard against float round-off past the end
        batch = self._gather(idx)
        p = self.sum_tree.leaf(idx) / total
        w = (self.size * p) ** (-beta)
        if self.weight_norm == "buffer":
            p_min = self.min_tree.root() / total
            max_w = (self.size * p_min) ** (-beta)
        else:
            max_w = w.max()
        batch["weights"] = (w / max_w).astype(np.float32)
        return batch

    def update_priorities(self, indices, priorities) -> None:
        pr = np.abs(np.asarray(priorities, dtype=np.float64)) + self.eps
        self.max_priority = max(self.max_priority, float(pr.max()))
        pa = pr ** self.alpha
        # the last write wins for duplicate indices, same in both trees
        self.sum_tree.update(np.asarray(indices), pa)
        self.min_tree.update(np.asarray(indices), pa)

    def state_dict(self) -> dict:
        d = super().state_dict()
        d["leaf_priorities"] = self.sum_tree.leaf(np.arange(self.size))
        d["max_priority"] = self.max_priority
        return d

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        idx = np.arange(self.size)
        self.sum_tree.update(idx, d["leaf_priorities"])
        self.min_tree.update(idx, d["leaf_priorities"])
        self.max_priority = float(d["max_priority"])


class NStepAccumulator:
    """Per-environment sliding window producing n-step transitions.

    Call :meth:`push` once per env step with the vector env outputs. For an
    episode that ends this step, ``final_obs`` must be the true last observation
    (``info["final_obs"]`` from :class:`SyncVectorEnv`), because ``next_obs`` is
    then already the first observation of the next episode.
    """

    def __init__(self, num_envs: int, n: int, gamma: float):
        self.n, self.gamma = int(n), float(gamma)
        self.windows = [deque() for _ in range(num_envs)]

    def _emit(self, window, next_obs, terminal: bool):
        ret, disc = 0.0, 1.0
        for _, _, r in window:
            ret += disc * r
            disc *= self.gamma
        o, a, _ = window[0]
        return (o, a, ret, next_obs, 0.0 if terminal else disc)

    def push(self, env_idx, obs, action, reward, next_obs, terminated, truncated, final_obs=None):
        """Returns a list of finished transitions (possibly empty)."""
        w = self.windows[env_idx]
        w.append((obs, int(action), float(reward)))
        out = []
        if terminated or truncated:
            last = final_obs if final_obs is not None else next_obs
            while w:
                out.append(self._emit(w, last, terminal=bool(terminated)))
                w.popleft()
        elif len(w) == self.n:
            out.append(self._emit(w, next_obs, terminal=False))
            w.popleft()
        return out

    def clear(self):
        for w in self.windows:
            w.clear()
