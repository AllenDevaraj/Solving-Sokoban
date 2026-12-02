"""Minimal synchronous vector env with explicit same-step auto-reset.

Gymnasium's own vector envs changed auto-reset semantics in 1.0; this wrapper
keeps one documented behaviour for every learner:

* ``step(actions)`` returns ``(obs, rewards, terminated, truncated, infos)``
  where ``obs[i]`` is already the first observation of the *next* episode when
  ``terminated[i] or truncated[i]``.
* For finished sub-envs, ``infos[i]["final_obs"]`` holds the true last
  observation (needed for bootstrapping on truncation), and
  ``infos[i]["episode"]`` holds the episode summary.

Every transition counts as one environment step towards the budget.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .base import PuzzleEnv


class SyncVectorEnv:
    def __init__(self, env_fns: Sequence[Callable[[], PuzzleEnv]]):
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self.obs_shape = self.single_observation_space.shape

    def reset(self, seed: int | None = None, options: Sequence[dict] | None = None):
        obs = np.zeros((self.num_envs, *self.obs_shape), dtype=np.uint8)
        infos = []
        for i, env in enumerate(self.envs):
            s = None if seed is None else seed + i
            o, info = env.reset(seed=s, options=None if options is None else options[i])
            obs[i] = o
            infos.append(info)
        return obs, infos

    def step(self, actions):
        n = self.num_envs
        obs = np.zeros((n, *self.obs_shape), dtype=np.uint8)
        rewards = np.zeros(n, dtype=np.float32)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        infos = []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, info = env.step(int(a))
            if te or tr:
                info["final_obs"] = o
                o, _ = env.reset()
            obs[i], rewards[i], terminated[i], truncated[i] = o, r, te, tr
            infos.append(info)
        return obs, rewards, terminated, truncated, infos

    def close(self):
        for env in self.envs:
            env.close()
