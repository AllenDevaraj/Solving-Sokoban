"""Clipped PPO (Schulman et al. 2017) with GAE for the grid puzzles.

Episode boundaries inside a rollout:

* ``terminated`` (puzzle solved): no bootstrap.
* ``truncated`` (action limit): the value of the true final observation is
  bootstrapped by adding ``gamma * V(final_obs)`` to that step's reward; the
  episode boundary then stops GAE from propagating across episodes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from .networks import ActorCritic, count_parameters


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2.5e-4
    adam_eps: float = 1e-5
    anneal_lr: bool = True
    num_envs: int = 16
    num_steps: int = 128  # rollout length per env
    update_epochs: int = 4
    num_minibatches: int = 4
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    target_kl: float | None = None
    eval_sample: bool = False  # evaluation: argmax (default) or sample
    conv_channels: list = field(default_factory=lambda: [64, 64, 64])
    hidden: int = 256

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names - {"type", "name"}
        if unknown:
            raise KeyError(f"unknown PPO config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in names})


def compute_gae(rewards, values, episode_end, next_value, gamma: float, lam: float):
    """GAE over a (T, N) rollout.

    rewards, values, episode_end: (T, N); ``episode_end[t]`` is True when the episode
    ended after the action at step t (terminated or truncated; any truncation
    bootstrap must already be folded into ``rewards[t]``). next_value: (N,) value of the
    observation after the last step. Returns (advantages, returns), both (T, N).
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - episode_end[t].float()
        delta = rewards[t] + gamma * nv * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


class PPOAgent:
    def __init__(self, cfg: PPOConfig, obs_shape, n_actions: int, device, total_steps: int, seed: int = 0):
        self.cfg, self.n_actions, self.device = cfg, n_actions, torch.device(device)
        self.total_steps = int(total_steps)
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(obs_shape, n_actions, cfg.conv_channels, cfg.hidden).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        self.batch_size = cfg.num_envs * cfg.num_steps
        self.minibatch_size = self.batch_size // cfg.num_minibatches
        self.num_updates_total = max(1, self.total_steps // self.batch_size)
        self.updates = 0
        self.grad_updates = 0
        self.num_parameters = count_parameters(self.net)
        n, T = cfg.num_envs, cfg.num_steps
        self.buf_obs = torch.zeros((T, n, *obs_shape), dtype=torch.uint8, device=self.device)
        self.buf_actions = torch.zeros((T, n), dtype=torch.long, device=self.device)
        self.buf_logp = torch.zeros((T, n), device=self.device)
        self.buf_rewards = torch.zeros((T, n), device=self.device)
        self.buf_end = torch.zeros((T, n), dtype=torch.bool, device=self.device)
        self.buf_values = torch.zeros((T, n), device=self.device)

    @torch.no_grad()
    def act(self, obs: np.ndarray):
        logits, value = self.net(torch.as_tensor(obs, device=self.device))
        dist = Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a), value

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> np.ndarray:
        logits, _ = self.net(torch.as_tensor(obs, device=self.device))
        if self.cfg.eval_sample:
            return Categorical(logits=logits).sample().cpu().numpy()
        return logits.argmax(1).cpu().numpy()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> torch.Tensor:
        return self.net.value(torch.as_tensor(obs, device=self.device))

    def collect(self, vec, obs: np.ndarray, on_step=None):
        """Fills the rollout buffer. Returns the next observation.

        ``on_step(rewards, terminated, truncated, infos)`` is called per vector step
        (used by the trainer for episode logging and step counting).
        """
        c = self.cfg
        for t in range(c.num_steps):
            a, logp, v = self.act(obs)
            next_obs, r, te, tr, infos = vec.step(a.cpu().numpy())
            r_t = torch.as_tensor(r, device=self.device, dtype=torch.float32)
            trunc_idx = np.flatnonzero(tr & ~te)
            if trunc_idx.size:
                final = np.stack([infos[i]["final_obs"] for i in trunc_idx])
                r_t[trunc_idx] += c.gamma * self.value(final)
            self.buf_obs[t] = torch.as_tensor(obs, device=self.device)
            self.buf_actions[t], self.buf_logp[t], self.buf_values[t] = a, logp, v
            self.buf_rewards[t] = r_t
            self.buf_end[t] = torch.as_tensor(te | tr, device=self.device)
            obs = next_obs
            if on_step is not None:
                on_step(r, te, tr, infos)
        self.next_obs = obs
        return obs

    def update(self) -> dict:
        c = self.cfg
        if c.anneal_lr:
            frac = 1.0 - self.updates / self.num_updates_total
            self.optimizer.param_groups[0]["lr"] = max(frac, 0.0) * c.lr
        next_value = self.value(self.next_obs)
        adv, ret = compute_gae(self.buf_rewards, self.buf_values, self.buf_end, next_value, c.gamma, c.gae_lambda)
        b_obs = self.buf_obs.reshape(-1, *self.buf_obs.shape[2:])
        b_act, b_logp = self.buf_actions.reshape(-1), self.buf_logp.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), self.buf_values.reshape(-1)
        idx = np.arange(self.batch_size)
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        n_mb = 0
        for _ in range(c.update_epochs):
            self.rng.shuffle(idx)
            stop = False
            for start in range(0, self.batch_size, self.minibatch_size):
                mb = torch.as_tensor(idx[start:start + self.minibatch_size], device=self.device)
                logits, v = self.net(b_obs[mb])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(b_act[mb])
                log_ratio = logp - b_logp[mb]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > c.clip_coef).float().mean()
                mb_adv = b_adv[mb]
                if c.norm_adv and len(mb) > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - c.clip_coef, 1 + c.clip_coef)).mean()
                if c.clip_vloss:
                    v_clipped = b_val[mb] + (v - b_val[mb]).clamp(-c.clip_coef, c.clip_coef)
                    v_loss = 0.5 * torch.max((v - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * F.mse_loss(v, b_ret[mb])
                entropy = dist.entropy().mean()
                loss = pg_loss - c.ent_coef * entropy + c.vf_coef * v_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.optimizer.step()
                self.grad_updates += 1
                n_mb += 1
                for k, val in (("pg_loss", pg_loss), ("v_loss", v_loss), ("entropy", entropy),
                               ("approx_kl", approx_kl), ("clipfrac", clipfrac)):
                    stats[k] += val.item()
            if c.target_kl is not None and approx_kl.item() > c.target_kl:
                stop = True
            if stop:
                break
        self.updates += 1
        stats = {k: v / max(n_mb, 1) for k, v in stats.items()}
        stats["lr"] = self.optimizer.param_groups[0]["lr"]
        return stats

    # ----- checkpointing ----------------------------------------------------
    def state_dict(self, include_replay: bool = False) -> dict:
        return {
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "grad_updates": self.grad_updates,
            "rng": self.rng.bit_generator.state,
            "config": asdict(self.cfg),
        }

    def load_state_dict(self, d: dict) -> bool:
        self.net.load_state_dict(d["net"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.updates, self.grad_updates = int(d["updates"]), int(d["grad_updates"])
        self.rng.bit_generator.state = d["rng"]
        return False

    def policy_fn(self):
        return self.greedy

    def stochastic_policy_fn(self, seed: int = 0, epsilon: float = 0.0):
        """Secondary evaluation policy: sample from the policy, with a private torch generator so
        evaluation never touches training randomness. ``epsilon`` is unused (kept for one signature)."""
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        @torch.no_grad()
        def policy(obs):
            logits, _ = self.net(torch.as_tensor(obs, device=self.device))
            return torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(1).cpu().numpy()

        return policy
