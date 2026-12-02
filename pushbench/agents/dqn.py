"""One configurable DQN-family agent.

Flags (all independent):

* ``double``         target action chosen by the online net, evaluated by the target net
                     (van Hasselt et al. 2016). Off: max over the target net.
* ``dueling``        dueling head (Wang et al. 2016).
* ``prioritized``    proportional PER with IS weights (Schaul et al. 2016).
* ``n_step``         n-step returns (n=1 is ordinary one-step TD).
* ``distributional`` C51 categorical return distribution (Bellemare et al. 2017).
* ``noisy``          NoisyNet exploration (Fortunato et al. 2018); epsilon is then 0.

Rainbow (Hessel et al. 2018) = all six. Budget bookkeeping is in environment
transitions: gradient updates are scheduled so that after ``t`` transitions the
agent has done ``floor((t - learning_starts) / train_freq) * gradient_steps``
updates, independent of the number of parallel environments.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields

import numpy as np
import torch
from torch.nn import functional as F

from .networks import QNetwork, count_parameters
from .replay import NStepAccumulator, PrioritizedReplayBuffer, ReplayBuffer


@dataclass
class DQNConfig:
    double: bool = False
    dueling: bool = False
    prioritized: bool = False
    n_step: int = 1
    distributional: bool = False
    noisy: bool = False

    gamma: float = 0.99
    lr: float = 1e-4
    adam_eps: float = 1.5e-4
    batch_size: int = 64
    buffer_size: int = 200_000
    learning_starts: int = 10_000
    train_freq: int = 4  # transitions per gradient step
    gradient_steps: int = 1
    target_update: int = 2_000  # gradient steps between hard target updates
    grad_clip: float = 10.0
    huber_delta: float = 1.0

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.2  # of the total transition budget

    per_alpha: float = 0.6
    per_beta0: float = 0.4
    per_eps: float = 1e-6
    per_weight_norm: str = "buffer"  # "buffer" (Schaul/baselines) or "batch" (Dopamine); see replay.py

    n_atoms: int = 51
    v_min: float | None = None  # None -> taken from env.value_range
    v_max: float | None = None
    noisy_sigma0: float = 0.5

    conv_channels: list = field(default_factory=lambda: [64, 64, 64])
    hidden: int = 256
    num_envs: int = 8

    @classmethod
    def from_dict(cls, d: dict) -> "DQNConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names - {"type", "name"}
        if unknown:
            raise KeyError(f"unknown DQN config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in names})


def categorical_projection(
    next_probs: torch.Tensor, rewards: torch.Tensor, discounts: torch.Tensor, support: torch.Tensor
) -> torch.Tensor:
    """Projects ``r + discount * z`` (z ~ next_probs on ``support``) back onto ``support``.

    next_probs: (B, K); rewards, discounts: (B,); support: (K,) evenly spaced.
    Returns (B, K) probabilities that sum to 1.
    """
    k = support.numel()
    v_min, v_max = support[0].item(), support[-1].item()
    dz = (v_max - v_min) / (k - 1)
    tz = (rewards[:, None] + discounts[:, None] * support[None, :]).clamp(v_min, v_max)
    b = (tz - v_min) / dz
    lo, hi = b.floor().long(), b.ceil().long()
    # when b is an exact integer lo == hi: give all mass to lo
    w_hi = b - lo.float()
    w_lo = 1.0 - w_hi
    out = torch.zeros_like(next_probs)
    out.scatter_add_(1, lo, next_probs * w_lo)
    out.scatter_add_(1, hi, next_probs * w_hi)
    return out


class DQNAgent:
    def __init__(self, cfg: DQNConfig, obs_shape, n_actions: int, device, total_steps: int, seed: int = 0):
        self.cfg, self.n_actions, self.device = cfg, n_actions, torch.device(device)
        self.total_steps = int(total_steps)
        self.rng = np.random.default_rng(seed)
        if cfg.distributional and (cfg.v_min is None or cfg.v_max is None):
            raise ValueError("distributional agent needs v_min/v_max")
        net_kw = dict(
            conv_channels=cfg.conv_channels, hidden=cfg.hidden, dueling=cfg.dueling, noisy=cfg.noisy,
            distributional=cfg.distributional, n_atoms=cfg.n_atoms,
            v_min=cfg.v_min if cfg.v_min is not None else -10.0,
            v_max=cfg.v_max if cfg.v_max is not None else 10.0,
            noisy_sigma0=cfg.noisy_sigma0,
        )
        self.online = QNetwork(obs_shape, n_actions, **net_kw).to(self.device)
        self.target = copy.deepcopy(self.online)
        self.target.train()  # noisy target nets keep sampling noise (Rainbow); no dropout/BN anywhere
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr, eps=cfg.adam_eps)
        if cfg.prioritized:
            self.buffer = PrioritizedReplayBuffer(cfg.buffer_size, obs_shape, alpha=cfg.per_alpha, eps=cfg.per_eps,
                                                  weight_norm=cfg.per_weight_norm)
        else:
            self.buffer = ReplayBuffer(cfg.buffer_size, obs_shape)
        self.nstep = NStepAccumulator(cfg.num_envs, cfg.n_step, cfg.gamma)
        self.grad_updates = 0
        # resume-without-replay support: no updates until the buffer is refilled,
        # and no catch-up burst afterwards (the skipped updates are recorded).
        self.pause_until = 0
        self.skipped_updates = 0
        self._rebase = False
        self.num_parameters = count_parameters(self.online)

    # ----- acting ---------------------------------------------------------
    def epsilon(self, env_steps: int) -> float:
        if self.cfg.noisy:
            return 0.0
        c = self.cfg
        horizon = max(1, int(c.eps_fraction * self.total_steps))
        frac = min(1.0, env_steps / horizon)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def act(self, obs: np.ndarray, env_steps: int) -> np.ndarray:
        """Training-time behaviour policy (epsilon-greedy or noisy greedy)."""
        if self.cfg.noisy:
            self.online.reset_noise()
        q = self.online(torch.as_tensor(obs, device=self.device))
        actions = q.argmax(1).cpu().numpy()
        eps = self.epsilon(env_steps)
        if eps > 0:
            explore = self.rng.random(len(actions)) < eps
            actions[explore] = self.rng.integers(0, self.n_actions, size=int(explore.sum()))
        return actions

    @torch.no_grad()
    def greedy(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic evaluation policy: argmax Q, no epsilon, noise off (mean weights)."""
        was_training = self.online.training
        self.online.eval()
        try:
            q = self.online(torch.as_tensor(obs, device=self.device))
            return q.argmax(1).cpu().numpy()
        finally:
            self.online.train(was_training)

    # ----- storage ----------------------------------------------------------
    def observe(self, obs, actions, rewards, next_obs, terminated, truncated, infos) -> None:
        for i in range(len(actions)):
            final = infos[i].get("final_obs") if (terminated[i] or truncated[i]) else None
            for tr in self.nstep.push(i, obs[i], actions[i], rewards[i], next_obs[i],
                                      bool(terminated[i]), bool(truncated[i]), final):
                self.buffer.add(*tr)

    # ----- learning ---------------------------------------------------------
    def scheduled_updates(self, env_steps: int) -> int:
        c = self.cfg
        if env_steps < c.learning_starts:
            return 0
        return ((env_steps - c.learning_starts) // c.train_freq + 1) * c.gradient_steps

    def updates_due(self, env_steps: int) -> int:
        c = self.cfg
        if env_steps < c.learning_starts or len(self.buffer) < c.batch_size or env_steps < self.pause_until:
            return 0
        if self._rebase:
            self.skipped_updates = self.scheduled_updates(env_steps) - self.grad_updates - c.gradient_steps
            self._rebase = False
        return max(0, self.scheduled_updates(env_steps) - self.skipped_updates - self.grad_updates)

    def pause_for_refill(self, env_steps: int) -> None:
        """Called on resume when replay contents were not checkpointed."""
        self.pause_until = env_steps + max(self.cfg.learning_starts, self.cfg.batch_size)
        self._rebase = True

    def beta(self, env_steps: int) -> float:
        b0 = self.cfg.per_beta0
        return b0 + (1.0 - b0) * min(1.0, env_steps / max(1, self.total_steps))

    @torch.no_grad()
    def scalar_targets(self, rewards, discounts, next_obs) -> torch.Tensor:
        q_next_target = self.target(next_obs)
        if self.cfg.double:
            a_star = self.online(next_obs).argmax(1, keepdim=True)
        else:
            a_star = q_next_target.argmax(1, keepdim=True)
        return rewards + discounts * q_next_target.gather(1, a_star).squeeze(1)

    @torch.no_grad()
    def distributional_targets(self, rewards, discounts, next_obs) -> torch.Tensor:
        probs_t = self.target.log_probs(next_obs).exp()  # (B, A, K)
        if self.cfg.double:
            a_star = self.online(next_obs).argmax(1)
        else:
            a_star = (probs_t * self.target.support).sum(-1).argmax(1)
        p = probs_t[torch.arange(len(a_star), device=a_star.device), a_star]
        return categorical_projection(p, rewards, discounts, self.target.support)

    def train_step(self, env_steps: int) -> dict:
        c = self.cfg
        b = self.buffer.sample(c.batch_size, self.rng, beta=self.beta(env_steps))
        dev = self.device
        obs = torch.as_tensor(b["obs"], device=dev)
        next_obs = torch.as_tensor(b["next_obs"], device=dev)
        actions = torch.as_tensor(b["actions"], device=dev)
        rewards = torch.as_tensor(b["rewards"], device=dev)
        discounts = torch.as_tensor(b["discounts"], device=dev)
        weights = torch.as_tensor(b["weights"], device=dev)
        if c.noisy:
            self.online.reset_noise()
            self.target.reset_noise()

        if c.distributional:
            m = self.distributional_targets(rewards, discounts, next_obs)
            logp = self.online.log_probs(obs)[torch.arange(len(actions), device=dev), actions]
            ce = -(m * logp).sum(-1)
            loss = (weights * ce).mean()
            with torch.no_grad():
                kl = (m * (torch.log(m.clamp_min(1e-12)) - logp)).sum(-1)
                prio = kl.abs().cpu().numpy()
                q_taken = (logp.exp() * self.online.support).sum(-1).mean().item()
        else:
            y = self.scalar_targets(rewards, discounts, next_obs)
            q = self.online(obs).gather(1, actions[:, None]).squeeze(1)
            td = q - y
            loss = (weights * F.huber_loss(q, y, reduction="none", delta=c.huber_delta)).mean()
            prio = td.detach().abs().cpu().numpy()
            q_taken = q.mean().item()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.optimizer.step()
        if c.prioritized:
            self.buffer.update_priorities(b["indices"], prio)
        self.grad_updates += 1
        if self.grad_updates % c.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {"loss": loss.item(), "q": q_taken, "grad_norm": float(gnorm), "is_weight_mean": float(weights.mean())}

    def maybe_train(self, env_steps: int) -> dict | None:
        stats = None
        for _ in range(self.updates_due(env_steps)):
            stats = self.train_step(env_steps)
        return stats

    # ----- checkpointing ----------------------------------------------------
    def state_dict(self, include_replay: bool = False) -> dict:
        d = {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "grad_updates": self.grad_updates,
            "skipped_updates": self.skipped_updates,
            "rng": self.rng.bit_generator.state,
            "config": asdict(self.cfg),
        }
        if include_replay:
            d["replay"] = self.buffer.state_dict()
        return d

    def load_state_dict(self, d: dict) -> bool:
        """Returns True if replay contents were restored."""
        self.online.load_state_dict(d["online"])
        self.target.load_state_dict(d["target"])
        self.optimizer.load_state_dict(d["optimizer"])
        self.grad_updates = int(d["grad_updates"])
        self.skipped_updates = int(d.get("skipped_updates", 0))
        self.rng.bit_generator.state = d["rng"]
        self.nstep.clear()
        if "replay" in d:
            self.buffer.load_state_dict(d["replay"])
            return True
        return False

    def policy_fn(self):
        return self.greedy

    def stochastic_policy_fn(self, seed: int = 0, epsilon: float = 0.05):
        """Secondary evaluation policy: epsilon-greedy around the greedy action (noise off), with
        its own RNG so evaluation never touches training randomness."""
        rng = np.random.default_rng(seed)

        def policy(obs):
            a = self.greedy(obs)
            explore = rng.random(len(a)) < epsilon
            a[explore] = rng.integers(0, self.n_actions, size=int(explore.sum()))
            return a

        return policy
