"""Neural networks shared by all learners.

All networks take ``uint8`` grid observations of shape ``(B, C, H, W)`` with
binary channels and cast them to float (no rescaling is needed).

Layout (identical torso for every method, so capacity is comparable):

    conv3x3(C -> c1) -> ReLU -> conv3x3(c1 -> c2) -> ReLU -> conv3x3(c2 -> c3) -> ReLU
    -> flatten -> Linear(c3*H*W -> hidden) -> ReLU -> head

Heads
* plain Q:       Linear(hidden -> A * atoms)
* dueling Q:     Linear(hidden -> atoms) [value] + Linear(hidden -> A * atoms) [advantage],
                 combined as V + A - mean_a(A). The hidden layer is shared, so a dueling
                 network adds only ``hidden * atoms + atoms`` parameters.
* distributional (C51): the head emits ``atoms`` logits per action; softmax over atoms
                 (applied after dueling aggregation, as in Rainbow).
* noisy:         the hidden Linear and all head Linears become factorised-Gaussian
                 NoisyLinear layers (Fortunato et al. 2018). In ``eval()`` mode they use
                 the mean weights only, so evaluation is deterministic.
* actor-critic:  shared hidden layer, policy head Linear(hidden -> A), value head
                 Linear(hidden -> 1), orthogonal init (PPO convention).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy linear layer.

    ``weight = mu_w + sigma_w * (f(eps_out) f(eps_in)^T)``, ``f(x) = sign(x) sqrt(|x|)``.
    Noise is resampled only by :meth:`reset_noise`. In eval mode the layer is the
    deterministic linear map with the mean parameters.
    """

    def __init__(self, in_features: int, out_features: int, sigma0: float = 0.5):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("eps_in", torch.zeros(in_features))
        self.register_buffer("eps_out", torch.zeros(out_features))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight_mu, -bound, bound)
        nn.init.uniform_(self.bias_mu, -bound, bound)
        nn.init.constant_(self.weight_sigma, sigma0 / math.sqrt(in_features))
        nn.init.constant_(self.bias_sigma, sigma0 / math.sqrt(in_features))
        self.reset_noise()

    @staticmethod
    def _f(x: torch.Tensor) -> torch.Tensor:
        return x.sign() * x.abs().sqrt()

    @torch.no_grad()
    def reset_noise(self) -> None:
        self.eps_in.copy_(self._f(torch.randn(self.in_features, device=self.eps_in.device)))
        self.eps_out.copy_(self._f(torch.randn(self.out_features, device=self.eps_out.device)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return F.linear(x, self.weight_mu, self.bias_mu)
        w = self.weight_mu + self.weight_sigma * torch.outer(self.eps_out, self.eps_in)
        b = self.bias_mu + self.bias_sigma * self.eps_out
        return F.linear(x, w, b)


def _linear(in_f: int, out_f: int, noisy: bool, sigma0: float) -> nn.Module:
    return NoisyLinear(in_f, out_f, sigma0) if noisy else nn.Linear(in_f, out_f)


class GridTorso(nn.Module):
    def __init__(self, obs_shape: Sequence[int], conv_channels: Sequence[int] = (64, 64, 64)):
        super().__init__()
        c, h, w = obs_shape
        layers, prev = [], c
        for ch in conv_channels:
            layers += [nn.Conv2d(prev, ch, kernel_size=3, padding=1), nn.ReLU()]
            prev = ch
        self.convs = nn.Sequential(*layers)
        self.out_dim = prev * h * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x.float()).flatten(1)


class QNetwork(nn.Module):
    def __init__(
        self,
        obs_shape: Sequence[int],
        n_actions: int,
        conv_channels: Sequence[int] = (64, 64, 64),
        hidden: int = 256,
        dueling: bool = False,
        noisy: bool = False,
        distributional: bool = False,
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        noisy_sigma0: float = 0.5,
    ):
        super().__init__()
        self.n_actions = n_actions
        self.dueling, self.noisy, self.distributional = dueling, noisy, distributional
        self.n_atoms = n_atoms if distributional else 1
        self.torso = GridTorso(obs_shape, conv_channels)
        self.fc = _linear(self.torso.out_dim, hidden, noisy, noisy_sigma0)
        self.adv = _linear(hidden, n_actions * self.n_atoms, noisy, noisy_sigma0)
        self.val = _linear(hidden, self.n_atoms, noisy, noisy_sigma0) if dueling else None
        if distributional:
            self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))
        else:
            self.support = None

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, A, atoms) pre-softmax outputs (atoms=1 for scalar Q)."""
        h = F.relu(self.fc(self.torso(x)))
        a = self.adv(h).view(-1, self.n_actions, self.n_atoms)
        if self.dueling:
            v = self.val(h).view(-1, 1, self.n_atoms)
            return v + a - a.mean(dim=1, keepdim=True)
        return a

    def log_probs(self, x: torch.Tensor) -> torch.Tensor:
        """(B, A, atoms) log-probabilities. Only for distributional networks."""
        assert self.distributional
        return F.log_softmax(self._head(x), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, A) Q-values (expected value of the distribution if distributional)."""
        out = self._head(x)
        if self.distributional:
            return (F.softmax(out, dim=-1) * self.support).sum(-1)
        return out.squeeze(-1)

    def reset_noise(self) -> None:
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


def _ortho(layer: nn.Module, gain: float) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_shape: Sequence[int],
        n_actions: int,
        conv_channels: Sequence[int] = (64, 64, 64),
        hidden: int = 256,
    ):
        super().__init__()
        self.torso = GridTorso(obs_shape, conv_channels)
        for m in self.torso.modules():
            if isinstance(m, nn.Conv2d):
                _ortho(m, math.sqrt(2))
        self.fc = _ortho(nn.Linear(self.torso.out_dim, hidden), math.sqrt(2))
        self.pi = _ortho(nn.Linear(hidden, n_actions), 0.01)
        self.v = _ortho(nn.Linear(hidden, 1), 1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc(self.torso(x)))
        return self.pi(h), self.v(h).squeeze(-1)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[1]


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def to_tensor(obs: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(obs, device=device)
