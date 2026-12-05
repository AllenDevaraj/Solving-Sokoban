"""Unit tests for the learning components: networks, Double-DQN targets, C51 projection,
prioritized replay, n-step accumulation and PPO advantage estimation."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from pushbench.agents.dqn import DQNAgent, DQNConfig, categorical_projection
from pushbench.agents.networks import NoisyLinear, QNetwork, count_parameters
from pushbench.agents.ppo import PPOAgent, PPOConfig, compute_gae
from pushbench.agents.replay import NStepAccumulator, PrioritizedReplayBuffer, ReplayBuffer, SumTree

OBS = (4, 5, 7)


def rand_obs(n, seed=0):
    return np.random.default_rng(seed).integers(0, 2, size=(n, *OBS), dtype=np.uint8)


# ----------------------------------------------------------------------------- networks
def test_dueling_aggregation_is_v_plus_centered_a():
    torch.manual_seed(0)
    net = QNetwork(OBS, 4, conv_channels=(8, 8), hidden=16, dueling=True)
    x = torch.as_tensor(rand_obs(3))
    h = F.relu(net.fc(net.torso(x)))
    v, a = net.val(h), net.adv(h)
    expected = v + a - a.mean(1, keepdim=True)
    assert torch.allclose(net(x), expected, atol=1e-6)
    # identifiability: mean advantage is removed, so mean_a Q == V
    assert torch.allclose(net(x).mean(1), v.squeeze(1), atol=1e-6)


def test_param_counts_comparable():
    base = count_parameters(QNetwork(OBS, 4))
    duel = count_parameters(QNetwork(OBS, 4, dueling=True))
    assert duel - base == 256 + 1  # only the value head is added


def test_noisy_linear_deterministic_in_eval_and_stochastic_in_train():
    torch.manual_seed(0)
    layer = NoisyLinear(6, 3)
    x = torch.randn(5, 6)
    layer.eval()
    y1 = layer(x)
    layer.reset_noise()
    y2 = layer(x)
    assert torch.equal(y1, y2)
    assert torch.allclose(y1, F.linear(x, layer.weight_mu, layer.bias_mu))
    layer.train()
    z1 = layer(x)
    assert torch.equal(z1, layer(x))  # noise fixed until reset
    layer.reset_noise()
    assert not torch.allclose(z1, layer(x))


def test_noisy_agent_greedy_is_deterministic_and_restores_mode():
    cfg = DQNConfig(noisy=True, dueling=True, distributional=True, v_min=0.0, v_max=1.0,
                    conv_channels=[8], hidden=16, num_envs=2, buffer_size=100)
    agent = DQNAgent(cfg, OBS, 4, "cpu", total_steps=1000)
    obs = rand_obs(16)
    assert agent.online.training
    a1 = agent.greedy(obs)
    agent.online.reset_noise()
    assert np.array_equal(a1, agent.greedy(obs))
    assert agent.online.training
    assert agent.epsilon(0) == 0.0


# ----------------------------------------------------------------------------- Double DQN
class FixedQ(nn.Module):
    """Returns preset Q-values regardless of input (hand-built net)."""

    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


@pytest.mark.parametrize("double,expected_next", [(True, 3.0), (False, 10.0)])
def test_double_dqn_target_uses_online_argmax_and_target_value(double, expected_next):
    agent = DQNAgent(DQNConfig(double=double, conv_channels=[4], hidden=8, buffer_size=10),
                     OBS, 4, "cpu", total_steps=100)
    agent.online = FixedQ([1.0, 5.0, 2.0, 0.0])  # online argmax = action 1
    agent.target = FixedQ([10.0, 3.0, 7.0, 0.0])  # target max = 10 (action 0)
    r = torch.tensor([0.5, 0.5])
    d = torch.tensor([0.9, 0.0])  # second sample: true terminal
    y = agent.scalar_targets(r, d, torch.zeros(2, *OBS))
    assert torch.allclose(y, torch.tensor([0.5 + 0.9 * expected_next, 0.5]))


# ----------------------------------------------------------------------------- C51
@pytest.mark.parametrize("cfg_cls", [DQNConfig, PPOConfig])
def test_config_from_dict_rejects_unknown_keys(cfg_cls):
    # a misspelled key must fail loudly, never fall back to the default
    with pytest.raises(KeyError, match="learning_rate"):
        cfg_cls.from_dict({"type": "x", "name": "y", "learning_rate": 1e-3})
    assert cfg_cls.from_dict({"type": "x", "name": "y", "lr": 1e-3}).lr == 1e-3


def test_categorical_projection_hand_cases():
    support = torch.tensor([0.0, 1.0, 2.0])
    p = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 0.5]])
    r = torch.tensor([0.5, 1.0, 5.0])
    d = torch.tensor([1.0, 0.0, 1.0])
    m = categorical_projection(p, r, d, support)
    # 1 + 0.5 = 1.5 -> split evenly between atoms 1 and 2
    assert torch.allclose(m[0], torch.tensor([0.0, 0.5, 0.5]))
    # terminal: all mass at r = 1.0 exactly (lo == hi case)
    assert torch.allclose(m[1], torch.tensor([0.0, 1.0, 0.0]))
    # everything beyond v_max is clamped onto the last atom
    assert torch.allclose(m[2], torch.tensor([0.0, 0.0, 1.0]))


def test_categorical_projection_conserves_mass():
    g = torch.Generator().manual_seed(0)
    support = torch.linspace(-10, 10, 51)
    p = torch.softmax(torch.randn(256, 51, generator=g), -1)
    r = torch.randn(256, generator=g) * 5
    d = torch.rand(256, generator=g) * (torch.rand(256, generator=g) > 0.2)
    m = categorical_projection(p, r, d, support)
    assert torch.allclose(m.sum(-1), torch.ones(256), atol=1e-5)
    assert (m >= -1e-7).all()
    # the projection preserves the mean when no clamping happens
    inside = (r.abs() + d * 10 < 10).nonzero().squeeze(1)
    mean_in = (p[inside] * support).sum(-1) * d[inside] + r[inside]
    assert torch.allclose((m[inside] * support).sum(-1), mean_in, atol=1e-4)


# ----------------------------------------------------------------------------- replay
def test_sum_tree_prefix_search():
    t = SumTree(5)
    t.update(np.arange(5), np.array([1.0, 0.0, 2.0, 3.0, 4.0]))
    assert t.root() == 10.0
    vals = np.array([0.0, 0.99, 1.0, 2.99, 3.0, 5.99, 6.0, 9.99])
    assert list(t.find_prefix(vals)) == [0, 0, 2, 2, 3, 3, 4, 4]


def test_per_sampling_proportions_and_is_weights():
    buf = PrioritizedReplayBuffer(8, (1,), alpha=1.0, eps=0.0)
    for i in range(4):
        buf.add(np.array([i]), 0, 0.0, np.array([i]), 0.99)
    pri = np.array([1.0, 2.0, 3.0, 4.0])
    buf.update_priorities(np.arange(4), pri)
    rng = np.random.default_rng(0)
    counts = np.zeros(4)
    for _ in range(4000):
        b = buf.sample(10, rng, beta=1.0)
        np.add.at(counts, b["indices"], 1)
    freq = counts / counts.sum()
    assert np.allclose(freq, pri / pri.sum(), atol=0.01)
    b = buf.sample(64, rng, beta=1.0)
    # beta=1: w_i = (N P_i)^-1 / max_j (N P_j)^-1 = p_min / p_i
    assert np.allclose(b["weights"], 1.0 / pri[b["indices"]], atol=1e-6)
    b = buf.sample(64, rng, beta=0.5)
    assert np.allclose(b["weights"], (1.0 / pri[b["indices"]]) ** 0.5, atol=1e-6)
    assert b["weights"].max() <= 1.0 + 1e-6


def test_per_new_transitions_get_max_priority_and_wraparound():
    buf = PrioritizedReplayBuffer(4, (1,), alpha=0.6)
    for i in range(3):
        buf.add(np.array([i]), 0, 0.0, np.array([i]), 0.9)
    buf.update_priorities(np.array([0, 1, 2]), np.array([0.1, 5.0, 0.2]))
    buf.add(np.array([3]), 0, 0.0, np.array([3]), 0.9)
    assert np.isclose(buf.sum_tree.leaf(3), (5.0 + buf.eps) ** 0.6)
    buf.add(np.array([4]), 0, 0.0, np.array([4]), 0.9)  # overwrites slot 0
    assert buf.size == 4 and buf.obs[0, 0] == 4
    assert np.isclose(buf.sum_tree.root(), buf.sum_tree.leaf(np.arange(4)).sum())
    assert np.isclose(buf.min_tree.root(), buf.sum_tree.leaf(np.arange(4)).min())


def test_uniform_buffer_roundtrip_state():
    buf = ReplayBuffer(5, (2,))
    for i in range(7):
        buf.add(np.array([i, i]), i % 4, float(i), np.array([i + 1, i + 1]), 0.5)
    other = ReplayBuffer(5, (2,))
    other.load_state_dict(buf.state_dict())
    assert other.size == 5 and other.pos == buf.pos
    assert np.array_equal(other.obs, buf.obs) and np.array_equal(other.rewards, buf.rewards)


def test_nstep_terminated_vs_truncated_multi_env():
    acc = NStepAccumulator(num_envs=2, n=3, gamma=0.5)
    o = [np.array([k]) for k in range(10)]
    out = []
    # env 0: rewards 1,2,3,4 then terminated; env 1: rewards 1,1 then truncated
    out += [("e0",) + t for t in acc.push(0, o[0], 0, 1.0, o[1], False, False)]
    out += [("e1",) + t for t in acc.push(1, o[5], 1, 1.0, o[6], False, False)]
    out += [("e0",) + t for t in acc.push(0, o[1], 0, 2.0, o[2], False, False)]
    out += [("e1",) + t for t in acc.push(1, o[6], 1, 1.0, o[0], False, True, final_obs=o[7])]
    out += [("e0",) + t for t in acc.push(0, o[2], 0, 3.0, o[3], False, False)]
    out += [("e0",) + t for t in acc.push(0, o[3], 0, 4.0, o[0], True, False, final_obs=o[4])]
    got = [(e, int(ob[0]), a, round(r, 6), int(nx[0]), d) for e, ob, a, r, nx, d in out]
    assert got == [
        ("e1", 5, 1, 1.5, 7, 0.25),  # truncated: bootstrap from final obs with gamma^2
        ("e1", 6, 1, 1.0, 7, 0.5),
        ("e0", 0, 0, 2.75, 3, 0.125),  # full 3-step window
        ("e0", 1, 0, 4.5, 4, 0.0),  # terminal flush: no bootstrap
        ("e0", 2, 0, 5.0, 4, 0.0),
        ("e0", 3, 0, 4.0, 4, 0.0),
    ]
    assert all(len(w) == 0 for w in acc.windows)


def test_agent_observe_routes_final_obs():
    cfg = DQNConfig(n_step=1, conv_channels=[4], hidden=8, buffer_size=16, num_envs=2)
    agent = DQNAgent(cfg, (1, 1, 1), 4, "cpu", total_steps=100)
    obs = np.array([[[[1]]], [[[2]]]], dtype=np.uint8)
    nxt = np.array([[[[3]]], [[[4]]]], dtype=np.uint8)
    infos = [{"final_obs": np.array([[[9]]], dtype=np.uint8)}, {}]
    agent.observe(obs, np.array([1, 2]), np.array([1.0, 0.0]), nxt, np.array([True, False]),
                  np.array([False, False]), infos)
    assert agent.buffer.size == 2
    assert agent.buffer.next_obs[0, 0, 0, 0] == 9 and agent.buffer.discounts[0] == 0.0
    assert agent.buffer.next_obs[1, 0, 0, 0] == 4 and np.isclose(agent.buffer.discounts[1], 0.99)


def test_update_schedule_independent_of_num_envs():
    for n_envs in (1, 4, 8):
        cfg = DQNConfig(conv_channels=[4], hidden=8, buffer_size=100, num_envs=n_envs,
                        learning_starts=100, train_freq=4, batch_size=4)
        agent = DQNAgent(cfg, (1, 2, 2), 4, "cpu", total_steps=1000)
        for _ in range(10):
            agent.buffer.add(np.zeros((1, 2, 2)), 0, 0.0, np.zeros((1, 2, 2)), 0.9)
        steps = 0
        while steps < 400:
            steps += n_envs
            agent.grad_updates += agent.updates_due(steps)
        assert agent.grad_updates == (400 - 100) // 4 + 1


# ----------------------------------------------------------------------------- PPO
def test_gae_hand_computation():
    r = torch.tensor([[1.0], [0.0], [2.0]])
    v = torch.tensor([[0.5], [0.4], [0.3]])
    end = torch.tensor([[False], [True], [False]])
    adv, ret = compute_gae(r, v, end, torch.tensor([0.6]), gamma=0.9, lam=0.8)
    expected = torch.tensor([[0.86 + 0.9 * 0.8 * -0.4], [-0.4], [2.0 + 0.9 * 0.6 - 0.3]])
    assert torch.allclose(adv, expected, atol=1e-6)
    assert torch.allclose(ret, expected + v, atol=1e-6)


class FakeVec:
    """Two envs: env 0 terminates with reward 1, env 1 is truncated with reward 0."""

    num_envs = 2

    def __init__(self):
        self.final = rand_obs(2, seed=7)

    def step(self, actions):
        obs = rand_obs(2, seed=8)
        infos = [{"final_obs": self.final[0], "episode": {}}, {"final_obs": self.final[1], "episode": {}}]
        return obs, np.array([1.0, 0.0], np.float32), np.array([True, False]), np.array([False, True]), infos


def test_ppo_truncation_bootstraps_and_termination_does_not():
    cfg = PPOConfig(num_envs=2, num_steps=1, num_minibatches=1, conv_channels=[4], hidden=8, gamma=0.9)
    agent = PPOAgent(cfg, OBS, 4, "cpu", total_steps=100)
    vec = FakeVec()
    agent.collect(vec, rand_obs(2, seed=1))
    v_final = agent.value(vec.final)
    assert torch.isclose(agent.buf_rewards[0, 0], torch.tensor(1.0))
    assert torch.isclose(agent.buf_rewards[0, 1], 0.9 * v_final[1])
    assert agent.buf_end.all()
    stats = agent.update()
    assert np.isfinite(stats["pg_loss"]) and agent.grad_updates == cfg.update_epochs * cfg.num_minibatches


def test_per_weight_normalisation_modes():
    """Buffer-max weights shrink when one priority is ~eps; batch-max weights always peak at 1."""
    import numpy as np

    from pushbench.agents.replay import PrioritizedReplayBuffer

    rng = np.random.default_rng(0)
    out = {}
    for mode in ("buffer", "batch"):
        buf = PrioritizedReplayBuffer(64, (1, 2, 2), alpha=0.6, eps=1e-6, weight_norm=mode)
        for i in range(64):
            buf.add(np.zeros((1, 2, 2), np.uint8), 0, 0.0, np.zeros((1, 2, 2), np.uint8), 0.99)
        pr = np.full(64, 0.5)
        pr[0] = 0.0  # one transition with zero TD error -> priority eps
        buf.update_priorities(np.arange(64), pr)
        b = buf.sample(32, rng, beta=1.0)
        out[mode] = b["weights"]
    assert out["batch"].max() == pytest.approx(1.0)
    assert out["buffer"].max() < 1e-3  # the eps-priority transition dominates the normaliser
