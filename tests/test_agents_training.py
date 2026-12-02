"""Trainer-level tests: checkpoint round trip, resume, evaluation isolation, and the
end-to-end learning check on a tiny Sokoban corridor."""

import json
import os

import numpy as np
import pytest
import torch

from agents_helpers import CORRIDOR, ONE_PUSH, TWO_STAGE, inline_config, specs
from pushbench.agents.dqn import DQNAgent, DQNConfig
from pushbench.evaluation.evaluate import evaluate, random_policy
from pushbench.training.train import Trainer, build_config

SMALL = {"conv_channels": [16, 16], "hidden": 64}


def _records(run_dir, kind):
    with open(run_dir / "metrics.jsonl") as f:
        return [r for r in map(json.loads, f) if r["type"] == kind]


@pytest.mark.parametrize("algo", ["rainbow", "double_dueling_per", "ppo"])
def test_checkpoint_roundtrip_identical_outputs(tmp_path, algo):
    algo_over = dict(SMALL, learning_starts=200, num_envs=4) if algo != "ppo" else dict(SMALL, num_envs=4, num_steps=32)
    cfg = build_config(inline_config(tmp_path, algo, 1024, algo=algo_over))
    tr = Trainer(cfg, use_tb=False)
    tr.train()
    ck = torch.load(tr.ckpt_dir / "final.pt", weights_only=False)
    fresh = Trainer(build_config(dict(cfg, run_name=cfg["run_name"] + "_b")), use_tb=False)
    fresh.agent.load_state_dict(ck["agent"])
    obs = np.random.default_rng(0).integers(0, 2, size=(32, 4, 5, 7), dtype=np.uint8)
    assert np.array_equal(tr.agent.greedy(obs), fresh.agent.greedy(obs))
    net_a = tr.agent.online if algo != "ppo" else tr.agent.net
    net_b = fresh.agent.online if algo != "ppo" else fresh.agent.net
    net_a.eval(), net_b.eval()
    with torch.no_grad():
        x = torch.as_tensor(obs)
        out_a, out_b = net_a(x), net_b(x)
    out_a = out_a[0] if isinstance(out_a, tuple) else out_a
    out_b = out_b[0] if isinstance(out_b, tuple) else out_b
    assert torch.equal(out_a, out_b)
    assert fresh.agent.grad_updates == tr.agent.grad_updates


@pytest.mark.parametrize("save_replay", [False, True])
def test_resume_continues_counters(tmp_path, save_replay):
    cfg = build_config(inline_config(
        tmp_path, "double_dqn", 2000, algo=dict(SMALL, learning_starts=400, num_envs=8, target_update=100),
        train={"save_replay": save_replay}, checkpoint={"every": 1000}))
    first = Trainer(cfg, use_tb=False)
    r1 = first.train()
    assert r1["env_steps"] == 2000
    upd1 = r1["grad_updates"]
    cfg2 = dict(cfg, train=dict(cfg["train"], total_steps=3000))
    second = Trainer(cfg2, resume=True, use_tb=False)
    assert second.env_steps == 2000 and second.agent.grad_updates == upd1
    assert len(second.agent.buffer) == (first.agent.buffer.size if save_replay else 0)
    r2 = second.train()
    assert r2["env_steps"] == 3000 and r2["episodes"] > r1["episodes"]
    assert r2["grad_updates"] > upd1
    if save_replay:
        # exact schedule: identical to an uninterrupted run's update count
        assert r2["grad_updates"] == (3000 - 400) // 4 + 1
    else:
        # refill pause of learning_starts transitions, then no catch-up burst
        assert r2["grad_updates"] <= upd1 + (3000 - 2000 - 400) // 4 + 2
    resume = _records(first.run_dir, "resume")
    assert len(resume) == 1 and resume[0]["replay_restored"] == save_replay


def test_evaluation_is_isolated_and_covers_every_puzzle():
    cfg = DQNConfig(noisy=True, conv_channels=[8], hidden=16, buffer_size=100, num_envs=2)
    agent = DQNAgent(cfg, (4, 5, 7), 4, "cpu", total_steps=1000)
    before = {k: v.clone() for k, v in agent.online.state_dict().items()}
    puzzles = specs(CORRIDOR, ONE_PUSH, TWO_STAGE, ONE_PUSH, tier="smoke")
    res1 = evaluate(agent.greedy, "sokoban", puzzles, (5, 7), action_limit=20, batch=3)
    res2 = evaluate(agent.greedy, "sokoban", puzzles, (5, 7), action_limit=20, batch=2)
    assert [r["puzzle_id"] for r in res1["records"]] == ["p0", "p1", "p2", "p3"]
    assert res1["records"] == res2["records"]  # deterministic and batch-size independent
    assert agent.online.training and len(agent.buffer) == 0 and agent.grad_updates == 0
    assert all(torch.equal(before[k], v) for k, v in agent.online.state_dict().items())
    for r in res1["records"]:
        assert r["success"] or r["steps"] == 20
        assert len(r["actions"]) == r["steps"]


def test_random_baseline_and_solution_replay():
    puzzles = specs(CORRIDOR, ONE_PUSH)
    res = evaluate(random_policy(seed=0), "sokoban", puzzles, (5, 7), action_limit=200)
    assert 0.0 <= res["summary"]["success_rate"] <= 1.0
    # a scripted optimal policy solves the corridor in 4 moves
    plan = iter([1, 3, 3, 3])
    res = evaluate(lambda o: np.array([next(plan)]), "sokoban", puzzles[:1], (5, 7), action_limit=10)
    assert res["records"][0] == {"puzzle_id": "p0", "tier": "", "success": True, "steps": 4, "pushes": 2,
                                 "actions": "DRRR"}


@pytest.mark.slow
@pytest.mark.parametrize("algo,over", [
    ("double_dqn", dict(SMALL, learning_starts=1000, target_update=250, eps_fraction=0.3, num_envs=4, lr=5e-4)),
    ("ppo", dict(SMALL, num_envs=8, num_steps=64, lr=1e-3, num_minibatches=4)),
])
def test_end_to_end_solves_tiny_corridor(tmp_path, algo, over):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cfg = build_config(inline_config(tmp_path, algo, 30_000, puzzles=(CORRIDOR,), algo=over,
                                     eval={"every": 10_000}))
    result = Trainer(cfg, use_tb=False).train()
    assert result["final_eval"]["success_rate"] == 1.0
    assert result["final_eval"]["mean_steps_success"] <= 6  # optimal is 4


def test_reward_components_logged_per_episode_and_eval(tmp_path):
    from pushbench.training.train import run_training

    cfg = inline_config(tmp_path, "double_dqn", 2000, puzzles=(ONE_PUSH, CORRIDOR),
                        algo=dict(SMALL, learning_starts=300, num_envs=4), eval={"every": 1000})
    cfg["env"]["max_steps"] = 10
    run_dir = tmp_path / "api_run"
    out = run_training(cfg, run_dir, use_tb=False)
    assert out["run_dir"] == str(run_dir) and (run_dir / "summary.json").exists()
    for k in ("final_val_success", "best_val_success", "best_val_step", "env_steps", "grad_updates", "wall_time"):
        assert k in out
    assert out["best_val_success"] >= out["final_val_success"] - 1e-12
    assert (run_dir / "checkpoints" / "best.pt").exists()
    with open(run_dir / "metrics.jsonl") as f:
        recs = [json.loads(l) for l in f]
    eps = [r for r in recs if r["type"] == "train_episode"]
    assert eps and len(eps) == out["episodes"]
    for e in eps:  # sparse reward: the episode sum of the "success" component equals the return
        assert e["components"]["success"] == pytest.approx(e["return"])
        assert e["components"]["success"] == float(e["success"])
    evals = [r for r in recs if r["type"] == "eval"]
    assert [r["env_steps"] for r in evals] == [0, 1000, 2000]
    later = evals[1:]
    assert sum(r["train_episodes_since_eval"] for r in later) == len(eps)
    first = [e for e in eps if e["env_steps"] <= 1000]
    assert later[0]["train_components_mean"]["success"] == pytest.approx(
        sum(e["components"]["success"] for e in first) / len(first))


def test_failed_runs_still_write_summary(tmp_path, monkeypatch):
    from pushbench.training import train as train_mod

    cfg = inline_config(tmp_path, "double_dqn", 2000, algo=dict(SMALL, learning_starts=300, num_envs=4),
                        eval={"every": 1000})
    calls = {"n": 0}
    real = DQNAgent.train_step

    def boom(self, env_steps):
        calls["n"] += 1
        if calls["n"] > 5:
            raise RuntimeError("simulated divergence")
        return real(self, env_steps)

    monkeypatch.setattr(DQNAgent, "train_step", boom)
    run_dir = tmp_path / "crash"
    with pytest.raises(RuntimeError):
        train_mod.run_training(cfg, run_dir, use_tb=False)
    for name in ("failure.json", "summary.json"):
        rec = json.loads((run_dir / name).read_text())
        assert rec["status"] == "failed" and "simulated divergence" in rec["error"]
        assert rec["env_steps"] > 0 and rec["grad_updates"] == 5 and rec["config"]["algo_preset"] == "double_dqn"
    assert any(json.loads(l)["type"] == "failed" for l in open(run_dir / "metrics.jsonl"))

    # a setup failure (missing dataset) is recorded as well
    bad = inline_config(tmp_path, "ppo", 1000)
    bad["env"]["train_puzzles"] = {"dataset": "does_not_exist", "split": "train"}
    with pytest.raises(Exception):
        train_mod.run_training(bad, tmp_path / "setup_fail", use_tb=False)
    rec = json.loads((tmp_path / "setup_fail" / "failure.json").read_text())
    assert rec["status"] == "failed" and rec["env_steps"] == 0


def test_stochastic_eval_policies_do_not_touch_training_rng():
    import numpy as np
    import torch

    from pushbench.agents.dqn import DQNAgent, DQNConfig
    from pushbench.agents.ppo import PPOAgent, PPOConfig

    obs = np.zeros((5, 4, 6, 6), np.uint8)
    for agent in (DQNAgent(DQNConfig(conv_channels=[8], hidden=16), (4, 6, 6), 4, "cpu", total_steps=1000),
                  PPOAgent(PPOConfig(conv_channels=[8], hidden=16), (4, 6, 6), 4, "cpu", total_steps=1000)):
        torch.manual_seed(0)
        before_torch = torch.get_rng_state().clone()
        rng_state = getattr(agent, "rng", None) and agent.rng.bit_generator.state
        a1 = agent.stochastic_policy_fn(seed=3)(obs)
        a2 = agent.stochastic_policy_fn(seed=3)(obs)
        assert (a1 == a2).all()  # seeded and reproducible
        assert torch.equal(before_torch, torch.get_rng_state())
        if rng_state is not None:
            assert agent.rng.bit_generator.state == rng_state
