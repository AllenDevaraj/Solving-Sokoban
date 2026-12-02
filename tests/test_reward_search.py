"""Reward-search plumbing that needs no LLM and no training."""

import pytest

from pushbench.data.manifest import load_split
from pushbench.reward_search.eureka import _feedback_from_summary, smoke_test
from pushbench.reward_search.llm import StubLLM, cost_of, extract_code
from pushbench.reward_search.prompts import initial_user_prompt, reflection_prompt, system_prompt
from pushbench.reward_search.sandbox import RewardCodeError

ENV_CFG = {
    "sokoban": dict(obs_hw=[10, 10], max_steps=60, train_puzzles=dict(dataset="v1", split="train")),
    "pushpush": dict(obs_hw=[10, 10], max_steps=60, train_puzzles=dict(dataset="v1", split="train")),
}


@pytest.mark.parametrize("env_name", ["sokoban", "pushpush"])
def test_system_prompt_is_stable_and_leaks_no_heldout_puzzles(env_name):
    a = system_prompt(env_name, 120, 100_000, 120)
    assert a == system_prompt(env_name, 120, 100_000, 120)  # byte-stable for caching
    assert "compute_reward" in a and "prepare" in a
    held = load_split(env_name, "v1", "val") + load_split(env_name, "v1", "test")
    for s in held[:: max(1, len(held) // 50)]:
        assert s.text.strip() not in a and s.puzzle_id not in a


def test_extract_code_prefers_block_with_entry_point():
    text = "intro\n```python\nx = 1\n```\nmore\n```python\ndef compute_reward(p, n, e, s, c):\n    return 0.0, {}\n```\n"
    assert extract_code(text).startswith("def compute_reward")
    assert extract_code("no code here") is None


def test_cost_accounting():
    u = dict(input_tokens=1_000_000, output_tokens=100_000, cache_creation_input_tokens=0, cache_read_input_tokens=2_000_000)
    assert cost_of("claude-opus-5-5", u) == pytest.approx(4.0 + 2.0 + 0.4)


def test_reflection_prompt_contains_scores_components_and_best_code():
    res = [dict(candidate_id="r0c0", val_success=0.25, train_success_curve=[0.1, 0.3], ep_len_curve=[50, 40],
                component_curves={"bonus": [1.0, 3.0]}, code="def compute_reward(...): ..."),
           dict(candidate_id="r0c1", error="syntax error: bad")]
    p = reflection_prompt(res, res[0])
    assert "0.250" in p and "'bonus'" in p and "syntax error" in p and "def compute_reward" in p
    assert initial_user_prompt()


@pytest.mark.parametrize("env_name", ["sokoban", "pushpush"])
def test_smoke_test_accepts_stub_and_rejects_runtime_errors(env_name):
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("rs", pathlib.Path(__file__).parents[1] / "scripts" / "run_reward_search.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for src in mod.STUBS[env_name]:
        out = smoke_test(src, env_name, ENV_CFG[env_name], steps=300)
        assert out["step_us"] > 0
    bad = "def compute_reward(prev, next, event, static, cache):\n    return prev['nope'], {}\n"
    with pytest.raises(RewardCodeError, match="KeyError"):
        smoke_test(bad, env_name, ENV_CFG[env_name], steps=50)


def test_stub_llm_and_feedback_mapping(tmp_path):
    llm = StubLLM(["def compute_reward(p, n, e, s, c):\n    return 0.0, {}\n"], log_path=tmp_path / "log.jsonl")
    rs = llm.sample("sys", "user", 3, tag="t")
    assert len(rs) == 3 and all(extract_code(r.text) for r in rs)
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3
    fb = _feedback_from_summary({"best_val_success": 0.5, "final_val_success": 0.4, "eval_curve": []})
    assert fb["val_success"] == 0.5
