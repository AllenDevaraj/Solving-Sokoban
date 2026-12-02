#!/usr/bin/env python
"""Eureka-style reward search for one environment.

    # real search (needs Anthropic credentials; spends money; logs cost per call)
    python scripts/run_reward_search.py --env sokoban --config configs/experiments/eureka_sokoban_v1.yaml

    # offline dry run with two template candidates and a tiny budget
    python scripts/run_reward_search.py --env sokoban --config configs/experiments/eureka_sokoban_v1.yaml \
        --dry-run --steps 5000 --rounds 2 --k 2

Search uses Double DQN and the validation split only. The selected reward is
frozen to pushbench/rewards/generated/<freeze-name>.py before any test-set use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.reward_search.eureka import search  # noqa: E402
from pushbench.reward_search.llm import AnthropicLLM, StubLLM  # noqa: E402

STUBS = {
    "sokoban": [
        "def compute_reward(prev, next, event, static, cache):\n"
        "    progress = float(next['boxes_on_target'] - prev['boxes_on_target'])\n"
        "    bonus = 10.0 if event['success'] else 0.0\n"
        "    return bonus + progress - 0.01, {'bonus': bonus, 'progress': progress, 'step': -0.01}\n",
        "def compute_reward(prev, next, event, static, cache):\n"
        "    bonus = 10.0 if event['success'] else 0.0\n"
        "    return bonus - 0.05, {'bonus': bonus, 'step': -0.05}\n",
    ],
    "pushpush": [
        "def compute_reward(prev, next, event, static, cache):\n"
        "    progress = float(next['boxes_on_target'] - prev['boxes_on_target'])\n"
        "    bonus = 10.0 if event['success'] else 0.0\n"
        "    return bonus + progress - 0.01, {'bonus': bonus, 'progress': progress, 'step': -0.01}\n",
        "def compute_reward(prev, next, event, static, cache):\n"
        "    bonus = 10.0 if event['success'] else 0.0\n"
        "    return bonus - 0.05, {'bonus': bonus, 'step': -0.05}\n",
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=["sokoban", "pushpush"])
    ap.add_argument("--config", required=True, help="experiment YAML (env + eval settings; algo forced to double_dqn)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--shortlist", type=int, default=2)
    ap.add_argument("--recheck-seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--freeze-name", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    base = yaml.safe_load(open(a.config))
    base["algo_preset"] = "double_dqn"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(a.out or ROOT / "results" / "reward_search" / f"{a.env}_{'dry_' if a.dry_run else ''}{stamp}")
    log = out / "llm_calls.jsonl"
    llm = StubLLM(STUBS[a.env], log_path=log) if a.dry_run else AnthropicLLM(a.model, a.effort, log_path=log)
    freeze = a.freeze_name or (None if a.dry_run else f"{a.env}_eureka_v1")
    rep = search(a.env, base, llm, out, rounds=a.rounds, k=a.k, steps=a.steps, seed=a.seed, workers=a.workers,
                 shortlist=a.shortlist, recheck_seeds=tuple(a.recheck_seeds), freeze_name=freeze)
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
