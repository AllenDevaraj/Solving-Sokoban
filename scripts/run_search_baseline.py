#!/usr/bin/env python
"""Search reference baseline on a split, with a fixed node-expansion budget.

Default solver: push-level A* (pushbench/solvers/push_solver.py). ``--solver move``
runs the original move-level A*, kept for the record.

    python scripts/run_search_baseline.py --env sokoban --split test --budget 50000

Search uses the transition model at inference time, so it is reported
separately from RL. A budget-out is reported as unresolved, not unsolvable.
Writes results/baselines/<env>_<split>_astar<budget>[_w<weight>].jsonl and a
per-tier summary (.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.data.manifest import load_split  # noqa: E402
from pushbench.environments import make_env  # noqa: E402
from pushbench.solvers.push_solver import solve_env  # noqa: E402
from pushbench.solvers.search import astar  # noqa: E402

OBS = {"sokoban": (10, 10), "pushpush": (10, 10)}


def _run(job):
    env_name, spec, budget, weight, action_limit, solver = job
    env = make_env(env_name, [spec], obs_hw=OBS[env_name], max_steps=action_limit)
    env.reset()
    fn = solve_env if solver == "push" else astar
    r = fn(env, max_expansions=budget, weight=weight).as_dict()
    success = r["status"] == "solved" and r["length"] <= action_limit
    return dict(puzzle_id=spec.puzzle_id, tier=spec.tier, success=success, opt_len=spec.meta.get("opt_len"), **r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=["sokoban", "pushpush"])
    ap.add_argument("--dataset", default="v1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget", type=int, default=50_000)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--action-limit", type=int, default=120)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--solver", choices=["push", "move"], default="push",
                    help="push: push-level A* (Hungarian bound, deadlock pruning); move: naive move-level A*")
    a = ap.parse_args()
    specs = load_split(a.env, a.dataset, a.split)
    with Pool(a.workers) as pool:
        rows = pool.map(_run, [(a.env, s, a.budget, a.weight, a.action_limit, a.solver) for s in specs], chunksize=4)
    out = ROOT / "results" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.env}_{a.dataset}_{a.split}_{'push' if a.solver == 'push' else ''}astar{a.budget}" + (f"_w{a.weight:g}" if a.weight != 1 else "")
    with open(out / f"{stem}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by = defaultdict(list)
    for r in rows:
        by[r["tier"]].append(r)
        by["ALL"].append(r)
    summary = {}
    for tier, rs in by.items():
        solved = [r for r in rs if r["success"]]
        ratio = [r["length"] / r["opt_len"] for r in solved if r.get("opt_len")]
        summary[tier] = dict(n=len(rs), success_rate=len(solved) / len(rs),
                             unresolved=sum(r["status"] == "budget" for r in rs),
                             mean_len_ratio_to_opt=float(np.mean(ratio)) if ratio else None,
                             median_seconds=float(np.median([r["seconds"] for r in rs])),
                             median_expanded=float(np.median([r["expanded"] for r in rs])))
    (out / f"{stem}.json").write_text(json.dumps(dict(args=vars(a), summary=summary), indent=2) + "\n")
    for tier, s in summary.items():
        print(f"{a.env:9s} {tier:20s} n={s['n']:4d} success={s['success_rate']:.3f} unresolved={s['unresolved']:3d} "
              f"len/opt={s['mean_len_ratio_to_opt']} med_s={s['median_seconds']:.3f}")


if __name__ == "__main__":
    main()
