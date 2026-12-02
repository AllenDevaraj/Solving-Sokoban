#!/usr/bin/env python
"""Classify evaluation failures (deadlock vs still-solvable timeout) for one eval file.

    python scripts/analyse_failures.py results/<run>/eval/step_000100000.jsonl [--split val]

Writes <eval file>.analysis.jsonl (per episode) and .analysis.json (summary by tier).
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.data.manifest import load_split  # noqa: E402
from pushbench.evaluation.failures import analyse_episode, summarise_outcomes  # noqa: E402


def _one(job):
    env_name, spec, rec, obs_hw, budget = job
    return analyse_episode(env_name, spec, rec, obs_hw=obs_hw, budget=budget)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file")
    ap.add_argument("--budget", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    f = Path(a.eval_file)
    run_dir = f.parent.parent
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    env_name, obs_hw = cfg["env"]["name"], tuple(cfg["env"]["obs_hw"])
    recs = [json.loads(l) for l in open(f)]
    recs = [r for r in recs if "puzzle_id" in r]
    ev = cfg["env"]["eval_puzzles"]
    pool_specs = {p.puzzle_id: p for p in load_split(env_name, ev.get("dataset", "v1"), ev.get("split", "val"))}
    if not all(r["puzzle_id"] in pool_specs for r in recs):
        for split in ("train", "val", "test"):
            pool_specs.update({p.puzzle_id: p for p in load_split(env_name, ev.get("dataset", "v1"), split)})
    jobs = [(env_name, pool_specs[r["puzzle_id"]], r, obs_hw, a.budget) for r in recs]
    with Pool(a.workers) as pool:
        rows = pool.map(_one, jobs, chunksize=4)
    with open(f.with_suffix(".analysis.jsonl"), "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    summ = summarise_outcomes(rows)
    f.with_suffix(".analysis.json").write_text(json.dumps(summ, indent=2) + "\n")
    for t, d in summ.items():
        print(f"{t:20s} n={d['n']:4d} success={d['success_rate']:.3f} deadlock={d['deadlock_rate']:.3f} "
              f"timeout_solvable={d['timeout_solvable_rate']:.3f} unknown={d['unknown_rate']:.3f} "
              f"noop={d['mean_noop_frac']:.2f} revisit={d['mean_revisit_frac']:.2f} "
              f"fatal_step_med={d.get('median_fatal_step')} fatal_by_push={d.get('fatal_by_push_frac')}")


if __name__ == "__main__":
    main()
