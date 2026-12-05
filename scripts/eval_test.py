#!/usr/bin/env python
"""Experiment C: evaluates each run's frozen best-validation checkpoint on a held-out split.

    python scripts/eval_test.py expA_sokoban_v2 [--split test] [--device cpu]

For every finished run ``results/<prefix>_*_s<seed>`` with ``checkpoints/best.pt``:
rebuilds the agent from the checkpoint's own config, runs the greedy policy (primary) and the
behaviour policy (secondary; same seed/epsilon as the training-time eval) once on every puzzle of
the split, and writes
    <run>/eval/<split>_best.jsonl, <run>/eval/<split>_best.stochastic.jsonl   (per-episode records)
    <run>/<split>_best.json                                                   (per-tier summary)
plus an aggregate ``results/<prefix>_<split>_best.csv``. Checkpoints were chosen on validation
only; this script never feeds anything back into training or selection. Runs already evaluated
are skipped unless --force. Runs on CPU by default so it can share the machine with training.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.agents.dqn import DQNAgent, DQNConfig  # noqa: E402
from pushbench.agents.ppo import PPOAgent, PPOConfig  # noqa: E402
from pushbench.data.manifest import load_split  # noqa: E402
from pushbench.evaluation.evaluate import evaluate, summarize  # noqa: E402


def load_agent(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    acfg = dict(cfg["algo"])
    if acfg.get("type", "dqn") == "dqn":
        if acfg.get("distributional"):
            lo, hi = cfg["env"].get("value_range", [-10.0, 10.0])
            acfg["v_min"] = lo if acfg.get("v_min") is None else acfg["v_min"]
            acfg["v_max"] = hi if acfg.get("v_max") is None else acfg["v_max"]
        acfg["buffer_size"] = 1  # no replay needed for evaluation
        Agent, algo_cfg = DQNAgent, DQNConfig.from_dict(acfg)
    else:
        Agent, algo_cfg = PPOAgent, PPOConfig.from_dict(acfg)
    obs_shape = (4, *cfg["env"]["obs_hw"])
    agent = Agent(algo_cfg, obs_shape, 4, device, int(cfg["train"]["total_steps"]), seed=0)
    agent.load_state_dict(ck["agent"])
    return agent, cfg, int(ck["env_steps"]), ck.get("eval", {})


def by_tier(records, puzzles):
    tier = {p.puzzle_id: p.tier for p in puzzles}
    out = {}
    for t in dict.fromkeys(tier.values()):
        rs = [r for r in records if tier[r["puzzle_id"]] == t]
        out[t] = {"n": len(rs), "success_rate": sum(bool(r["success"]) for r in rs) / len(rs)}
    out["ALL"] = {"n": len(records), "success_rate": sum(bool(r["success"]) for r in records) / len(records)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="only these seeds (e.g. a re-tune's test seeds; selection seeds stay validation-only)")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    torch.set_num_threads(4)
    rows = []
    for d in sorted(glob.glob(str(ROOT / "results" / f"{a.prefix}_*_s*"))):
        m = re.match(rf".*/{re.escape(a.prefix)}_(.+)_s(\d+)$", d)
        run = Path(d)
        ck = run / "checkpoints" / "best.pt"
        if not m or not (run / "summary.json").exists() or not ck.exists():
            continue
        if a.seeds is not None and int(m.group(2)) not in a.seeds:
            continue
        out_json = run / f"{a.split}_best.json"
        if out_json.exists() and not a.force:
            res = json.loads(out_json.read_text())
        else:
            t0 = time.perf_counter()
            agent, cfg, step, val = load_agent(ck, device)
            env, ecfg = cfg["env"]["name"], cfg["eval"]
            puzzles = load_split(env, cfg["env"]["eval_puzzles"]["dataset"], a.split)
            kw = dict(obs_hw=tuple(cfg["env"]["obs_hw"]), action_limit=int(ecfg["action_limit"]),
                      batch=int(ecfg["batch"]), env_kwargs=cfg["env"].get("env_kwargs") or {})
            g = evaluate(agent.policy_fn(), env, puzzles, **kw)
            s = evaluate(agent.stochastic_policy_fn(seed=int(ecfg.get("stochastic_seed", 12345)),
                                                    epsilon=float(ecfg.get("epsilon", 0.05))), env, puzzles, **kw)
            (run / "eval").mkdir(exist_ok=True)
            for tag, r in (("", g), (".stochastic", s)):
                with open(run / "eval" / f"{a.split}_best{tag}.jsonl", "w") as f:
                    for rec in r["records"]:
                        f.write(json.dumps(rec) + "\n")
            res = {"run": run.name, "algo": m.group(1), "seed": int(m.group(2)), "split": a.split,
                   "checkpoint_step": step, "val_success": val.get("success_rate"),
                   "greedy": by_tier(g["records"], puzzles), "stochastic": by_tier(s["records"], puzzles),
                   "greedy_summary": summarize(g["records"]), "seconds": time.perf_counter() - t0}
            out_json.write_text(json.dumps(res, indent=1))
            print(f"{run.name}: val {res['val_success']:.3f} -> {a.split} {res['greedy']['ALL']['success_rate']:.3f} "
                  f"({res['seconds']:.0f}s)", flush=True)
        row = {"algo": res["algo"], "seed": res["seed"], "checkpoint_step": res["checkpoint_step"],
               "val": res["val_success"]}
        for mode in ("greedy", "stochastic"):
            for t, v in res[mode].items():
                row[f"{mode}:{t}"] = v["success_rate"]
        rows.append(row)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        out = ROOT / "results" / f"{a.prefix}_{a.split}_best.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out} ({len(rows)} runs)")
    else:
        print("no finished runs with best.pt")


if __name__ == "__main__":
    main()
