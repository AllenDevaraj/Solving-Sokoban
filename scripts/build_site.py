#!/usr/bin/env python
"""Builds the project page (docs/site/index.html) from current results.

    python scripts/build_site.py

Collects replays (A* plans, agent eval episodes), tier statistics, the A*
baselines, pilot/experiment summaries and failure analyses into one JSON blob
and injects it into docs/site/template.html. Re-run after new results, then
republish the artifact.
"""

from __future__ import annotations

import collections
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.data.manifest import load_split  # noqa: E402
from pushbench.environments import make_env  # noqa: E402
from pushbench.solvers.search import astar  # noqa: E402

SITE = ROOT / "docs" / "site"


def plan(env_name, spec):
    env = make_env(env_name, [spec], obs_hw=(10, 10), max_steps=10**6)
    env.reset()
    return astar(env, max_expansions=500_000).plan


def tiers(env, ds, base):
    S = load_split(env, ds, "test")
    bl = json.load(open(base))["summary"]
    out = []
    for t in dict.fromkeys(s.tier for s in S):
        ss = [s for s in S if s.tier == t]
        L = [s.meta["opt_len"] for s in ss if s.meta["opt_len"]]
        out.append(dict(tier=t, n=len(ss), boxes=sorted({s.meta["n_boxes"] for s in ss}),
                        size=max(max(s.meta["size"]) for s in ss), opt_med=float(np.median(L)),
                        opt_max=int(max(L)), astar=bl[t]["success_rate"]))
    return out


def experiment_table(prefix):
    rows = collections.defaultdict(list)
    for d in sorted(glob.glob(str(ROOT / "results" / f"{prefix}_*_s*"))):
        m = re.match(rf".*/{re.escape(prefix)}_(.+)_s(\d+)$", d)
        if not m or "_rt" in m.group(1):  # re-tune variants are reported separately
            continue
        f = Path(d) / "summary.json"
        if not f.exists():
            f = Path(d) / "failure.json"
        if not f.exists():
            rows[m.group(1)].append(dict(seed=int(m.group(2)), status="running"))
            continue
        s = json.loads(f.read_text())
        rows[m.group(1)].append(dict(seed=int(m.group(2)), status=s.get("status"), final=s.get("final_val_success"),
                                     best=s.get("best_val_success"), train=s.get("train_success_rate"), sps=s.get("sps"),
                                     steps=s.get("env_steps"), best_step=s.get("best_val_step"),
                                     level=s.get("curriculum_final_level"), wall=s.get("wall_time")))
    return [dict(algo=a, runs=sorted(r, key=lambda x: x["seed"])) for a, r in rows.items()]


def test_table(prefix, split="test"):
    """Per method: per-tier greedy test success (mean over seeds), in-range by box count, 95% t-interval."""
    spec = {p.puzzle_id: p for p in load_split("sokoban", "v2", split)}
    runs = collections.defaultdict(list)
    for d in sorted(glob.glob(str(ROOT / "results" / f"{prefix}_*_s*"))):
        m = re.match(rf".*/{re.escape(prefix)}_(.+)_s(\d+)$", d)
        f = Path(d) / f"{split}_best.json"
        if m and "_rt" not in m.group(1) and f.exists():
            runs[m.group(1)].append((json.loads(f.read_text()), Path(d) / "eval" / f"{split}_best.jsonl"))
    out = []
    tval = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    for algo, rs in runs.items():
        tiers_ = {t: float(np.mean([r["greedy"][t]["success_rate"] for r, _ in rs])) for t in rs[0][0]["greedy"]}
        ir = [r["greedy"]["in_range"]["success_rate"] for r, _ in rs]
        half = tval.get(len(ir), 0.0) * float(np.std(ir, ddof=1)) / np.sqrt(len(ir)) if len(ir) > 1 else None
        boxes = collections.defaultdict(list)
        for _, f in rs:
            for rec in map(json.loads, open(f)):
                p = spec[rec["puzzle_id"]]
                if p.tier == "in_range":
                    boxes[p.meta["n_boxes"]].append(bool(rec["success"]))
        out.append(dict(algo=algo, seeds=len(rs), tiers=tiers_, in_range_ci=half, seed_in_range=ir,
                        stoch_in_range=float(np.mean([r["stochastic"]["in_range"]["success_rate"] for r, _ in rs])),
                        boxes={str(k): float(np.mean(v)) for k, v in sorted(boxes.items())}))
    return out


def final_replays(data, te):
    """Same 3-box test puzzle played by A*, PPO (solves it) and Double DQN (loops); plus a PPO deadlock."""
    def load(run):
        d = ROOT / "results" / run / "eval"
        recs = {r["puzzle_id"]: r for r in map(json.loads, open(d / "test_best.jsonl"))}
        ana = {a["puzzle_id"]: a for a in map(json.loads, open(d / "test_best.analysis.jsonl"))}
        return recs, ana
    pr, pa = load("expA_sokoban_v2_ppo_tuned_s0")
    dr, da = load("expA_sokoban_v2_double_dqn_s0")
    spec = {p.puzzle_id: p for p in te}
    cand = [p for p in te if p.tier == "in_range" and p.meta["n_boxes"] == 3 and pr[p.puzzle_id]["success"]
            and da[p.puzzle_id]["outcome"] == "timeout_solvable" and 12 <= p.meta["opt_len"] <= 22]
    cand.sort(key=lambda p: (len(pr[p.puzzle_id]["actions"]) / p.meta["opt_len"], -p.meta["opt_len"]))
    if not cand:
        return
    c = cand[0]
    data["replays"]["sok"] = dict(text=c.text, actions=plan("sokoban", c), game="sokoban", id=c.puzzle_id)
    data["replays"]["ppo"] = dict(text=c.text, actions=pr[c.puzzle_id]["actions"], game="sokoban", id=c.puzzle_id)
    data["replays"]["loop"] = dict(text=c.text, actions=dr[c.puzzle_id]["actions"], game="sokoban", id=c.puzzle_id,
                                   analysis=da[c.puzzle_id])
    dead = [p for p in te if p.tier == "in_range" and pa[p.puzzle_id]["outcome"] == "deadlock" and p.meta["n_boxes"] >= 2
            and 3 <= pa[p.puzzle_id]["fatal_step"] <= 25]
    dead.sort(key=lambda p: -p.meta["n_boxes"])
    if dead:
        d = dead[0]
        data["replays"]["dead"] = dict(text=d.text, actions=pr[d.puzzle_id]["actions"], game="sokoban", id=d.puzzle_id,
                                       analysis=pa[d.puzzle_id])


def main():
    data = {"updated": time.strftime("%Y-%m-%d %H:%M")}
    te = load_split("sokoban", "v2", "test")
    c = next(s for s in te if s.tier == "in_range" and s.meta["n_boxes"] == 3 and 14 <= s.meta["opt_len"] <= 18)
    h = next(s for s in te if s.tier == "boxoban_hard" and s.meta["opt_len"] and 40 <= s.meta["opt_len"] <= 60)
    data["replays"] = {
        "sok": dict(text=c.text, actions=plan("sokoban", c), game="sokoban", id=c.puzzle_id),
        "hard": dict(text=h.text, actions=plan("sokoban", h), game="sokoban", id=h.puzzle_id),
    }
    # agent episodes: pilot DQN seed 0, final eval, with failure analysis
    ev = ROOT / "results/pilot_sokoban_v1_dqn_s0/eval/step_000100000"
    val = {p.puzzle_id: p for p in load_split("sokoban", "v1", "val")}
    recs = [json.loads(l) for l in open(f"{ev}.jsonl")]
    ana = {a["puzzle_id"]: a for a in map(json.loads, open(f"{ev}.analysis.jsonl"))}
    loop = next(r for r in recs if ana[r["puzzle_id"]]["outcome"] == "timeout_solvable" and val[r["puzzle_id"]].meta["n_boxes"] == 2)
    dead = next(r for r in recs if ana[r["puzzle_id"]]["outcome"] == "deadlock")
    for k, r in (("loop", loop), ("dead", dead)):
        data["replays"][k] = dict(text=val[r["puzzle_id"]].text, actions=r["actions"], game="sokoban", id=r["puzzle_id"],
                                  analysis=ana[r["puzzle_id"]])
    data["failures_dqn_s0"] = json.load(open(f"{ev}.analysis.json"))["ALL"]
    data["tiers"] = {"sokoban": tiers("sokoban", "v2", ROOT / "results/baselines/sokoban_v2_test_pushastar50000.json")}
    data["pilot_sokoban"] = experiment_table("pilot_sokoban_v1")
    data["pilot_pushpush"] = experiment_table("pilot_pushpush_v1")
    data["diag"] = experiment_table("diag_sokoban_1box")
    data["expA"] = experiment_table("expA_sokoban_v2")
    data["expC"] = test_table("expA_sokoban_v2")
    data["expB"] = experiment_table("expB_sokoban_v2")
    data["expBtest"] = test_table("expB_sokoban_v2")

    def curve(run, name, color):
        f = ROOT / "results" / run / "metrics.jsonl"
        if not f.exists():
            return None
        ev = [r for r in map(json.loads, open(f)) if r.get("type") == "eval"]
        return dict(name=name, color=color, steps=[r["env_steps"] for r in ev], greedy=[r["success_rate"] for r in ev],
                    stoch=[r.get("success_rate_stochastic") for r in ev])

    data["curves_1box"] = [c for c in (
        curve("diag_sokoban_1box_double_dqn_s0", "Double DQN", "var(--player)"),
        curve("diag_sokoban_1box_ppo_lr1e-3_ep8mb8_clip02_ent001_s0", "PPO tuned", "var(--ok)"),
        curve("diag_sokoban_1box_ppo_s0", "PPO default", "var(--bad)")) if c]
    def mean_curve(prefix, name, color):
        runs = []
        for d in sorted(glob.glob(str(ROOT / "results" / f"{prefix}_s*"))):
            f = Path(d) / "metrics.jsonl"
            if f.exists():
                ev = [r for r in map(json.loads, open(f)) if r.get("type") == "eval"]
                if ev:
                    runs.append(ev)
        if not runs:
            return None
        n = min(len(r) for r in runs)
        avg = lambda k: [float(np.mean([r[i].get(k) or 0.0 for r in runs])) for i in range(n)]
        return dict(name=name, color=color, seeds=len(runs), steps=[runs[0][i]["env_steps"] for i in range(n)],
                    greedy=avg("success_rate"), stoch=avg("success_rate_stochastic"))

    variants = (("base", "current", "var(--mute)"), ("d4cur", "curric.+rot.", "var(--ok)"), ("step", "step 0.1", "var(--bad)"),
                ("cur", "curriculum", "var(--player)"), ("d4", "rotations", "var(--crate)"))
    data["recipe"] = {algo: [c for c in (mean_curve(f"recipe_screen_sokoban_v2_{algo}_{v}", n, col) for v, n, col in variants) if c]
                      for algo in ("ppo_tuned", "double_dqn")}
    data["curves_probe"] = [c for c in (
        curve("probe_sokoban_v2_double_dqn_s0", "Double DQN", "var(--player)"),
        curve("probe_sokoban_v2_ppo_tuned_s0", "PPO tuned", "var(--ok)")) if c]
    per = {}
    for tag in ("double_dqn_per_buffer", "double_dqn_per_batch", "double_dqn"):
        f = ROOT / "results" / f"diag_per_weights_{tag}_s0" / "metrics.jsonl"
        if f.exists():
            tr = [r for r in map(json.loads, open(f)) if r.get("type") == "train" and r.get("grad_norm") is not None]
            if tr:
                per[tag] = dict(grad_norm=float(np.median([r["grad_norm"] for r in tr[-4:]])),
                                w=float(np.median([r.get("is_weight_mean") or 1.0 for r in tr[-4:]])),
                                loss=float(np.median([r["loss"] for r in tr[-4:]])))
    data["per_diag"] = per
    data["counts"] = {"sokoban": {s: len(load_split("sokoban", "v2", s)) for s in ("train", "val", "test")}}
    final_replays(data, te)
    data["curves_expA"] = [c for c in (mean_curve(f"expA_sokoban_v2_{a}", n, col) for a, n, col in (
        ("ppo_tuned", "PPO", "var(--ok)"), ("dqn", "DQN", "var(--c2)"), ("double_dqn", "Double DQN", "var(--player)"),
        ("dueling_double_dqn", "Dueling", "var(--c3)"), ("double_dqn_per", "Double+PER", "var(--c4)"),
        ("double_dueling_per", "Dbl+Duel+PER", "var(--c5)"), ("rainbow", "Rainbow", "var(--bad)"))) if c]
    for c in data["curves_expA"]:
        c["stoch"] = []
    data["curves_expB"] = {a: [c for c in (mean_curve(f"expA_sokoban_v2_{a}", "shaped", "var(--crate)"),
                                           mean_curve(f"expB_sokoban_v2_{a}", "sparse", "var(--player)")) if c]
                           for a in ("double_dqn", "ppo_tuned")}
    for v in data["curves_expB"].values():
        for c in v:
            c["stoch"] = []
    fail = {}
    for key, run in (("ppo_hand", "expA_sokoban_v2_ppo_tuned_s0"), ("ddqn_hand", "expA_sokoban_v2_double_dqn_s0"),
                     ("ddqn_sparse", "expB_sokoban_v2_double_dqn_s0"), ("ppo_sparse", "expB_sokoban_v2_ppo_tuned_s0")):
        f = ROOT / "results" / run / "eval" / "test_best.analysis.json"
        if f.exists():
            fail[key] = json.load(open(f))["in_range"]
    data["fail_final"] = fail
    tpl = (SITE / "template.html").read_text()
    out = tpl.replace("/*__DATA__*/{}", json.dumps(data, separators=(",", ":")))
    (SITE / "index.html").write_text(out)
    print(f"wrote {SITE / 'index.html'} ({len(out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
