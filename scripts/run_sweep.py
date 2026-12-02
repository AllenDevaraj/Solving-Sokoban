#!/usr/bin/env python
"""Run a grid of (algorithm x seed) training runs from one experiment config.

    python scripts/run_sweep.py --config configs/experiments/pilot_sokoban_v1.yaml \
        --algos dqn double_dqn dueling_double_dqn double_dqn_per double_dueling_per rainbow ppo \
        --seeds 0 1 2 --workers 3

Runs are subprocesses (at most --workers at once, sharing the GPU). Finished runs
(summary.json present) are skipped; interrupted runs are resumed from their last
checkpoint. Failed runs are kept and reported, never silently dropped: every
finished or failed run is appended to results/registry.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def register(name, run_dir, cmd, returncode, started, ended, sweep):
    """Appends one record per run attempt to results/registry.jsonl (successes and failures)."""
    rec = dict(run=name, run_dir=str(run_dir.relative_to(ROOT)), sweep=sweep, cmd=" ".join(cmd[1:]),
               exit_code=returncode, started=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
               ended=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ended)), duration_s=round(ended - started, 1))
    for fname in ("summary.json", "failure.json"):
        f = run_dir / fname
        if f.exists():
            try:
                rec[fname.split(".")[0]] = json.loads(f.read_text())
            except json.JSONDecodeError as e:
                rec[fname.split(".")[0]] = {"unreadable": str(e)}
    if returncode != 0 and "failure" not in rec:
        tail = (run_dir / "sweep_stdout.log").read_text()[-3000:] if (run_dir / "sweep_stdout.log").exists() else ""
        rec["failure"] = {"status": "failed", "stdout_tail": tail}
    with open(ROOT / "results" / "registry.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--algos", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="", help="suffix for run names, e.g. _lr1e-3 (for tuning variants)")
    a = ap.parse_args()
    exp = yaml.safe_load(open(a.config)).get("experiment", Path(a.config).stem)
    jobs = []
    for algo in a.algos:
        for s in a.seeds:
            name = f"{exp}_{algo}{a.tag}_s{s}"
            run_dir = ROOT / a.results / name
            if (run_dir / "summary.json").exists():
                print(f"skip {name} (done)")
                continue
            cmd = [sys.executable, "-m", "pushbench.training.train", "--config", a.config, "--algo", algo,
                   "--run-name", name, "--override", f"train.seed={s}", *a.override]
            if (run_dir / "checkpoints").exists():
                cmd.append("--resume")
            jobs.append((name, cmd, run_dir))
    running, failed, cmds = {}, [], {}
    sweep = f"{exp}@{time.strftime('%Y%m%d-%H%M%S')}"
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < a.workers:
            name, cmd, run_dir = jobs.pop(0)
            run_dir.mkdir(parents=True, exist_ok=True)
            log = open(run_dir / "sweep_stdout.log", "a")
            running[name] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), time.time())
            cmds[name] = cmd
            print(f"start {name}", flush=True)
        time.sleep(5)
        for name, (p, ts) in list(running.items()):
            if p.poll() is not None:
                status = "ok" if p.returncode == 0 else f"FAILED exit {p.returncode}"
                if p.returncode != 0:
                    failed.append(name)
                print(f"end   {name} {status} after {time.time() - ts:.0f}s", flush=True)
                register(name, ROOT / a.results / name, cmds[name], p.returncode, ts, time.time(), sweep)
                del running[name]
    print(json.dumps({"elapsed_s": round(time.time() - t0), "failed": failed}))


if __name__ == "__main__":
    main()
