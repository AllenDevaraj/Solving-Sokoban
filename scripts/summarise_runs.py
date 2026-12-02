#!/usr/bin/env python
"""Aggregate runs of one experiment into a per-algorithm table (all seeds, failures included).

    python scripts/summarise_runs.py pilot_sokoban_v1 [--md results/pilot_sokoban_v1.md]

Reads results/<experiment>_<algo>_s<seed>/summary.json (or failure.json). Reports, per
algorithm: seeds finished/failed, final and best validation success (mean, std, per seed),
area under the validation curve (normalised by budget), transitions/s and wall-clock.
Writes a CSV with one row per run next to the markdown table.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def auc(curve):
    if len(curve) < 2:
        return float("nan")
    x = np.array([c["env_steps"] for c in curve], float)
    y = np.array([c["success_rate"] for c in curve], float)
    return float(np.trapezoid(y, x) / (x[-1] - x[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--results", default="results")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    rows = []
    pat = re.compile(rf"^{re.escape(a.experiment)}_(.+)_s(\d+)$")
    for d in sorted((ROOT / a.results).iterdir()):
        m = pat.match(d.name)
        if not m or not d.is_dir():
            continue
        algo, seed = m.group(1), int(m.group(2))
        s = None
        for fn in ("summary.json", "failure.json"):
            if (d / fn).exists():
                s = json.loads((d / fn).read_text())
                break
        if s is None:
            rows.append(dict(algo=algo, seed=seed, status="running_or_missing"))
            continue
        rows.append(dict(algo=algo, seed=seed, status=s.get("status", "?"), final=s.get("final_val_success"),
                         best=s.get("best_val_success"), auc=auc(s.get("eval_curve") or []),
                         sps=s.get("sps"), wall_s=s.get("wall_time"), env_steps=s.get("env_steps"),
                         grad_updates=s.get("grad_updates"), train_success=s.get("train_success_rate"),
                         error=(s.get("error") or "")[:200]))
    by = defaultdict(list)
    for r in rows:
        by[r["algo"]].append(r)
    lines = [f"## {a.experiment}", "",
             "| algorithm | done/failed | final val success (mean ± sd) | per seed | best | AUC | train succ | trans/s |",
             "|---|---|---|---|---|---|---|---|"]
    for algo, rs in sorted(by.items(), key=lambda kv: -np.nanmean([r.get("final") or 0 for r in kv[1]])):
        ok = [r for r in rs if r["status"] == "completed"]
        bad = [r for r in rs if r["status"] not in ("completed", "running_or_missing")]
        f = np.array([r["final"] for r in ok], float)
        lines.append(f"| {algo} | {len(ok)}/{len(bad)} | {np.mean(f):.3f} ± {np.std(f):.3f} | "
                     + ", ".join(f"{x:.3f}" for x in f) + f" | {np.mean([r['best'] for r in ok]):.3f} | "
                     f"{np.mean([r['auc'] for r in ok]):.3f} | {np.mean([r['train_success'] or 0 for r in ok]):.3f} | "
                     f"{np.mean([r['sps'] or 0 for r in ok]):.0f} |" if ok else f"| {algo} | 0/{len(bad)} | - | - | - | - | - | - |")
    md = "\n".join(lines) + "\n"
    print(md)
    out = Path(a.md) if a.md else ROOT / a.results / f"{a.experiment}_summary.md"
    out.write_text(md)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
