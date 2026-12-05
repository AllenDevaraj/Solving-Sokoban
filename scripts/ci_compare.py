#!/usr/bin/env python
"""Compares three 95% intervals for test in-range success, per method (reads per-episode test records).

    .venv/bin/python scripts/ci_compare.py

* t: t-interval over the 3 seed means (the interval reported everywhere). Seeds are the unit of
  replication, but with n=3 it is wide and unbounded, so it can run below 0 (Rainbow).
* boot: percentile bootstrap that resamples seeds and puzzles together (4,000 draws, fixed RNG).
  Bounded, but with only 3 seeds it understates seed-to-seed variance.
* wilson: Wilson score interval on all 900 episodes pooled. Ignores seed variance; shown for contrast.
"""

import glob
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def main():
    rng = np.random.default_rng(0)
    for exp in ("expA_sokoban_v2", "expB_sokoban_v2"):
        runs = {}
        for d in sorted(glob.glob(str(ROOT / "results" / f"{exp}_*_s*"))):
            m = re.match(rf".*/{exp}_(.+)_s(\d+)$", d)
            f = Path(d) / "eval" / "test_best.jsonl"
            if m and f.exists():
                runs.setdefault(m.group(1), []).append([json.loads(line) for line in open(f)])
        for algo, seeds in runs.items():
            ir = [{r["puzzle_id"]: bool(r["success"]) for r in recs if r["tier"] == "in_range"} for recs in seeds]
            pids = sorted(ir[0])
            M = np.array([[s[p] for p in pids] for s in ir], float)  # seeds x puzzles
            means, n = M.mean(1), M.shape[0]
            mu = means.mean()
            h = stats.t.ppf(0.975, n - 1) * means.std(ddof=1) / math.sqrt(n)
            boot = [M[np.ix_(rng.integers(0, n, n), rng.integers(0, M.shape[1], M.shape[1]))].mean()
                    for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            k, N, z = M.sum(), M.size, 1.96
            p = k / N
            c = (p + z * z / (2 * N)) / (1 + z * z / N)
            w = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / (1 + z * z / N)
            print(f"{exp} {algo:20s} mean {100 * mu:5.1f}  t [{100 * (mu - h):5.1f}, {100 * (mu + h):5.1f}]  "
                  f"boot [{100 * lo:5.1f}, {100 * hi:5.1f}]  wilson [{100 * (c - w):5.1f}, {100 * (c + w):5.1f}]  "
                  f"seeds {np.round(100 * means, 1).tolist()}")


if __name__ == "__main__":
    main()
