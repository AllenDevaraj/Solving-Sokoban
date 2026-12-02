#!/usr/bin/env python
"""Builds the fixed train/val/test manifests for both environments.

    python scripts/build_datasets.py --env sokoban
    python scripts/build_datasets.py --env pushpush

Everything is seeded; rerunning with the same arguments reproduces the files
byte for byte (MANIFEST.json records the SHA-256 of each split).

Sokoban  (dataset "v1", obs 10x10)
  train/val/test in_range : reverse-play rooms 7-8 x 7-8, 1-3 boxes, optimal length >= 4
  test gen_large          : reverse-play rooms 10x10, 3-4 boxes
  test boxoban_unfiltered : Boxoban unfiltered/test (10x10, 4 boxes)
  test boxoban_medium     : Boxoban medium/valid (filtered to be hard for a trained agent)
  test boxoban_hard       : Boxoban hard (v2 only; --boxoban-hard-n 50)

PushPush (dataset "v1", obs 10x10; sliding boxes, Sokoban goal)
  train/val/test in_range : reverse-play rooms 7-8 x 7-8, 1-3 boxes, optimal length >= 4
  test gen_large          : reverse-play rooms 10x10, 3-4 boxes
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.data.canonical import canonical_key  # noqa: E402
from pushbench.data.manifest import DATASETS, write_split  # noqa: E402
from pushbench.data import pushpush_gen, sokoban_gen  # noqa: E402
from pushbench.environments import make_env  # noqa: E402
from pushbench.environments.base import PuzzleSpec  # noqa: E402
from pushbench.environments.sokoban import parse_xsb  # noqa: E402
from pushbench.solvers.search import astar  # noqa: E402

RAW = DATASETS / "raw"


def length_bucket(n):
    if n is None:
        return "unknown"
    return "short" if n <= 10 else "medium" if n <= 20 else "long"


def solve_label(env_name, text, obs_hw, budget):
    env = make_env(env_name, [PuzzleSpec("x", env_name, "x", text)], obs_hw=obs_hw, max_steps=10_000)
    env.reset()
    return astar(env, max_expansions=budget).as_dict()


# ------------------------------------------------------------------ Sokoban
SOK_OBS = (10, 10)


GENERATORS = {"sokoban": sokoban_gen.generate_xsb, "pushpush": pushpush_gen.generate_xsb}


def _gen_worker(args):
    game, seed, kind = args
    rng = np.random.default_rng(seed)
    if kind == "small":
        h, w = int(rng.integers(7, 9)), int(rng.integers(7, 9))
        nb = int(rng.choice([1, 2, 3], p=[0.25, 0.4, 0.35]))
    else:  # large
        h = w = 10
        nb = int(rng.choice([3, 4]))
    x = GENERATORS[game](rng, h, w, nb, floor_frac=float(rng.uniform(0.5, 0.7)))
    if x is None:
        return {"reject": "generator"}
    lab = solve_label(game, x, SOK_OBS, budget=300_000)
    if lab["status"] != "solved":
        return {"reject": f"astar_{lab['status']}"}
    if lab["length"] < 4:
        return {"reject": "too_short"}
    return dict(seed=seed, kind=kind, text=x, h=h, w=w, n_boxes=nb, solve=lab,
                key=canonical_key(game, x))


def _sok_label_worker(args):
    pid, text = args
    return pid, solve_label("sokoban", text, SOK_OBS, budget=500_000), canonical_key("sokoban", text)


def read_boxoban(path):
    levels = []
    for f in sorted(glob.glob(str(path / "*.txt"))):
        chunk = open(f).read().split(";")[1:]
        for c in chunk:
            head, *body = c.split("\n")
            levels.append((f"{Path(f).stem}_{head.strip()}", "\n".join(body).strip("\n")))
    return levels


def build_sokoban(args):
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    small, large, rejects = generate_pool("sokoban", args.seed, args.sok_small_raw, args.sok_large_raw, args.workers)
    print(f"generated small={len(small)} large={len(large)} in {time.time() - t0:.0f}s; rejects {rejects}")

    seen = set()
    stats = {"dup_removed": 0, "rejects": rejects}

    def dedup(rows):
        out = []
        for r in rows:
            if r["key"] in seen:
                stats["dup_removed"] += 1
                continue
            seen.add(r["key"])
            out.append(r)
        return out

    # Boxoban test tiers first so generated puzzles can never shadow them.
    box_rows = {}
    with Pool(args.workers) as pool:
        for tier, sub, n in (("boxoban_unfiltered", "unfiltered/test", args.boxoban_n),
                             ("boxoban_medium", "medium/valid", args.boxoban_n)):
            levels = read_boxoban(RAW / "boxoban" / sub)
            pick = rng.choice(len(levels), size=n, replace=False)
            chosen = [levels[i] for i in sorted(pick)]
            labs = pool.map(_sok_label_worker, chosen)
            rows = [dict(pid=pid, text=t, solve=lab, key=key, src=f"boxoban/{sub}") for (pid, t), (_, lab, key) in zip(chosen, labs)]
            box_rows[tier] = dedup(rows)
        # Boxoban "hard" (added in v2). Separate RNG so every other split stays identical to v1.
        if args.boxoban_hard_n > 0:
            rng_h = np.random.default_rng(args.seed + 1000)
            levels = read_boxoban(RAW / "boxoban" / "hard")
            pick = rng_h.choice(len(levels), size=args.boxoban_hard_n, replace=False)
            chosen = [levels[i] for i in sorted(pick)]
            labs = pool.map(_sok_label_worker, chosen)
            rows = [dict(pid=pid, text=t, solve=lab, key=key, src="boxoban/hard") for (pid, t), (_, lab, key) in zip(chosen, labs)]
            box_rows["boxoban_hard"] = dedup(rows)

    small = dedup(small)
    large = dedup(large)
    order = rng.permutation(len(small))
    small = [small[i] for i in order]

    # stratified val/test: equal counts per box number
    per_box_test = args.sok_test_in // 3
    per_box_val = args.sok_val // 3
    test_in, val, train = [], [], []
    taken = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for r in small:
        t = taken[r["n_boxes"]]
        if t[0] < per_box_test:
            test_in.append(r); t[0] += 1
        elif t[1] < per_box_val:
            val.append(r); t[1] += 1
        else:
            train.append(r)
    large = large[: args.sok_test_large]

    def spec(r, split, tier, idx):
        walls, targets, player, boxes = parse_xsb(r["text"])
        meta = dict(n_boxes=len(boxes), size=list(walls.shape), opt_len=r["solve"]["length"],
                    length_bucket=length_bucket(r["solve"]["length"]), solve_status=r["solve"]["status"],
                    solve_expanded=r["solve"]["expanded"], gen_seed=r.get("seed"), key_sha=hashlib.sha1(r["key"].encode()).hexdigest()[:16])
        pid = r.get("pid") or f"sok-{split}-{idx:06d}"
        if r.get("pid"):
            pid = f"{tier}-{pid}"
        return PuzzleSpec(pid, "sokoban", r.get("src", f"generated/reverse/{r.get('kind')}"), r["text"], tier, meta)

    splits = {
        "train": [spec(r, "train", "in_range", i) for i, r in enumerate(train)],
        "val": [spec(r, "val", "in_range", i) for i, r in enumerate(val)],
        "test": [spec(r, "test", "in_range", i) for i, r in enumerate(test_in)]
        + [spec(r, "test", "gen_large", i + 100_000) for i, r in enumerate(large)]
        + [spec(r, "test", t, 0) for t in ("boxoban_unfiltered", "boxoban_medium", "boxoban_hard")
           for r in box_rows.get(t, [])],
    }
    gen_params = dict(small=dict(h="7-8", w="7-8", boxes="1:0.25,2:0.4,3:0.35", floor_frac="0.5-0.7", min_opt_len=4,
                                 raw=args.sok_small_raw), large=dict(h=10, w=10, boxes="3,4", raw=args.sok_large_raw),
                      astar_budget=dict(generated=300_000, boxoban=500_000))
    finish("sokoban", args, splits, dict(obs_hw=list(SOK_OBS), generator=gen_params, dedup=stats,
                                         sources={"boxoban": "78011d8c86ad423bfb2e1005012393b4c3c24409"},
                                         boxoban_hard_n=args.boxoban_hard_n))


# ------------------------------------------------------------------ shared
def generate_pool(game, seed, n_small, n_large, workers):
    """Runs the generator + A* labelling; returns kept rows and rejection counts (logged)."""
    from collections import Counter

    seeds_small = [(game, seed * 10_000_000 + i, "small") for i in range(n_small)]
    seeds_large = [(game, seed * 10_000_000 + 5_000_000 + i, "large") for i in range(n_large)]
    rejects = Counter()
    with Pool(workers) as pool:
        small = list(pool.imap(_gen_worker, seeds_small, chunksize=64))
        large = list(pool.imap(_gen_worker, seeds_large, chunksize=8))
    for kind, rows in (("small", small), ("large", large)):
        for r in rows:
            if r is not None and "reject" in r:
                rejects[f"{kind}:{r['reject']}"] += 1
    keep = lambda rows: [r for r in rows if r is not None and "reject" not in r]  # noqa: E731
    return keep(small), keep(large), dict(rejects)


def split_generated(rng, small, large, n_test_in, n_val, n_test_large, seen, stats):
    def dedup(rows):
        out = []
        for r in rows:
            if r["key"] in seen:
                stats["dup_removed"] += 1
                continue
            seen.add(r["key"])
            out.append(r)
        return out

    small, large = dedup(small), dedup(large)
    small = [small[i] for i in rng.permutation(len(small))]
    large = [large[i] for i in rng.permutation(len(large))]
    test_in, val, train = [], [], []
    taken = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    for r in small:
        t = taken[r["n_boxes"]]
        if t[0] < n_test_in // 3:
            test_in.append(r); t[0] += 1
        elif t[1] < n_val // 3:
            val.append(r); t[1] += 1
        else:
            train.append(r)
    # gen_large: stratify by box count (3, 4)
    per = n_test_large // 2
    lg = [r for r in large if r["n_boxes"] == 3][:per] + [r for r in large if r["n_boxes"] == 4][:per]
    return train, val, test_in, lg


def gen_spec(game, r, split, tier, idx):
    walls, targets, player, boxes = parse_xsb(r["text"])
    meta = dict(n_boxes=len(boxes), size=list(walls.shape), opt_len=r["solve"]["length"],
                length_bucket=length_bucket(r["solve"]["length"]), solve_status=r["solve"]["status"],
                solve_expanded=r["solve"]["expanded"], gen_seed=r.get("seed"),
                key_sha=hashlib.sha1(r["key"].encode()).hexdigest()[:16])
    prefix = {"sokoban": "sok", "pushpush": "pp"}[game]
    return PuzzleSpec(f"{prefix}-{split}-{idx:06d}", game, f"generated/reverse/{r.get('kind')}", r["text"], tier, meta)


# ---------------------------------------------------------------- PushPush
def build_pushpush(args):
    rng = np.random.default_rng(args.seed + 1)
    t0 = time.time()
    small, large, rejects = generate_pool("pushpush", args.seed + 1, args.pp_small_raw, args.pp_large_raw, args.workers)
    print(f"generated small={len(small)} large={len(large)} in {time.time() - t0:.0f}s; rejects {rejects}")
    stats = {"dup_removed": 0, "rejects": rejects, "kept_small": len(small), "kept_large": len(large)}
    train, val, test_in, lg = split_generated(rng, small, large, args.pp_test_in, args.pp_val, args.pp_test_large,
                                              set(), stats)
    splits = {
        "train": [gen_spec("pushpush", r, "train", "in_range", i) for i, r in enumerate(train)],
        "val": [gen_spec("pushpush", r, "val", "in_range", i) for i, r in enumerate(val)],
        "test": [gen_spec("pushpush", r, "test", "in_range", i) for i, r in enumerate(test_in)]
        + [gen_spec("pushpush", r, "test", "gen_large", 100_000 + i) for i, r in enumerate(lg)],
    }
    gen_params = dict(rules="push one box; it slides until the next cell is wall or box; targets do not stop it",
                      small=dict(h="7-8", w="7-8", boxes="1:0.25,2:0.4,3:0.35", floor_frac="0.5-0.7", min_opt_len=4,
                                 raw=args.pp_small_raw),
                      large=dict(h=10, w=10, boxes="3,4", raw=args.pp_large_raw), astar_budget=300_000,
                      reverse_play=dict(n_walks=20, walk_len=300, p_pull=0.5, score="displacement + reverse pushes"))
    finish("pushpush", args, splits, dict(obs_hw=list(SOK_OBS), generator=gen_params, dedup=stats))


# ------------------------------------------------------------------- common
def finish(env_name, args, splits, extra):
    keys = {s: {sp.meta["key_sha"] for sp in v} for s, v in splits.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"])
    for s_, v in splits.items():
        assert len(keys[s_]) == len(v), f"duplicate canonical key inside {s_}"
    hashes = {s: write_split(env_name, args.dataset, s, v) for s, v in splits.items()}
    tiers = {}
    for sp in splits["test"]:
        tiers[sp.tier] = tiers.get(sp.tier, 0) + 1
    man = dict(env=env_name, dataset=args.dataset, seed=args.seed, counts={s: len(v) for s, v in splits.items()},
               test_tiers=tiers, sha256=hashes, built=time.strftime("%Y-%m-%d %H:%M:%S"),
               python=platform.python_version(), numpy=np.__version__, **extra)
    out = DATASETS / env_name / args.dataset / "MANIFEST.json"
    out.write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps({k: man[k] for k in ("counts", "test_tiers")}, indent=1), extra.get("dedup"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["sokoban", "pushpush", "all"], default="all")
    ap.add_argument("--dataset", default="v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--sok-small-raw", type=int, default=40_000)
    ap.add_argument("--sok-large-raw", type=int, default=400)
    ap.add_argument("--sok-test-in", type=int, default=300)
    ap.add_argument("--sok-val", type=int, default=300)
    ap.add_argument("--sok-test-large", type=int, default=100)
    ap.add_argument("--boxoban-n", type=int, default=50)
    ap.add_argument("--boxoban-hard-n", type=int, default=0, help="v1: 0; v2: 50")
    ap.add_argument("--pp-small-raw", type=int, default=60_000)
    ap.add_argument("--pp-large-raw", type=int, default=4_000)
    ap.add_argument("--pp-test-in", type=int, default=300)
    ap.add_argument("--pp-val", type=int, default=300)
    ap.add_argument("--pp-test-large", type=int, default=200)
    args = ap.parse_args()
    if args.env in ("sokoban", "all"):
        build_sokoban(args)
    if args.env in ("pushpush", "all"):
        build_pushpush(args)


if __name__ == "__main__":
    main()
