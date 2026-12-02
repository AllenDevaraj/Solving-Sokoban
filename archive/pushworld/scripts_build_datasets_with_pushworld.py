#!/usr/bin/env python
"""Builds the fixed train/val/test manifests for both environments.

    python scripts/build_datasets.py --env sokoban
    python scripts/build_datasets.py --env pushworld

Everything is seeded; rerunning with the same arguments reproduces the files
byte for byte (MANIFEST.json records the SHA-256 of each split).

Sokoban  (dataset "v1", obs 10x10)
  train/val/test in_range : reverse-play rooms 7-8 x 7-8, 1-3 boxes, optimal length >= 4
  test gen_large          : reverse-play rooms 10x10, 3-4 boxes
  test boxoban_unfiltered : Boxoban unfiltered/test (10x10, 4 boxes)
  test boxoban_medium     : Boxoban medium/valid (filtered to be hard for a trained agent)

PushWorld (dataset "v1", obs 14x14, max 2 goals)
  train/val/test in_range : official level0 variants base, walls, obstacles, shapes, goals, all
  test larger             : official level0/size test (layouts up to 10x10)
  test level1             : official level1 puzzles that fit 14x14 with <= 2 goals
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
from pushbench.data.sokoban_gen import generate_xsb  # noqa: E402
from pushbench.environments import make_env  # noqa: E402
from pushbench.environments.base import PuzzleSpec  # noqa: E402
from pushbench.environments.sokoban import parse_xsb  # noqa: E402
from pushbench.solvers.search import astar  # noqa: E402

RAW = DATASETS / "raw"


def length_bucket(n):
    if n is None:
        return "unknown"
    return "short" if n <= 10 else "medium" if n <= 20 else "long"


def solve_label(env_name, text, obs_hw, budget, max_goals=2):
    kw = {"max_goals": max_goals} if env_name == "pushworld" else {}
    env = make_env(env_name, [PuzzleSpec("x", env_name, "x", text)], obs_hw=obs_hw, max_steps=10_000, **kw)
    env.reset()
    return astar(env, max_expansions=budget).as_dict()


# ------------------------------------------------------------------ Sokoban
SOK_OBS = (10, 10)


def _sok_worker(args):
    seed, kind = args
    rng = np.random.default_rng(seed)
    if kind == "small":
        h, w = int(rng.integers(7, 9)), int(rng.integers(7, 9))
        nb = int(rng.choice([1, 2, 3], p=[0.25, 0.4, 0.35]))
    else:  # large
        h = w = 10
        nb = int(rng.choice([3, 4]))
    x = generate_xsb(rng, h, w, nb, floor_frac=float(rng.uniform(0.5, 0.7)))
    if x is None:
        return None
    lab = solve_label("sokoban", x, SOK_OBS, budget=300_000)
    if lab["status"] != "solved" or lab["length"] < 4:
        return None
    return dict(seed=seed, kind=kind, text=x, h=h, w=w, n_boxes=nb, solve=lab,
                key=canonical_key("sokoban", x))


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
    seeds_small = [(args.seed * 10_000_000 + i, "small") for i in range(args.sok_small_raw)]
    seeds_large = [(args.seed * 10_000_000 + 5_000_000 + i, "large") for i in range(args.sok_large_raw)]
    with Pool(args.workers) as pool:
        small = [r for r in pool.imap(_sok_worker, seeds_small, chunksize=64) if r]
        large = [r for r in pool.imap(_sok_worker, seeds_large, chunksize=8) if r]
    print(f"generated small={len(small)} large={len(large)} in {time.time() - t0:.0f}s")

    seen = set()
    stats = {"dup_removed": 0}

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
        + [spec(r, "test", t, 0) for t in ("boxoban_unfiltered", "boxoban_medium") for r in box_rows[t]],
    }
    gen_params = dict(small=dict(h="7-8", w="7-8", boxes="1:0.25,2:0.4,3:0.35", floor_frac="0.5-0.7", min_opt_len=4,
                                 raw=args.sok_small_raw), large=dict(h=10, w=10, boxes="3,4", raw=args.sok_large_raw),
                      astar_budget=dict(generated=300_000, boxoban=500_000))
    finish("sokoban", args, splits, dict(obs_hw=list(SOK_OBS), generator=gen_params, dedup=stats,
                                         sources={"boxoban": "78011d8c86ad423bfb2e1005012393b4c3c24409"}))


# ---------------------------------------------------------------- PushWorld
PW_OBS = (14, 14)
PW_VARIANTS = ["base", "walls", "obstacles", "shapes", "goals", "all"]


def _pw_worker(args):
    pid, text, budget = args
    return pid, solve_label("pushworld", text, PW_OBS, budget=budget), canonical_key("pushworld", text)


def pw_meta(text):
    from pushbench.environments.pushworld import load_reference_puzzle
    pz = load_reference_puzzle(text)
    w, h = pz.dimensions
    k = len(pz.goal_state)
    multicell = any(len(o.cells) > 1 for o in pz.movable_objects) or any(len(g.cells) > 1 for g in pz._goals)
    return dict(size=[h, w], num_goals=k, num_obstacles=pz.num_movables - 1 - k, n_walls=len(pz.wall_positions) - 2 * (h + w) + 4,
                multicell=multicell)


def build_pushworld(args):
    rng = np.random.default_rng(args.seed)
    l0 = RAW / "pushworld" / "level0"
    jobs = []  # (pid, text, budget, split_hint, tier, source, variant)

    def read(p):
        return open(p).read()

    for v in PW_VARIANTS + ["size"]:
        for split in ("train", "test"):
            if v == "size" and split == "train":
                continue  # the size axis is held out entirely
            files = sorted(glob.glob(str(l0 / v / split / "*.pwp")))
            for f in files:
                jobs.append(dict(pid=f"pw0-{v}-{split}-{Path(f).stem.split('_')[-1]}", text=read(f), budget=200_000,
                                 official_split=split, variant=v, source=f"pushworld/level0/{v}/{split}"))
    level1 = []
    for f in sorted(glob.glob(str(RAW / "pushworld" / "puzzles" / "level1" / "*.pwp"))):
        text = read(f)
        m = pw_meta(text)
        if m["size"][0] <= PW_OBS[0] and m["size"][1] <= PW_OBS[1] and m["num_goals"] <= 2:
            sol = open(RAW / "pushworld" / "solutions" / "level1" / (Path(f).stem + ".yaml")).read()
            human = next(ln.split(":", 1)[1].strip() for ln in sol.splitlines() if ln.startswith("plan:"))
            level1.append(dict(pid="pw1-" + Path(f).stem.replace(" ", "_"), text=text, budget=500_000,
                               official_split="test", variant="level1", source="pushworld/level1", human_len=len(human)))
    jobs += level1
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(_pw_worker, [(j["pid"], j["text"], j["budget"]) for j in jobs], chunksize=16)
    print(f"labelled {len(jobs)} PushWorld puzzles in {time.time() - t0:.0f}s")
    for j, (_, lab, key) in zip(jobs, res):
        j["solve"], j["key"] = lab, key
        j.update(pw_meta(j["text"]))

    stats = {"dup_removed": 0, "unsolvable_removed": 0, "test_dups_of_train_removed": 0}
    seen = set()

    def keep(j):
        if j["solve"]["status"] == "unsolvable":
            stats["unsolvable_removed"] += 1
            return False
        if j["key"] in seen:
            stats["dup_removed"] += 1
            return False
        seen.add(j["key"])
        return True

    # Priority: hardest tiers, then official test, then official train, so held-out sets
    # stay intact and any duplicate is dropped from the larger training pool.
    level1_k = [j for j in jobs if j["variant"] == "level1" and keep(j)]
    test_size = [j for j in jobs if j["variant"] == "size" and j["official_split"] == "test"]
    test_size = [j for j in [test_size[i] for i in rng.permutation(len(test_size))] if keep(j)][: args.pw_test_larger]
    test_in, val, train = [], [], []
    for v in PW_VARIANTS:
        t = [j for j in jobs if j["variant"] == v and j["official_split"] == "test"]
        t = [t[i] for i in rng.permutation(len(t))]
        test_in += [j for j in t if keep(j)][: args.pw_test_per_variant]
    # official size/train is excluded from training (the size axis is held out)
    for v in PW_VARIANTS:
        tr = [j for j in jobs if j["variant"] == v and j["official_split"] == "train"]
        tr = [tr[i] for i in rng.permutation(len(tr))]
        tr = [j for j in tr if keep(j)]
        val += tr[: args.pw_val_per_variant]
        train += tr[args.pw_val_per_variant:]

    def spec(j, tier):
        meta = dict(variant=j["variant"], size=j["size"], num_goals=j["num_goals"], num_obstacles=j["num_obstacles"],
                    n_walls=j["n_walls"], multicell=j["multicell"], opt_len=j["solve"]["length"],
                    length_bucket=length_bucket(j["solve"]["length"]), solve_status=j["solve"]["status"],
                    solve_expanded=j["solve"]["expanded"], key_sha=hashlib.sha1(j["key"].encode()).hexdigest()[:16])
        if "human_len" in j:
            meta["human_len"] = j["human_len"]
        return PuzzleSpec(j["pid"], "pushworld", j["source"], j["text"], tier, meta)

    splits = {
        "train": [spec(j, "in_range") for j in train],
        "val": [spec(j, "in_range") for j in val],
        "test": [spec(j, "in_range") for j in test_in] + [spec(j, "larger") for j in test_size]
        + [spec(j, "level1") for j in level1_k],
    }
    finish("pushworld", args, splits, dict(obs_hw=list(PW_OBS), max_goals=2, dedup=stats,
                                           train_variants=PW_VARIANTS, held_out_axis="size",
                                           sources={"pushworld": "103043f78ad0ba70a055efe336aaeb29d96896a6"},
                                           astar_budget=dict(level0=200_000, level1=500_000)))


# ------------------------------------------------------------------- common
def finish(env_name, args, splits, extra):
    keys = {s: {sp.meta["key_sha"] for sp in v} for s, v in splits.items()}
    assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"])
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
    ap.add_argument("--env", choices=["sokoban", "pushworld", "all"], default="all")
    ap.add_argument("--dataset", default="v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--sok-small-raw", type=int, default=40_000)
    ap.add_argument("--sok-large-raw", type=int, default=400)
    ap.add_argument("--sok-test-in", type=int, default=300)
    ap.add_argument("--sok-val", type=int, default=300)
    ap.add_argument("--sok-test-large", type=int, default=100)
    ap.add_argument("--boxoban-n", type=int, default=50)
    ap.add_argument("--pw-test-per-variant", type=int, default=60)
    ap.add_argument("--pw-val-per-variant", type=int, default=50)
    ap.add_argument("--pw-test-larger", type=int, default=100)
    args = ap.parse_args()
    if args.env in ("sokoban", "all"):
        build_sokoban(args)
    if args.env in ("pushworld", "all"):
        build_pushworld(args)


if __name__ == "__main__":
    main()
