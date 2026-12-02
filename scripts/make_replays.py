#!/usr/bin/env python
"""Render replays (GIF) of action sequences on puzzles.

    python scripts/make_replays.py --env sokoban --dataset v2 --split test --puzzle sok-test-000000 --plan astar
    python scripts/make_replays.py --from-eval results/<run>/eval/step_000100000.jsonl --n 5

Writes videos/<env>_<puzzle>_<label>.gif (one frame per action; final frame held).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pushbench.data.manifest import load_split  # noqa: E402
from pushbench.environments import make_env  # noqa: E402
from pushbench.environments.base import ACTION_NAMES  # noqa: E402
from pushbench.solvers.search import astar  # noqa: E402


def render_gif(env_name, spec, actions: str, out: Path, fps: int = 6, cell: int = 24):
    env = make_env(env_name, [spec], obs_hw=(10, 10), max_steps=10**6)
    env.reset()
    frames = [env.render(cell=cell)]
    for ch in actions:
        env.step(ACTION_NAMES.index(ch))
        frames.append(env.render(cell=cell))
    frames += [frames[-1]] * fps
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1 / fps, loop=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="sokoban")
    ap.add_argument("--dataset", default="v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--puzzle")
    ap.add_argument("--plan", default="astar", help="'astar' or an action string")
    ap.add_argument("--from-eval")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    if a.from_eval:
        f = Path(a.from_eval)
        cfg = yaml.safe_load(open(f.parent.parent / "config.yaml"))
        env_name, ev = cfg["env"]["name"], cfg["env"]["eval_puzzles"]
        specs = {p.puzzle_id: p for p in load_split(env_name, ev["dataset"], ev["split"])}
        recs = [json.loads(l) for l in open(f)][: a.n]
        for r in recs:
            tag = "success" if r["success"] else "fail"
            print(render_gif(env_name, specs[r["puzzle_id"]], r["actions"],
                             ROOT / "videos" / f"{f.parent.parent.name}_{r['puzzle_id']}_{tag}.gif"))
        return
    specs = {p.puzzle_id: p for p in load_split(a.env, a.dataset, a.split)}
    spec = specs[a.puzzle]
    plan = a.plan
    if plan == "astar":
        env = make_env(a.env, [spec], obs_hw=(10, 10), max_steps=10**6)
        env.reset()
        plan = astar(env, max_expansions=500_000).plan
    print(render_gif(a.env, spec, plan, ROOT / "videos" / f"{a.env}_{a.puzzle}_{'astar' if a.plan == 'astar' else 'custom'}.gif"))


if __name__ == "__main__":
    main()
