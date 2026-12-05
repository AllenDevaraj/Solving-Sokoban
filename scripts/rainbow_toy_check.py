#!/usr/bin/env python
"""Rainbow component check on two tiny Sokoban puzzles (CPU only; about 25 min at full length).

    .venv/bin/python scripts/rainbow_toy_check.py            # full run, as logged
    .venv/bin/python scripts/rainbow_toy_check.py --quick    # smoke test: 1 variant, 2k steps

Asks whether Rainbow's failure on real Sokoban (it never got past 1-box puzzles, Experiment A) comes from
an implementation bug or from a component. Trains Double DQN, Rainbow and Double + Dueling + PER with one
Rainbow component added (noisy nets, C51, 3-step returns) on a 4-move corridor and a 6-move two-stage
puzzle, under the sparse reward (value support [0, 1]) and the hand reward (support [-10, 40], the
Experiment A setting: 51 atoms 1.0 apart). Single seed, small network.

First run 2026-12-01 23:35 (LOG.md, "Rainbow diagnosis"). The script lived in a scratch folder that the
2026-12-02 reboot cleared; this copy is recovered verbatim from the session transcript, with only the
argument parsing added. Output of that run (final greedy success, mean steps on success):

    corridor  sparse double_dqn 1.0 4 | rainbow 1.0 4 | ddp+noisy 1.0 4 | ddp+c51 1.0 4 | ddp+nstep3 1.0 4
    corridor  hand   double_dqn 1.0 4 | rainbow 1.0 4 | ddp+noisy 1.0 4 | ddp+c51 0.0 - | ddp+nstep3 1.0 4
    two_stage sparse double_dqn 0.0 - | rainbow 1.0 6 | ddp+noisy 0.0 - | ddp+c51 1.0 6 | ddp+nstep3 1.0 6
    two_stage hand   double_dqn 1.0 6 | rainbow 1.0 6 | ddp+noisy 0.0 - | ddp+c51 0.0 - | ddp+nstep3 1.0 6

Reading: Rainbow itself solves both puzzles, so there is no hard bug. C51 with the [-10, 40] support fails
both puzzles under the hand reward and solves them under sparse; noisy nets fail the two-stage puzzle under
both rewards. Single seed, so these are indications, not proof.
"""

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from agents_helpers import CORRIDOR, TWO_STAGE, inline_config  # noqa: E402
from pushbench.training.train import Trainer, build_config  # noqa: E402

SMALL = {"conv_channels": [16, 16], "hidden": 64}
BASE = dict(SMALL, learning_starts=1000, target_update=250, eps_fraction=0.3, num_envs=4, lr=5e-4)
V = {
    "double_dqn": ("double_dqn", {}),
    "rainbow": ("rainbow", {}),
    "ddp+noisy": ("double_dueling_per", {"noisy": True}),
    "ddp+c51": ("double_dueling_per", {"distributional": True}),
    "ddp+nstep3": ("double_dueling_per", {"n_step": 3}),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: corridor, hand reward, ddp+c51, 2k steps")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    tasks = (("corridor", CORRIDOR, 30000), ("two_stage", TWO_STAGE, 40000))
    rewards = (("sparse", [0.0, 1.0]), ("hand", [-10.0, 40.0]))
    variants = V
    if a.quick:
        tasks, rewards, variants = (("corridor", CORRIDOR, 2000),), (("hand", [-10.0, 40.0]),), {"ddp+c51": V["ddp+c51"]}
    for task, puz, steps in tasks:
        for reward, vr in rewards:
            for name, (preset, over) in variants.items():
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = build_config(inline_config(tmp, preset, steps, puzzles=(puz,), algo=dict(BASE, **over),
                                                     env={"reward": reward, "value_range": vr},
                                                     eval={"every": steps // 2}))
                    r = Trainer(cfg, use_tb=False).train()
                    print(task, reward, name, "final success", r["final_eval"]["success_rate"],
                          "steps", r["final_eval"].get("mean_steps_success"), flush=True)


if __name__ == "__main__":
    main()
