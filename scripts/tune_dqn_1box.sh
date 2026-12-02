#!/bin/bash
# DQN-family tuning on the 1-box diagnostic, matching PPO's budget (7 runs x 200k incl. the default run
# diag_sokoban_1box_double_dqn_s0). Chosen settings apply to every DQN-family preset so component
# ablations stay clean. Runs after the budget probe (one GPU job at a time).
cd "$(dirname "$0")/.."
while ! grep -q PROBE_DONE results/probe.log 2>/dev/null; do sleep 15; done
C=configs/experiments/diag_sokoban_1box.yaml
run() { .venv/bin/python scripts/run_sweep.py --config $C --algos double_dqn --seeds 0 --workers 1 --tag "$1" --override "${@:2}"; }
run _lr2.5e-4 algo.lr=0.00025
run _lr5e-4 algo.lr=0.0005
run _tu1000 algo.target_update=1000
run _lr2.5e-4_tu1000 algo.lr=0.00025 algo.target_update=1000
run _tf2 algo.train_freq=2
run _bs128 algo.batch_size=128
echo DQN_TUNE_DONE
