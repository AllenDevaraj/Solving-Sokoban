#!/bin/bash
# PPO tuning on the 1-box diagnostic (each run ~30 s). Every variant is logged in results/registry.jsonl.
cd "$(dirname "$0")/.."
C=configs/experiments/diag_sokoban_1box.yaml
run() { .venv/bin/python scripts/run_sweep.py --config $C --algos ppo --seeds 0 --workers 1 --tag "$1" --override "${@:2}"; }
run _lr1e-3 algo.lr=0.001
run _lr1e-3_gn10 algo.lr=0.001 algo.max_grad_norm=10.0
run _ep8mb8 algo.update_epochs=8 algo.num_minibatches=8
run _lr1e-3_ep8mb8_clip02 algo.lr=0.001 algo.update_epochs=8 algo.num_minibatches=8 algo.clip_coef=0.2
run _lr1e-3_ent001 algo.lr=0.001 algo.ent_coef=0.001
run _lr1e-3_ep8mb8_clip02_ent001 algo.lr=0.001 algo.update_epochs=8 algo.num_minibatches=8 algo.clip_coef=0.2 algo.ent_coef=0.001
echo TUNE_DONE
