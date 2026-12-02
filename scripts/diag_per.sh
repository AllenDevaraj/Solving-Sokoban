#!/bin/bash
# PER IS-weight normalisation: buffer-max (pilot setting) vs batch-max, 40k steps each.
cd "$(dirname "$0")/.."
while ! grep -q TUNE_DONE results/tune_ppo_1box.log 2>/dev/null; do sleep 10; done
C=configs/experiments/diag_per_weights.yaml
.venv/bin/python scripts/run_sweep.py --config $C --algos double_dqn_per --seeds 0 --workers 1 --tag _buffer --override algo.per_weight_norm=buffer
.venv/bin/python scripts/run_sweep.py --config $C --algos double_dqn_per --seeds 0 --workers 1 --tag _batch --override algo.per_weight_norm=batch
.venv/bin/python scripts/run_sweep.py --config $C --algos double_dqn --seeds 0 --workers 1
echo PER_DONE
