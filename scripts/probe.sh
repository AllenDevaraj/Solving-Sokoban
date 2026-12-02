#!/bin/bash
# 2M-step budget probe on full Sokoban v2 (after the PER diagnostic finishes; one GPU job at a time).
cd "$(dirname "$0")/.."
while ! grep -q PER_DONE results/diag_per.log 2>/dev/null; do sleep 10; done
C=configs/experiments/probe_sokoban_v2.yaml
.venv/bin/python scripts/run_sweep.py --config $C --algos ppo_tuned --seeds 0 --workers 1
.venv/bin/python scripts/run_sweep.py --config $C --algos double_dqn --seeds 0 --workers 1
echo PROBE_DONE
