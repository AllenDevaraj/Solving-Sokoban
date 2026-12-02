#!/bin/bash
# Rainbow diagnostic: Rainbow scored ~0% in Experiment A seed 0 (worse than random on 1-box training
# puzzles). Ablate one component at a time on the 1-box diagnostic (200k, seed 0) to tell a bug from a
# genuine failure. CPU runs in parallel so the GPU queue is untouched.
cd "$(dirname "$0")/.."
C=configs/experiments/diag_sokoban_1box.yaml
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
run() { .venv/bin/python scripts/run_sweep.py --config $C --algos rainbow --seeds 0 --workers 1 --tag "$1" --override train.device=cpu "${@:2}"; }
run "" &
run _nonoisy algo.noisy=false &
run _noc51 algo.distributional=false &
run _n1 algo.n_step=1 &
wait
echo RAINBOW_DIAG_DONE
