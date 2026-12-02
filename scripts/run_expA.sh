#!/bin/bash
# Experiment A on Sokoban: 7 methods x 5 seeds x 2M, one GPU job at a time, seed-major order so that
# every method has n complete seeds before any method gets n+1 (partial results stay comparable).
# Run dirs: results/expA_sokoban_v2_<algo>_s<seed>; every attempt goes to results/registry.jsonl.
# Resumable: run_sweep skips finished runs and resumes from checkpoints.
cd "$(dirname "$0")/.."
C=configs/experiments/expA_sokoban_v2.yaml
echo "expA start $(date -Is)"
for seed in 0 1 2 3 4; do
  for algo in double_dqn ppo_tuned dqn dueling_double_dqn double_dqn_per double_dueling_per rainbow; do
    .venv/bin/python scripts/run_sweep.py --config $C --algos $algo --seeds $seed --workers 1
  done
  echo "SEED_DONE $seed $(date -Is)"
done
echo EXPA_DONE
