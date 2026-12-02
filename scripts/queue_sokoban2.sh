#!/bin/bash
# Sokoban-only GPU queue (one job at a time). v2: first runs a short Rainbow diagnostic on the GPU
# (1-box, 200k: double_dueling_per, rainbow without PER, rainbow without dueling) -> RAINBOW_DIAG2_DONE,
# because the CPU ablation (no noisy / no C51 / 1-step) left Rainbow at 0%. Then, as before:
#   1. Experiment A Sokoban, seeds 0-2 (7 methods)              -> EXPA_DONE
#   2. Experiment B Sokoban sparse arm, Double DQN + PPO, 0-2   -> EXPB_SPARSE_DONE
#   3. Budget extension: tuned PPO 10M, seeds 0-2               -> LONG_DONE
# run_sweep skips finished runs and resumes interrupted ones. Optional arg: PID to wait for first.
cd "$(dirname "$0")/.."
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
echo "queue (sokoban v2) start $(date -Is)"
D=configs/experiments/diag_sokoban_1box.yaml
.venv/bin/python scripts/run_sweep.py --config $D --algos double_dueling_per --seeds 0 --workers 1
.venv/bin/python scripts/run_sweep.py --config $D --algos rainbow --seeds 0 --workers 1 --tag _noper --override algo.prioritized=false
.venv/bin/python scripts/run_sweep.py --config $D --algos rainbow --seeds 0 --workers 1 --tag _nodueling --override algo.dueling=false
echo "RAINBOW_DIAG2_DONE $(date -Is)"
sweep() { .venv/bin/python scripts/run_sweep.py --config "$1" --algos "$2" --seeds "$3" --workers 1; }
for seed in 0 1 2; do
  for algo in double_dqn ppo_tuned dqn dueling_double_dqn double_dqn_per double_dueling_per rainbow; do
    sweep configs/experiments/expA_sokoban_v2.yaml $algo $seed
  done
  echo "SEED_DONE $seed $(date -Is)"
done
echo "EXPA_DONE $(date -Is)"
for seed in 0 1 2; do
  for algo in double_dqn ppo_tuned; do sweep configs/experiments/expB_sokoban_v2.yaml $algo $seed; done
done
echo "EXPB_SPARSE_DONE $(date -Is)"
for seed in 0 1 2; do sweep configs/experiments/long_sokoban_v2.yaml ppo_tuned $seed; done
echo "LONG_DONE $(date -Is)"
