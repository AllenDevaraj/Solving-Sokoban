#!/bin/bash
# Overnight GPU queue (one job at a time), replacing run_expA.sh after the user capped seeds at 3:
#   1. Experiment A Sokoban, seeds 0-2 (7 methods)        -> EXPA_DONE
#   2. Experiment B Sokoban sparse arm, DDQN + PPO, 0-2   -> EXPB_SPARSE_DONE
#   3. Experiment A PushPush, PPO/DDQN/DQN/Rainbow, 0-2   -> EXPA_PP_DONE
# run_sweep skips finished runs and resumes interrupted ones. Optional arg: PID to wait for first.
cd "$(dirname "$0")/.."
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
echo "queue start $(date -Is)"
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
for seed in 0 1 2; do
  for algo in ppo_tuned double_dqn dqn rainbow; do sweep configs/experiments/expA_pushpush_v1.yaml $algo $seed; done
  echo "PP_SEED_DONE $seed $(date -Is)"
done
echo "EXPA_PP_DONE $(date -Is)"
