#!/bin/bash
# Sokoban GPU queue v3 (2 Dec ~02:00): the user moved the GPU handover up for another project, so the
# optional PPO 10M budget extension is dropped. Remaining: Experiment A seeds 0-2 -> EXPA_DONE,
# Experiment B sparse arm (Double DQN + PPO, seeds 0-2) -> EXPB_SPARSE_DONE -> QUEUE_END (GPU released).
# run_sweep skips finished runs. Optional arg: PID to wait for first.
cd "$(dirname "$0")/.."
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 10; done; fi
echo "queue (sokoban v3) start $(date -Is)"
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
echo "QUEUE_END $(date -Is)"
