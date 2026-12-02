#!/bin/bash
# Training-recipe screen on full Sokoban v2: {base, d4cur, step, cur, d4} x {double_dqn, ppo_tuned} x seeds {0,1}
# = 20 runs of 1M steps, one GPU job at a time, after the DQN tuning sweep.
# Run dirs: results/recipe_screen_sokoban_v2_<algo>_<variant>_s<seed>; every run goes to results/registry.jsonl.
# EXTRA_OVERRIDE (optional, space-separated key=value) is added to every run, e.g. tuned DQN settings:
#   EXTRA_OVERRIDE="algo_by_type.dqn.lr=0.0005 algo_by_type.dqn.target_update=1000" scripts/recipe_screen.sh
# (algo_by_type.dqn.* changes DQN-family presets only; plain algo.* would also change PPO).
cd "$(dirname "$0")/.."
while ! grep -q DQN_TUNE_DONE results/tune_dqn_1box.log 2>/dev/null; do sleep 15; done
C=configs/experiments/recipe_screen_sokoban_v2.yaml
declare -A V=(
  [base]=""
  [d4]="env.augment_d4=true"
  [cur]="curriculum.enabled=true"
  [d4cur]="env.augment_d4=true curriculum.enabled=true"
  [step]="env.reward_kwargs.step_cost=0.1"
)
echo "recipe screen start $(date -Is) EXTRA_OVERRIDE='${EXTRA_OVERRIDE}'"
for variant in base d4cur step cur d4; do
  for algo in double_dqn ppo_tuned; do
    # shellcheck disable=SC2086 (word splitting of the override lists is intended)
    .venv/bin/python scripts/run_sweep.py --config $C --algos $algo --seeds 0 1 --workers 1 \
      --tag "_${variant}" --override ${V[$variant]} ${EXTRA_OVERRIDE}
  done
done
echo RECIPE_DONE
