#!/bin/bash
# Rainbow configuration check on the 1-box diagnostic (200k steps, seed 0, GPU), following the review in
# LOG.md (2026-12-04/05). Rainbow scored 0% here with the hand reward (C51 support [-10, 40], atoms 1.0
# apart) and no single-component removal rescued it. Prediction if C51 support + noisy nets are the cause:
#   1. rainbow, sparse reward, support [0, 1]              -> still weak (noisy nets remain)
#   2. rainbow, sparse, support [0, 1], epsilon not noisy  -> learns (> 15% greedy val would change the row)
#   3. double_dqn, sparse (control: what sparse alone does on 1-box)
# Runs one at a time inside a 4 GB / 2-core scope, niced, sharing the laptop with a real-time CPU chain
# (another project). Claims the gpu lease itself; checkpoints every 50k steps, so a stop
# loses under a minute and a rerun resumes. Releases the lease on exit.
# To stop early: touch results/STOP_rainbow_1box, then pkill -f "training.train.*diag_sokoban_1box".
#
#   scripts/rainbow_1box_gpu.sh            # claim + run
#   DRY=1 scripts/rainbow_1box_gpu.sh      # print the commands only
set -u
cd "$(dirname "$0")/.."
CORES=${CORES:-22,23}
C=configs/experiments/diag_sokoban_1box.yaml
COMMON=(env.reward=sparse "env.value_range=[0.0,1.0]" checkpoint.every=50000 train.device=cuda)
SWEEP=(.venv/bin/python scripts/run_sweep.py --config $C --seeds 0 --workers 1)
JOBS=(
  # most informative first (08:50: the slot may be cut short)
  "--algos double_dueling_per --tag _sparse_c51_fast --override_extra algo.distributional=true algo.lr=5.0e-4 algo.target_update=250"
  "--algos double_dueling_per --tag _sparse_c51_sync250 --override_extra algo.distributional=true algo.target_update=250"
  # added 10:50: the sync-only arm stayed at 0% with a high mean, so separate the learning rate as well
  "--algos double_dueling_per --tag _sparse_c51_lr5e-4 --override_extra algo.distributional=true algo.lr=5.0e-4"
  "--algos rainbow --tag _sparse"
  "--algos rainbow --tag _sparse_eps --override_extra algo.noisy=false"
  "--algos double_dqn --tag _sparse"
  # added 08:20 after (1) and (2) stayed at 0%: C51's mean starts at the support midpoint (uniform output)
  # and decays slowly (0.5 -> ~0.44 at 200k vs Double DQN's ~0.045). Test C51 alone, default learning vs
  # the toy-check setting (lr 5e-4, target sync 250) under which C51 solved the tiny puzzles.
  "--algos double_dueling_per --tag _sparse_c51 --override_extra algo.distributional=true"
)
run_one() {  # $1 = job spec
  local spec=$1 extra=""
  if [[ $spec == *"--override_extra "* ]]; then extra=${spec#*--override_extra }; spec=${spec%% --override_extra*}; fi
  # shellcheck disable=SC2086
  local cmd=("${SWEEP[@]}" $spec --override "${COMMON[@]}" $extra)
  echo "+ ${cmd[*]}"
  [[ -n ${DRY:-} ]] && return 0
  systemd-run --user --scope --quiet -p MemoryMax=4G -p CPUQuota=200% \
    env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    nice -n 19 taskset -c "$CORES" "${cmd[@]}"
}
if [[ -z ${DRY:-} ]]; then
  lease claim gpu drl "C51 1-box checks: lr 5e-4 arms + Double DQN control resume (3 x 200k, ~15 min)" \
    --cores 2 --mem-gb 3.5 --eta 0.6 --pid $$ || { echo "LEASE REFUSED"; exit 3; }
  trap 'lease release gpu drl' EXIT
fi
rm -f results/STOP_rainbow_1box
for j in "${JOBS[@]}"; do
  [[ -e results/STOP_rainbow_1box ]] && { echo "STOPPED (stop file)"; exit 4; }
  run_one "$j" || echo "JOB FAILED: $j"
done
echo RAINBOW_1BOX_DONE
