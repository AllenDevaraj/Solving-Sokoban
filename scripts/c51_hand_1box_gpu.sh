#!/bin/bash
# C51 on the 1-box diagnostic with the HAND reward (200k steps, GPU; seed 0 unless SEEDS is set).
# Why: every earlier C51 arm used the sparse reward, where plain Double DQN may not learn within 200k steps
# either, so those arms cannot separate "C51 fails" from "sparse 1-box is too hard at 200k". With the hand
# reward the scalar version of the same learner (Double + Dueling + PER, n=1) reached 15% greedy val at 125k
# (results/diag_sokoban_1box_double_dueling_per_s0). These arms add only C51 (support [-10, 40], 51 atoms):
#   1. default lr 1e-4, target sync 2000
#   2. lr 5e-4
#   3. the scalar learner (no C51) at lr 5e-4; the 15% reference above ran at the default lr 1e-4
# If (1) stays near 0% while the scalar learner reaches 15%, C51 itself is what fails here; if (2) learns,
# its learning rate is the lever. Same machine rules and caps as scripts/rainbow_1box_gpu.sh.
#
#   scripts/c51_hand_1box_gpu.sh          # claim + run
#   DRY=1 scripts/c51_hand_1box_gpu.sh    # print the commands only
set -u
cd "$(dirname "$0")/.."
CORES=${CORES:-22,23}
C=configs/experiments/diag_sokoban_1box.yaml
COMMON=(checkpoint.every=50000 train.device=cuda)
SEEDS=${SEEDS:-0}
SWEEP=(.venv/bin/python scripts/run_sweep.py --config $C --workers 1 --algos double_dueling_per)
JOBS=(
  "--tag _hand_c51 --override_extra algo.distributional=true"
  "--tag _hand_c51_lr5e-4 --override_extra algo.distributional=true algo.lr=5.0e-4"
  # the 15% scalar reference ran at lr 1e-4; add the scalar learner at lr 5e-4 so a gain at the
  # higher lr can be told apart from "everything does better at a higher lr"
  "--tag _hand_lr5e-4 --override_extra algo.lr=5.0e-4"
)
# C51 with the support fitted to the scalar learner's Q range (atoms ~0.3 apart instead of 1.0).
#   FIT_SUPPORT="[-2.0,15.0]" scripts/c51_hand_1box_gpu.sh   runs only this arm
if [[ -n ${FIT_SUPPORT:-} ]]; then
  JOBS=("--tag _hand_c51_fit --override_extra algo.distributional=true env.value_range=${FIT_SUPPORT}")
fi
# More seeds of the decisive pair (scalar vs + C51, both lr 1e-4), run seed by seed so a cut-off
# still leaves matched pairs. The scalar run keeps seed 0's untagged name.
#   PAIR=1 SEEDS="1 2" scripts/c51_hand_1box_gpu.sh
if [[ -n ${PAIR:-} ]]; then
  JOBS=("--tag= --override_extra" "--tag _hand_c51 --override_extra algo.distributional=true")
fi
run_one() {
  local spec=$1 seed=$2 extra=""
  if [[ $spec == *"--override_extra"* ]]; then extra=${spec#*--override_extra}; spec=${spec%% --override_extra*}; fi
  # shellcheck disable=SC2086
  local cmd=("${SWEEP[@]}" --seeds "$seed" $spec --override "${COMMON[@]}" $extra)
  echo "+ ${cmd[*]}"
  [[ -n ${DRY:-} ]] && return 0
  systemd-run --user --scope --quiet -p MemoryMax=4G -p CPUQuota=200% \
    env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    nice -n 19 taskset -c "$CORES" "${cmd[@]}"
}
if [[ -z ${DRY:-} ]]; then
  lease claim gpu drl "C51 1-box hand reward: ${#JOBS[@]} arm(s) x seeds $SEEDS, 200k each (~4 min per run)" \
    --cores 2 --mem-gb 3.5 --eta 0.33 --pid $$ || { echo "LEASE REFUSED"; exit 3; }
  trap 'lease release gpu drl' EXIT
fi
rm -f results/STOP_c51_hand
for s in $SEEDS; do
  for j in "${JOBS[@]}"; do
    [[ -e results/STOP_c51_hand ]] && { echo "STOPPED (stop file)"; exit 4; }
    run_one "$j" "$s" || echo "JOB FAILED: $j seed $s"
  done
done
echo C51_HAND_DONE
