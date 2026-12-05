#!/bin/bash
# Matched 2M re-tune of Double DQN: is the 5x PPO-over-DQN gap the
# protocol (DQN never tuned at 2M multi-box) or the algorithm? Experiment A protocol unchanged (Sokoban v2,
# curriculum + rotations, shaped reward, 2M, eval every 50k on validation); only epsilon schedule and n-step.
# Decision rule (LOG.md), fixed before any run:
#   Stage 1 (selection, validation only, seed 0): n3 = n_step 3; eps05 = eps_fraction 0.5 (default 0.2);
#     n3_eps05 = both. The Exp A seed-0 run is the default arm. Pick the arm with the highest best val
#     (the rule Exp A uses for best.pt); ties go to the higher final val.
#   Stage 2 (test): the winner on fresh seeds 1-3 (the selection seed is not reused), best.pt tested once.
#   Mean in-range test >= 28% (closes half the 39.6-point gap): most of the gap is protocol; <= 14%: the gap
#   survives a matched re-tune of these two knobs; in between: partly protocol.
#
#   UNTIL=13:55 scripts/retune_ddqn_gpu.sh                     # stage 1, stop by 13:55 (resumes next gap)
#   STAGE=2 WINNER=n3 UNTIL=... scripts/retune_ddqn_gpu.sh     # stage 2
#   DRY=1 scripts/retune_ddqn_gpu.sh                           # print commands only
set -u
cd "$(dirname "$0")/.."
CORES=${CORES:-22,23}
STOP=results/STOP_retune
PAT="^$PWD/.venv/bin/python -m pushbench.training.train .*expA_sokoban_v2_double_dqn_rt_"
SWEEP_PAT='^\.venv/bin/python scripts/run_sweep\.py --config configs/experiments/expA_sokoban_v2\.yaml .*--tag _rt_'
declare -A OVR=([n3]="algo.n_step=3" [eps05]="algo.eps_fraction=0.5" [n3_eps05]="algo.n_step=3 algo.eps_fraction=0.5")
if [[ ${STAGE:-1} == 2 ]]; then
  [[ -n ${WINNER:-} && -n ${OVR[$WINNER]:-} ]] || { echo "STAGE=2 needs WINNER in: ${!OVR[*]}"; exit 2; }
  ARMS=("$WINNER"); SEEDS="1 2 3"
else
  ARMS=(n3 eps05 n3_eps05); SEEDS="0"
fi
COMMON=(train.device=cuda checkpoint.every=200000 train.save_replay=true)  # exact resume across gaps
cmd_for() {  # arm seed
  # shellcheck disable=SC2206
  local extra=(${OVR[$1]})
  echo .venv/bin/python scripts/run_sweep.py --config configs/experiments/expA_sokoban_v2.yaml --algos double_dqn \
    --seeds "$2" --workers 1 --tag "_rt_$1" --override "${COMMON[@]}" "${extra[@]}"
}
for s in $SEEDS; do for a in "${ARMS[@]}"; do echo "+ $(cmd_for "$a" "$s")"; done; done
[[ -n ${DRY:-} ]] && exit 0
lease claim gpu drl "Double DQN 2M re-tune stage ${STAGE:-1} (${ARMS[*]}; seeds $SEEDS; resumable, until ${UNTIL:-end})" \
  --cores 2 --mem-gb 3.5 --eta 1.5 --pid $$ || { echo "LEASE REFUSED"; exit 3; }
rm -f "$STOP"
WD=""
if [[ -n ${UNTIL:-} ]]; then
  secs=$(( $(date -d "$UNTIL" +%s) - $(date +%s) ))
  (( secs > 0 )) || { echo "UNTIL is in the past"; lease release gpu drl; exit 5; }
  ( sleep "$secs"; touch "$STOP"; pkill -TERM -f "$SWEEP_PAT"; sleep 1; pkill -TERM -f "$PAT"
    echo "deadline $UNTIL: stopped" ) &
  WD=$!
fi
trap '[[ -n $WD ]] && kill $WD 2>/dev/null; lease release gpu drl' EXIT
for s in $SEEDS; do
  for a in "${ARMS[@]}"; do
    [[ -e $STOP ]] && { echo "STOPPED"; exit 4; }
    # shellcheck disable=SC2046
    systemd-run --user --scope --quiet -p MemoryMax=4G -p CPUQuota=200% \
      env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
      nice -n 19 taskset -c "$CORES" $(cmd_for "$a" "$s") || echo "JOB FAILED: $a seed $s"
  done
done
echo RETUNE_SLOT_DONE
