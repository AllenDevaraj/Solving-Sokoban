#!/bin/bash
# Matched 2M re-tune of PPO: the counterpart of scripts/retune_ddqn_gpu.sh, so both families get the same
# budget (3 extra configs at 2M multi-box, Experiment A protocol). Knobs chosen as the PPO analogues of
# Double DQN's: exploration (ent_coef 0.01 instead of the tuned 0.001) and credit-assignment horizon
# (gae_lambda 0.98 instead of 0.95, the analogue of n-step returns). Rule (LOG.md), fixed before any run:
#   Stage 1 (selection, validation only, seed 0): ent01, lam98, ent01_lam98; the Exp A PPO seed-0 run is the
#     default arm. Winner = highest best val, ties to the higher final val.
#   Stage 2: if a new arm wins, it runs on fresh seeds 1-3 and best.pt is tested once; if the default wins,
#     Exp A's PPO seeds are the matched result.
#
#   UNTIL=17:30 scripts/retune_ppo_gpu.sh                      # stage 1
#   STAGE=2 WINNER=lam98 UNTIL=... scripts/retune_ppo_gpu.sh   # stage 2
#   DRY=1 scripts/retune_ppo_gpu.sh                            # print commands only
set -u
cd "$(dirname "$0")/.."
CORES=${CORES:-22,23}
STOP=results/STOP_retune_ppo
PAT="^$PWD/.venv/bin/python -m pushbench.training.train .*expA_sokoban_v2_ppo_tuned_rtp"
SWEEP_PAT='^\.venv/bin/python scripts/run_sweep\.py --config configs/experiments/expA_sokoban_v2\.yaml .*--tag _rtp'
declare -A OVR=([ent01]="algo.ent_coef=0.01" [lam98]="algo.gae_lambda=0.98" [ent01_lam98]="algo.ent_coef=0.01 algo.gae_lambda=0.98")
if [[ ${STAGE:-1} == 2 ]]; then
  [[ -n ${WINNER:-} && -n ${OVR[$WINNER]:-} ]] || { echo "STAGE=2 needs WINNER in: ${!OVR[*]}"; exit 2; }
  ARMS=("$WINNER"); SEEDS="1 2 3"
else
  ARMS=(ent01 lam98 ent01_lam98); SEEDS="0"
fi
COMMON=(train.device=cuda checkpoint.every=200000)  # PPO keeps no replay; a resume restarts the rollout
cmd_for() {  # arm seed
  # shellcheck disable=SC2206
  local extra=(${OVR[$1]})
  echo .venv/bin/python scripts/run_sweep.py --config configs/experiments/expA_sokoban_v2.yaml --algos ppo_tuned \
    --seeds "$2" --workers 1 --tag "_rtp_$1" --override "${COMMON[@]}" "${extra[@]}"
}
for s in $SEEDS; do for a in "${ARMS[@]}"; do echo "+ $(cmd_for "$a" "$s")"; done; done
[[ -n ${DRY:-} ]] && exit 0
lease claim gpu drl "PPO 2M re-tune stage ${STAGE:-1} (${ARMS[*]}; seeds $SEEDS; resumable, until ${UNTIL:-end})" \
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
echo RETUNE_PPO_SLOT_DONE
