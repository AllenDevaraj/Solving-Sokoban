#!/bin/bash
# Experiment B idle-safe arm on the laptop GPU, in the gaps between another project's real-time CPU blocks.
# Double DQN, seeds 0-2, configs/experiments/expB_idlesafe_sokoban_v2.yaml (2M steps each, checkpoints every
# 200k). Runs seeds one after another; a finished seed is skipped and a partial one resumes from latest.pt
# (run_sweep.py adds --resume), so the arm can be spread over several gaps.
#
#   UNTIL=11:58 scripts/idlesafe_gpu.sh    # claim, run, and stop by 11:58 (checkpoint lost: < 200k steps)
#   DRY=1 scripts/idlesafe_gpu.sh          # print the commands only
# Stop by hand: pkill the sweep, then the trainer (patterns below); it resumes from the last 200k checkpoint.
set -u
cd "$(dirname "$0")/.."
CORES=${CORES:-22,23}
STOP=results/STOP_idlesafe
PAT="^$PWD/.venv/bin/python -m pushbench.training.train .*expB_idlesafe"
SWEEP_PAT='^\.venv/bin/python scripts/run_sweep\.py --config configs/experiments/expB_idlesafe'  # kill first,
# or the sweep would start the next seed after the trainer dies
CMD=(.venv/bin/python scripts/run_sweep.py --config configs/experiments/expB_idlesafe_sokoban_v2.yaml
     --algos double_dqn --seeds 0 1 2 --workers 1 --override train.device=cuda)
echo "+ ${CMD[*]}"
[[ -n ${DRY:-} ]] && exit 0
lease claim gpu drl "Exp B idle-safe Double DQN (3 seeds x 2M, resumable; this slot until ${UNTIL:-end})" \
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
systemd-run --user --scope --quiet -p MemoryMax=4G -p CPUQuota=200% \
  env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  nice -n 19 taskset -c "$CORES" "${CMD[@]}"
echo IDLESAFE_SLOT_DONE
