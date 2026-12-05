#!/bin/bash
# Copies finished run folders of one experiment back from Alpine into results/ (keeps best.pt and final.pt,
# skips latest.pt and periodic snapshots). BatchMode only. Holds a cpu-bg lease while copying.
#   cluster/alpine/pull.sh expB_idlesafe_sokoban_v2
set -euo pipefail
cd "$(dirname "$0")/../.."
EXP=${1:?usage: pull.sh <experiment prefix>}
lease quiet && { echo "QUIET MACHINE: not copying now"; exit 2; }
U=$(ssh -o BatchMode=yes alpine whoami)
lease claim cpu-bg drl "rsync $EXP results back from Alpine" --cores 1 --mem-gb 1 --pid $$ || { echo "LEASE REFUSED"; exit 3; }
trap 'lease release cpu-bg drl' EXIT
nice -n 19 rsync -a -e "ssh -o BatchMode=yes" --exclude 'latest.pt*' --exclude 'step_*.pt' \
  --include "${EXP}_*/***" --include "${EXP}_*.csv" --exclude '*' \
  "alpine:/projects/$U/drl/results/" results/
ls -d results/${EXP}_* && du -sh results/${EXP}_*
