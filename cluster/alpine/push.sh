#!/bin/bash
# Copies the code, configs and datasets to Alpine (/projects/<user>/drl), without venv, git, results,
# checkpoints or archives. Never deletes anything on Alpine (no --delete: results/ there holds running jobs'
# output). Uses the open ControlMaster connection only (BatchMode: never prompts; if it would,
# the connection is gone and only the user can log in again). Holds a cpu-bg lease while copying.
#   cluster/alpine/push.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
lease quiet && { echo "QUIET MACHINE: not copying now"; exit 2; }
U=$(ssh -o BatchMode=yes alpine whoami)
lease claim cpu-bg drl "rsync code + datasets to Alpine" --cores 1 --mem-gb 1 --pid $$ || { echo "LEASE REFUSED"; exit 3; }
trap 'lease release cpu-bg drl' EXIT
# the laptop's exact package versions, minus the project itself (installed editable by setup.sh)
uv pip freeze --python .venv/bin/python | grep -v -i -E '^(-e |pushbench)' > cluster/alpine/requirements.txt
ssh -o BatchMode=yes alpine "mkdir -p /projects/$U/drl/results/slurm"
nice -n 19 rsync -a -e "ssh -o BatchMode=yes" \
  --exclude .venv --exclude .git --exclude results --exclude release --exclude checkpoints --exclude videos \
  --exclude archive --exclude '*.pt' --exclude __pycache__ --exclude .pytest_cache --exclude .nitpick \
  --exclude 'docs/site/*.mp4' \
  ./ "alpine:/projects/$U/drl/"
ssh -o BatchMode=yes alpine "du -sh /projects/$U/drl; ls /projects/$U/drl"
