#!/bin/bash
# Experiment B idle-safe arm on Alpine: Double DQN, seeds 0-2 in parallel on one 48 GB RTX PRO 6000 slice
# (each run uses < 1 GB VRAM and ~2 CPU threads). Same code and config as the laptop
# (configs/experiments/expB_idlesafe_sokoban_v2.yaml); finished seeds are skipped and partial ones resume.
#   cd /projects/$USER/drl && sbatch cluster/alpine/idlesafe.sbatch
#SBATCH --job-name=drl_idlesafe
#SBATCH --account=ucb-general
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:rtx_pro_6000_2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=results/slurm/%x_%j.out
set -euo pipefail
cd "/projects/$USER/drl"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
date; hostname
.venv/bin/python -c "import torch; print('device', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'cuda', torch.version.cuda)"
.venv/bin/python scripts/run_sweep.py --config configs/experiments/expB_idlesafe_sokoban_v2.yaml \
  --algos double_dqn --seeds 0 1 2 --workers 3 --override train.device=cuda
date
