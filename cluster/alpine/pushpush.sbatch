#!/bin/bash
# Experiment A on PushPush (the README's second game; zero runs until now): tuned PPO and Double DQN, seeds
# 0-2, 2M steps each, same recipe as Sokoban (curriculum + rotations, shaped reward), all 6 runs in parallel
# on one 48 GB RTX PRO 6000 slice. configs/experiments/expA_pushpush_v1.yaml. Finished runs are skipped and
# partial ones resume. Seed 0 doubles as the check that learning happens at all (no PushPush pilot was run).
#   cd /projects/$USER/drl && sbatch cluster/alpine/pushpush.sbatch
#SBATCH --job-name=drl_pushpush
#SBATCH --account=ucb-general
#SBATCH --partition=artxpro6000
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:rtx_pro_6000_2g.48gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=results/slurm/%x_%j.out
set -euo pipefail
cd "/projects/$USER/drl"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
date; hostname
.venv/bin/python -c "import torch; print('device', torch.cuda.get_device_name(0), 'torch', torch.__version__)"
.venv/bin/python scripts/run_sweep.py --config configs/experiments/expA_pushpush_v1.yaml \
  --algos ppo_tuned double_dqn --seeds 0 1 2 --workers 6 --override train.device=cuda checkpoint.every=200000
# frozen best-validation checkpoints, tested once on the PushPush test split (CPU, after training)
.venv/bin/python scripts/eval_test.py expA_pushpush_v1 --device cpu
date
