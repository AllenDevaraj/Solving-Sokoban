# Running pushbench on CU Alpine

Same code, configs and pinned packages as the laptop; results come back with `pull.sh`.

1. `cluster/alpine/push.sh` (laptop): copies code, configs and datasets to `/projects/<user>/drl` over the
   open ssh connection (BatchMode only; it never prompts), and pins the laptop's package versions into
   `cluster/alpine/requirements.txt`. Never deletes anything on Alpine.
2. Once: `sbatch -p acompile --qos=compile -A ucb-general -t 01:00:00 -c 4 --mem=16G --wrap "bash cluster/alpine/setup.sh"`
   (uv, Python 3.12, torch 2.11.0+cu128).
3. Jobs (one 2g.48gb RTX PRO 6000 MIG slice each; the account allows 4 per user, shared by all projects):
   * `idlesafe.sbatch`: Experiment B idle-safe Double DQN, 3 seeds.
   * `pushpush.sbatch`: Experiment A on PushPush, tuned PPO + Double DQN, 3 seeds, then the test evaluation.
   * Test evaluation of a finished experiment on CPU:
     `sbatch -p acpu --qos=cpu-normal -A ucb-general -c 4 --mem=8G -t 01:00:00 --output=results/slurm/%x_%j.out --job-name=drl_eval --wrap ".venv/bin/python scripts/eval_test.py <experiment>"`
4. `cluster/alpine/pull.sh <experiment>` (laptop): copies the run folders back, without the large resume
   checkpoints.
