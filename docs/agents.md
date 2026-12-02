# Learning algorithms, trainer and evaluation

All learners are implemented in this repository (PyTorch 2.11) so every component
the plan names is present, switchable, and unit-tested. Nothing is inherited from a
library whose "DQN" may silently lack Double DQN or Rainbow parts.

## Components

| File | What it provides |
|---|---|
| `pushbench/agents/networks.py` | Shared conv torso (3×conv3×3, 64 ch, ReLU) → Linear(·→256) → head. Q head, dueling head (V + A − mean A, shared hidden layer), C51 head (51 atoms, softmax after dueling aggregation), factorised-Gaussian `NoisyLinear` (mean weights in `eval()`), PPO actor-critic (orthogonal init). |
| `pushbench/agents/replay.py` | Uniform circular buffer (uint8 obs/next_obs, n-step return, bootstrap discount); proportional PER with sum/min segment trees, stratified sampling, IS weights normalised by the buffer-wide max; per-env `NStepAccumulator`. |
| `pushbench/agents/dqn.py` | One DQN-family agent with independent flags `double`, `dueling`, `prioritized`, `n_step`, `distributional`, `noisy`; C51 categorical projection. |
| `pushbench/agents/ppo.py` | Clipped PPO + GAE, value clipping, entropy bonus, advantage normalisation, linear LR annealing. |
| `pushbench/training/train.py` | CLI and `run_training(config, run_dir)` API, config merging, logging, checkpoints, resume. |
| `pushbench/evaluation/evaluate.py` | Held-out evaluation (each puzzle once, deterministic policy, fixed action limit) and the seeded random-policy baseline. |

### Terminal and truncation handling
Each stored transition is `(obs, a, R, next_obs, discount)` with
`R = Σ_{j<k} γ^j r_j` and `discount = γ^k`, or `0` if the window reached a solved
state. A time-limit truncation **does** bootstrap: the window is flushed with the true
final observation (`info["final_obs"]` from `SyncVectorEnv`) and `discount = γ^k`.
PPO folds `γ·V(final_obs)` into the reward of a truncated step; a solved step gets no
bootstrap; GAE never crosses an episode boundary.

### Presets (`configs/algos/`)

| Preset | double | dueling | PER | n-step | C51 | noisy |
|---|---|---|---|---|---|---|
| `dqn` | | | | 1 | | |
| `double_dqn` | ✓ | | | 1 | | |
| `dueling_double_dqn` | ✓ | ✓ | | 1 | | |
| `double_dqn_per` | ✓ | | ✓ | 1 | | |
| `double_dueling_per` (three-component combination, not Rainbow) | ✓ | ✓ | ✓ | 1 | | |
| `rainbow` | ✓ | ✓ | ✓ | 3 | ✓ | ✓ |
| `ppo` | on-policy actor-critic | | | | | |

Default hyper-parameters (starting points, not tuned): γ 0.99; DQN family Adam lr 1e-4
(eps 1.5e-4), batch 64, buffer 200k, learning starts 10k transitions, one gradient step
per 4 transitions, hard target update every 2000 gradient steps, grad-norm clip 10,
ε 1→0.05 over the first 20 % of the budget (ε = 0 with noisy nets), PER α 0.6
(Rainbow 0.5) and β 0.4→1 over the budget, C51 51 atoms on `env.value_range`
unless `algo.v_min/v_max` are set, 8 parallel envs. PPO lr 2.5e-4 (annealed), 16 envs ×
128 steps, 4 epochs × 4 minibatches, clip 0.1, GAE λ 0.95, entropy 0.01, value 0.5,
grad-norm clip 0.5.

**Capacity.** The conv torso and hidden layer are identical for every method. Dueling
adds one value head (257 parameters). Noisy layers carry a σ for every weight, so
Rainbow has about twice the fully-connected parameters (e.g. 1.35 M vs 0.65 M on 5×7
inputs); `system.json` records each run's count.

### Budget accounting
Budgets are environment transitions summed over parallel envs. After `t` transitions a
DQN agent has done `floor((t − learning_starts)/train_freq + 1) · gradient_steps`
updates, whatever the number of envs (tested). PPO consumes whole rollouts and stops
before it would exceed the budget (e.g. 999,424 of 1,000,000 with 16×128); the actual
count is in `summary.json`.

## Running

```bash
python -m pushbench.training.train --config configs/experiments/pilot_sokoban_v1.yaml \
    --algo double_dqn --override train.seed=1 [--run-name NAME] [--resume]
```

Per-type overrides go under `algo_by_type: {dqn: {...}, ppo: {...}}` in an experiment
file; `algo:` overrides apply to every preset.

From Python (e.g. a reward-search worker):
```python
from pushbench.training.train import run_training
summary = run_training(experiment_dict, run_dir=Path("results/eureka/cand_03"), algo="double_dqn")
```
It returns final/best validation success, best step, env steps, gradient updates,
wall-clock, eval curve, and mean per-episode reward components.

### Outputs (`results/<run_name>/`)
* `config.yaml`: the fully resolved config. `system.json`: versions, GPU, CPU count,
  git commit, parameter count. No hostname is stored.
* `metrics.jsonl` records:
  * `train_episode`: every training episode, with `components` (per-episode sums of
    `info["reward_components"]`);
  * `train`: windowed aggregates and learner stats;
  * `eval`: validation summary plus `train_episodes_since_eval`,
    `train_success_since_eval` and `train_components_mean` over training episodes
    since the previous eval;
  * `checkpoint`, `resume` and `final`.
* `eval/step_*.jsonl`: per-puzzle records (id, tier, success, steps, pushes, actions).
* `checkpoints/`: `step_*.pt`, `best.pt` (highest validation success, earliest on ties),
  `final.pt`, and `latest.pt` (full trainer state for resume).
* `summary.json` (`status: "completed"`) and `tb/` (TensorBoard).
* **Failed runs are logged too.** If training raises, is interrupted, or setup fails
  (bad config, missing data), `failure.json` and `summary.json` are written with
  `status` (`failed` or `interrupted`), the error and traceback, the steps,
  gradient updates and episodes reached, the eval curve so far, and the resolved
  config. A `failed`/`interrupted` record is also added to `metrics.jsonl` when the
  logger exists. The exception is then re-raised so callers see the failure.

### Resume
`latest.pt` stores the model, target net, optimizer, counters, Python/NumPy/torch/CUDA
RNG states, each env's puzzle-sampling RNG state, and the eval history. Episodes that
were in progress are restarted. Replay is not saved by default
(`train.save_replay: true` saves it for an exact resume). Without it, a DQN agent
pauses updates while it refills `learning_starts` transitions, then continues on
schedule with no catch-up burst. The refill transitions count towards the budget.

## Evaluation protocol
`evaluate()` builds its own env instances, pins each slot to a puzzle with
`reset(options={"puzzle_index": i})`, and runs every puzzle exactly once with the greedy
policy: argmax Q with ε = 0 and noise off, or argmax π for PPO (`eval_sample: true`
switches PPO to sampling). It uses the sparse reward and touches no replay, optimizer or
counter. Results are identical across evaluation batch sizes (tested).

## Verification (tests/test_agents_*.py, CPU, ~30 s)
* Dueling output equals V + A − mean A, and mean_a Q = V.
* Noisy layers are deterministic in eval mode and resample only on `reset_noise`.
  Greedy actions are reproducible and the training mode is restored afterwards.
* Double-DQN target on hand-built fixed-Q nets: the online argmax picks the action and
  the target net evaluates it. The vanilla DQN case is checked too, and terminal
  transitions get no bootstrap.
* C51 projection: hand cases (mid-atom split, exact-atom terminal, clamping), mass
  conservation, and mean preservation without clamping.
* PER: sum-tree prefix search; sampling frequencies match p/Σp within 0.01; IS weights
  equal (p_min/p)^β; new transitions get max priority; trees stay consistent after
  wraparound.
* n-step: a two-env scenario with a 3-step window, a terminal flush and a truncation
  with final-obs bootstrap matches hand-computed returns and discounts.
* The update schedule is independent of the number of envs.
* PPO: GAE matches a hand computation across an episode boundary. In a rollout,
  truncation adds γ·V(final_obs) and termination adds nothing.
* Checkpoint round trip gives identical greedy actions and network outputs (Rainbow,
  three-component combination, PPO). Resume continues counters with and without saved
  replay. With replay the update count equals an uninterrupted run's.
* Evaluation covers every puzzle once, is deterministic across batch sizes and leaves
  the agent untouched. A scripted optimal plan is recorded exactly.
* Reward components: per-episode sums equal the return under the sparse reward, and
  the eval-record means match the episodes since the last eval.
* End-to-end: Double DQN and PPO each solve a 1-box corridor (optimal 4 moves)
  greedily in 4 moves within 30k transitions on CPU. Checked on seeds 0–3.

## Measured throughput (RTX 4070 Laptop GPU, 20k-step smoke runs, default network)

PushWorld was later dropped from scope (the second game is now PushPush), but the
PushWorld column below was measured before that change.

| Preset | Inline 5×7 Sokoban (sps) | v1 Sokoban 10×10, hand reward (sps) | v1 PushWorld 14×14, hand reward (sps) |
|---|---|---|---|
| dqn | 2635 | | |
| double_dqn | 2595 | 2867 | 1641 |
| dueling_double_dqn | 2222 | | |
| double_dqn_per | 2034 | | |
| double_dueling_per | 1846 | | |
| rainbow | 1243 | 1628 | 904 |
| ppo | 9194 | 7045 | 3702 |

Rates include env stepping, learning, TensorBoard and periodic evaluation. Early in
training the rate is higher because updates have not started. At these rates 1M
transitions take about 6–18 min per DQN-family run and 3–5 min per PPO run.
