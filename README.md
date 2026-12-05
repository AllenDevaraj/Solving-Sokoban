# pushbench

Benchmarking reinforcement-learning algorithms and automated reward design on
**Sokoban** (primary) and **PushPush** (secondary). Separate agents are trained per
game; the question is whether algorithm and reward-design effects hold in both.
Every run, including failures and negative results, is recorded: `LOG.md` (lab
notebook) and `results/registry.jsonl` (one record per run attempt).

**Scope as run:** the full comparison (7 methods, two reward designs) is on Sokoban (dataset `v2`).
PushPush was trained with two methods only (tuned PPO and Double DQN, shaped reward; see *PushPush* below);
the LLM reward-search arm (Eureka-style) is implemented and tested but was not run (needs an API key and
spend approval).

## Results (final, 2026-12-02)

Full report: `docs/site/index.html` (open in a browser; rebuilt by `scripts/build_site.py`).
Same protocol for every method: box-count curriculum + random rotations/reflections, hand-shaped reward,
2M steps, 3 seeds, best-validation checkpoint frozen and tested once; greedy success, ± 95% t-interval
over the 3 seed means.

**What was tuned, and where.** Each family's hyperparameters were tuned on one diagnostic only: 1-box
puzzles, 200k steps, seed 0. There Double DQN and PPO tied (final greedy val 0.22 vs 0.20). The recipe
(curriculum + rotations) was screened with Double DQN and PPO at 1M steps. The DQN failure modes reported
below (an early peak then decline, and looping) appear only at 2M steps on multi-box puzzles, and nothing
was tuned in that regime (epsilon schedule, n-step returns and reward scale were never swept). Read the
gap as a result for this protocol, not a general ranking of the algorithms.

| Method | Test in-range (300 unseen, 1-3 boxes) | 1 / 2 / 3 boxes | Boxoban (150) |
|---|---:|---:|---:|
| PPO | **47.8 ± 2.5%** | 87 / 37 / 19% | 0% |
| DQN | 10.1 ± 4.2% | 28 / 2.3 / 0.3% | 0% |
| Double DQN | 8.2 ± 3.9% | 23 / 1.7 / 0% | 0% |
| Double DQN + PER | 8.0 ± 6.8% | 24 / 0 / 0% | 0% |
| Dueling Double DQN | 7.9 ± 7.7% | 22 / 2.0 / 0% | 0% |
| Double + Dueling + PER | 5.6 ± 7.0% | 17 / 0 / 0% | 0% |
| Rainbow (see note) | 2.2% (t-interval -4.7 to 9.1) | 6.7 / 0 / 0% | 0% |

* **Rainbow failed in this setup, and the cause is not isolated.** It never got past 1-box puzzles on any
  seed. On the 1-box diagnostic (200k steps, shaped reward, greedy success on 100 validation puzzles, seed 0
  unless noted), Rainbow with any one component removed (noisy nets, C51, 3-step returns, PER or dueling)
  still scores 0-1% (LOG.md, 2026-12-01). Separately, adding C51 alone is enough to break the scalar learner
  it is built on, Double + Dueling + PER:

  | 1-box arm (200k, shaped reward) | seeds | best val | final val |
  |---|---:|---:|---:|
  | 1-box arm (200k, shaped reward) | seeds | best val | final val | train success |
  |---|---:|---:|---:|---:|
  | Double + Dueling + PER, lr 1e-4 | 3 | 15, 5, 7% | 5, 5, 4% | 15, 12, 13% |
  | + C51, support [-10, 40], lr 1e-4 | 3 | 1, 0, 1% | 1, 0, 1% | 3, 2, 3% |
  | Double + Dueling + PER, lr 5e-4 | 1 | 13% | 4% | |
  | + C51, support [-10, 40], lr 5e-4 | 1 | 0% | 0% | |
  | + C51, support [-2, 14] (fitted to the scalar values), lr 1e-4 | 1 | 0% | 0% | 5% |

  "Best" is the highest of 9 evaluations, so it is biased upward. With 3 seeds, the scalar learner is ahead
  of the C51 version on every seed and every measure, though both are low (final 4-5% vs 0-1%). C51's output
  stays close to its uniform start (largest atom probability 0.03-0.05 against 0.02 for uniform;
  `scripts/c51_probe.py`); the projection passes its unit tests, and full Rainbow solves two tiny puzzles
  (`scripts/rainbow_toy_check.py`), so there is no crash-level bug. Arms run with the sparse reward settle
  nothing, because plain Double DQN also scores 0% there at 200k steps.
* **Intervals.** With 3 seeds the t-interval is wide and can run below 0 (Rainbow). A bootstrap over seeds
  and puzzles (`scripts/ci_compare.py`) gives the same conclusions: PPO 42.7-53.3% vs 7.0-13.4% for DQN, the
  best value-based method; the DQN variants overlap, and so do sparse vs shaped Double DQN (10.0-18.8%
  vs 5.3-11.4%).
* Sparse reward instead of the shaped one: Double DQN 8.2% -> 14.2%, PPO 47.8% -> 44.6% (n=3, intervals overlap).
* **Idle-safe shaped reward (2026-12-05): Double DQN 8.2 ± 3.9% -> 11.0 ± 4.4% test in-range (n=3; sparse
  14.2 ± 7.0%); all intervals overlap, so no clear effect.** On validation it stopped the late decline (final
  9.0% vs 5.1%, mean of 3 seeds) but did not raise the peak (10.0% vs 8.9%), and every seed still peaked at
  200k, so the tested checkpoints are all from 200k (`results/expB_idlesafe_sokoban_v2_test_best.csv`). The
  idle reward explains the decline, not the low level. The shaped reward pays +0.03 to +0.05 for a move that
  changes nothing, more than the 0.01 step cost, the leading explanation for Double DQN's looping.
  `reward_kwargs: {shaping_gamma: 1.0}` (`configs/experiments/expB_idlesafe_sokoban_v2.yaml`) removes that
  idle reward and keeps the shaping's size, at the cost of exact policy invariance: with the learner's
  gamma at 0.99 the shaping is no longer potential-based in Ng et al.'s sense. Each step it adds a penalty of
  exactly 0.01 x the remaining push distance, so it changes the idle reward and the time pressure together.
  It is a test of the explanation, not a free fix. Prior evidence against the premise: in the 1M recipe
  screen (no curriculum), a 10x step cost (0.1, which also makes idle moves net negative) gave Double DQN
  no better peak (5.7% vs 7.0%), though it removed the late decline (final 4.2% vs 0.5%). An unclear
  result was predicted before the runs (LOG.md, 2026-12-05 12:50), and that is what came out.
* Larger 10x10 generated rooms: PPO 0.7%, all others 0%. Push-level A* solves 100% of all 550 test puzzles.
* Most failures are loops on still-solvable puzzles, not dead ends. Double DQN seed 0 on the in-range test:
  88.7% of episodes end at the move limit on a puzzle that is still solvable, and 76.5% of its moves have
  no effect (walking into a wall, or a blocked push).
* Per-run numbers: `results/expA_sokoban_v2_test_best.csv`, `results/expB_sokoban_v2_test_best.csv`;
  every decision and negative result: `LOG.md`.
* The 27 frozen checkpoints behind these numbers are a release download (see *Trained models* below);
  the other checkpoints (13 GB of intermediate snapshots and preliminary runs) are not published. The
  2026-12-05 runs (idle-safe, PushPush, Double DQN re-tune) are not in the release yet.

### PushPush (2026-12-05)

Same protocol as Sokoban (curriculum + rotations, shaped reward, 2M steps, 3 seeds, best-validation
checkpoint tested once), two methods only, trained on CU Alpine (`cluster/alpine/pushpush.sbatch`):

| Method | Test in-range (300 unseen, 1-3 boxes) | Larger 10x10 rooms (200) |
|---|---:|---:|
| PPO (tuned) | **50.7 ± 5.0%** | 1.5 ± 1.2% |
| Double DQN | 8.3 ± 5.8% | 0% |

The gap between PPO and Double DQN on Sokoban (47.8% vs 8.2%) shows up again on the second game. DQN,
Dueling, PER, Rainbow and the sparse reward were not run on PushPush. Per-run numbers:
`results/expA_pushpush_v1_test_best.csv`.

### Double DQN re-tune at 2M (running, 2026-12-05)

Tests whether the gap to PPO comes from Double DQN never being tuned at 2M multi-box. Thresholds and seeds
were fixed before any run (LOG.md, 2026-12-05 12:50). Stage 1 (seed 0, validation only) picked the longer
epsilon schedule (`eps_fraction` 0.5 instead of 0.2): best validation 11.0% vs 9.3% for the default, 10.0%
for 3-step returns and 6.0% for both, a margin within selection noise. Stage 2 tests it on three fresh
seeds; a mean of 28% or more on the in-range test would mean most of the gap is the protocol, 14% or less
that the gap survives this re-tune.

## Trained models

[Release `v1.0-results`](https://github.com/AllenDevaraj/Solving-Sokoban/releases/tag/v1.0-results):
`sokoban-checkpoints-v1.tar` (786 MB) holds the best-validation checkpoint of every Experiment A run
(7 methods x 3 seeds, shaped reward) and Experiment B sparse-reward run (Double DQN, PPO x 3 seeds),
plus `MODELS.csv` / `MODELS.json` listing each file's method, seed, reward, checkpoint step,
validation and test success, and SHA-256. Built by `scripts/pack_checkpoints.py`.

```bash
# from the repository root: files land at results/<run>/checkpoints/best.pt
curl -LO https://github.com/AllenDevaraj/Solving-Sokoban/releases/download/v1.0-results/sokoban-checkpoints-v1.tar
tar -xf sokoban-checkpoints-v1.tar
.venv/bin/python scripts/eval_test.py expA_sokoban_v2 --force     # re-runs the test evaluation
```

```python
import sys, torch
sys.path.insert(0, "scripts")
from eval_test import load_agent  # rebuilds the agent from the config stored in the checkpoint

agent, cfg, step, val = load_agent("results/expA_sokoban_v2_ppo_tuned_s0/checkpoints/best.pt", torch.device("cpu"))
act = agent.policy_fn()           # greedy policy used for every reported number
```

**PushPush rules used here:** Sokoban layout and goal (every box on a target), but a
pushed box slides until the next cell is a wall or another box. The player moves one
cell, pushes one box at a time, and targets do not stop a sliding box. (PushWorld was
built first by mistake and is archived in `archive/pushworld/`.)

## Setup

```bash
uv venv --python 3.12 .venv && uv sync --extra llm      # torch 2.11 + CUDA 12.8
.venv/bin/python -m pytest -n 8                          # full test suite
```

Datasets are committed as manifests under `datasets/`; rebuild (bit-identical) with
`python scripts/build_datasets.py --env all`.

## Layout

| Path | Contents |
|---|---|
| `pushbench/environments/` | Gymnasium envs sharing one interface (`base.py`), `sokoban.py`, `pushpush.py`, `vector.py` |
| `pushbench/rewards/` | sparse, hand-designed (potential-based shaping), generated (LLM code wrapper), read-only state views |
| `pushbench/reward_search/` | Eureka-style search: code sandbox, prompts, LLM client with cost logging, search loop |
| `pushbench/solvers/` | A* over the env transition model (optimality labels, solvability proofs, search baseline) |
| `pushbench/data/` | reverse-play generators (Sokoban, PushPush), D4 canonical keys, manifest I/O |
| `pushbench/agents/`, `training/`, `evaluation/` | DQN family, PPO, trainer, isolated evaluation |
| `datasets/` | raw sources (Boxoban) + `sokoban/v1`, `sokoban/v2`, `pushpush/v1` manifests |
| `archive/pushworld/` | out-of-scope PushWorld work, kept for the record |
| `configs/`, `scripts/`, `results/`, `checkpoints/`, `videos/` | experiment configs, entry points, outputs |

## Shared environment contract

* 4 actions: `UP=0, DOWN=1, LEFT=2, RIGHT=3`.
* Observation: `uint8 (4, 10, 10)` binary channels wall / target / box / player, padded with wall.
* `terminated` only on success, `truncated` only at the action limit, never both.
* `info`: `puzzle_id, is_success, steps, pushes, moved, pushed, reward_components`; on episode end
  `episode` with the full action string (for replay videos).
* Rewards are plug-ins (`make_reward("sparse" | "hand" | "generated:<file>", env_name, gamma)`).
* Seeds fully determine puzzle sampling; `reset(options={"puzzle_id": ...})` pins a puzzle.

## Datasets

| | train | val | test (tiers) |
|---|---:|---:|---|
| Sokoban `v2` (every result above) | 26,904 | 300 | 550: in_range 300, gen_large 100, boxoban_unfiltered 50, boxoban_medium 50, boxoban_hard 50 |
| PushPush `v1` (trained: tuned PPO + Double DQN) | 15,659 | 300 | 500: in_range 300, gen_large 200 |

* Sokoban `v2` is `v1` plus the boxoban_hard tier: train, val and the first 500 test puzzles are
  byte-identical to `v1`.

* **Sokoban in-range**: reverse-play rooms 7-8 x 7-8 (incl. walls), 1-3 boxes, optimal length >= 4;
  val/test stratified 100 per box count. **gen_large**: 10x10, 3-4 boxes. **Boxoban**: DeepMind's
  unfiltered/test, medium/valid and hard (10x10, 4 boxes; medium and hard are filtered to be hard for a
  trained agent, not for search).
* **PushPush**: reverse play adapted to sliding (un-slide a box resting against a wall/box), same room
  sizes and box counts as Sokoban; **gen_large** 10x10 with 3 and 4 boxes (100 each). Every PushPush
  puzzle passed the A* filter, so there is no search-hard PushPush tier (logged limitation).
* Every puzzle is labelled by A* (move-optimal; admissible, consistent heuristics) with
  `opt_len`, `length_bucket` (short <= 10 < medium <= 20 < long), and solver effort. All 1,050 test
  puzzles (550 Sokoban, 500 PushPush) have proven optimal lengths.
* No layout crosses splits up to rotation/reflection (keys also normalise the player within its
  reachable region). Checked in
  `tests/test_data_splits.py`. `MANIFEST.json` records seeds, settings, source commits and SHA-256s.

## Rewards

* **Sparse**: 1 on success, else 0.
* **Hand-designed**: `10*[success] - 0.01 + (gamma*Phi(s') - Phi(s))`. Sokoban
  `Phi = -min-cost assignment of boxes to targets` using wall-aware push distances; PushPush
  uses the same assignment with Manhattan distance (push distances are not meaningful with sliding).
  Both potentials are exactly 0 at success; `Phi(terminal) := 0` explicitly; on truncation the real
  next-state potential is used because learners bootstrap from it. Unreachable positions get a
  bounded penalty (`max finite distance + 2`). Telescoping is verified in `tests/test_reward_hand.py`.
* **Eureka-style**: see `pushbench/reward_search/` and `docs/reward_search.md`.

## Reference baselines

Push-level A* (`pushbench/solvers/push_solver.py`: walking collapsed into one BFS per node, Hungarian
lower bound, dead-square and freeze-deadlock pruning; move-optimal) with a 50k node budget and action
limit 120 (`scripts/run_search_baseline.py`): **100% of every test tier in both games**, median 0.03-0.05 s
per Boxoban puzzle. The original move-level A* (`--solver move`) left 28-30% of Boxoban unresolved at
the same budget. Search uses the transition model at inference and is reported separately from RL.
