# pushbench

Benchmarking reinforcement-learning algorithms and automated reward design on
**Sokoban** (primary) and **PushPush** (secondary). Separate agents are trained per
game; the question is whether algorithm and reward-design effects hold in both.
Every run, including failures and negative results, is recorded: `LOG.md` (lab
notebook) and `results/registry.jsonl` (one record per run attempt).

**Scope as run:** all training and results are on Sokoban (dataset `v2`). PushPush is fully
implemented (env, generator, dataset, A* baseline) but was not trained; the LLM reward-search arm
(Eureka-style) is implemented and tested but was not run (needs an API key and spend approval).

## Results (final, 2026-12-02)

Full report: `docs/site/index.html` (open in a browser; rebuilt by `scripts/build_site.py`).
Same recipe for every method (box-count curriculum + random rotations/reflections), 2M steps,
3 seeds, best-validation checkpoint frozen and tested once; greedy success, ± 95% t-interval.

| Method | Test in-range (300 unseen, 1-3 boxes) | 1 / 2 / 3 boxes | Boxoban (150) |
|---|---:|---:|---:|
| PPO | **47.8 ± 2.5%** | 87 / 37 / 19% | 0% |
| DQN | 10.1 ± 4.2% | 28 / 2.3 / 0.3% | 0% |
| Double DQN | 8.2 ± 3.9% | 23 / 1.7 / 0% | 0% |
| Double DQN + PER | 8.0 ± 6.8% | 24 / 0 / 0% | 0% |
| Dueling Double DQN | 7.9 ± 7.7% | 22 / 2.0 / 0% | 0% |
| Double + Dueling + PER | 5.6 ± 7.0% | 17 / 0 / 0% | 0% |
| Rainbow | 2.2 ± 6.9% | 6.7 / 0 / 0% | 0% |

* Sparse reward instead of the shaped one: Double DQN 8.2% -> 14.2%, PPO 47.8% -> 44.6% (n=3, intervals overlap).
* Larger 10x10 generated rooms: PPO 0.7%, all others 0%. Push-level A* solves 100% of all 550 test puzzles.
* Most failures are loops on still-solvable puzzles, not dead ends (Double DQN: 89% of episodes, 76% no-op moves).
* Per-run numbers: `results/expA_sokoban_v2_test_best.csv`, `results/expB_sokoban_v2_test_best.csv`;
  every decision and negative result: `LOG.md`.
* The 27 frozen checkpoints behind these numbers are a release download (see *Trained models* below);
  the other checkpoints (13 GB of intermediate snapshots and preliminary runs) are not published.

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
| `datasets/` | raw sources (Boxoban) + `sokoban/v1`, `pushpush/v1` manifests |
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

## Datasets (`v1`)

| | train | val | test (tiers) |
|---|---:|---:|---|
| Sokoban | 26,904 | 300 | 500: in_range 300, gen_large 100, boxoban_unfiltered 50, boxoban_medium 50 |
| PushPush | 15,659 | 300 | 500: in_range 300, gen_large 200 |

* **Sokoban in-range**: reverse-play rooms 7-8 x 7-8 (incl. walls), 1-3 boxes, optimal length >= 4;
  val/test stratified 100 per box count. **gen_large**: 10x10, 3-4 boxes. **Boxoban**: DeepMind's
  unfiltered/test and medium/valid (10x10, 4 boxes; medium is filtered to be hard for a trained agent).
* **PushPush**: reverse play adapted to sliding (un-slide a box resting against a wall/box), same room
  sizes and box counts as Sokoban; **gen_large** 10x10 with 3 and 4 boxes (100 each). Every PushPush
  puzzle passed the A* filter, so there is no search-hard PushPush tier (logged limitation).
* Every puzzle is labelled by A* (move-optimal; admissible, consistent heuristics) with
  `opt_len`, `length_bucket` (short <= 10 < medium <= 20 < long), and solver effort. All 1,000 test
  puzzles have proven optimal lengths.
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
