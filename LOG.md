# Lab notebook

Chronological, append-only record of decisions, runs, failures and negative results.
Machine-readable run records (every attempt, including crashes) are in
`results/registry.jsonl`; per-run details are in `results/<run>/`.

## 2026-12-01

- **Setup.** Project at `~/Desktop/drl`, package `pushbench`, Python 3.12, torch 2.11+cu128,
  RTX 4070 Laptop (8 GB), 24 CPU threads.
- **Environments.** Shared Gymnasium contract (`pushbench/environments/base.py`). Sokoban env
  4.2 µs/step.
- **Mistake, corrected.** I first built PushWorld as the second game (from the written plan).
  The user clarified the second game is **PushPush** (a friend covers PushWorld) and that
  **Sokoban is the main focus**. PushWorld code, data and tests were moved to
  `archive/pushworld/` (not used by any experiment). Negative/neutral facts from that work are
  kept below for the record.
  - PushWorld adapter replayed all 223 official level 1-4 human solutions; reference step 10-30 µs.
  - A* (50k expansions) solved 97.6% of the PushWorld v1 test set; 12 budget-outs.
- **PushPush rules (user decision).** Sokoban layout and goal (every box on a target), but a pushed
  box slides until the next cell is a wall or another box; the player moves one cell; one box per
  push; targets do not stop boxes. (Demaine's PushPush has an exit goal instead; not used.)
- **Sokoban data v1.** Reverse-play generator, 40,000 raw attempts -> 28,394 solved with opt len >= 4;
  890 duplicates removed (D4 + player-region canonical keys). Splits 26,904 / 300 / 500.
  Generated puzzles are short: in-range median optimal length 6 (1 box), 11 (2), 14 (3).
  This is a known limitation of max-displacement reverse play.
- **Sokoban A* baseline** (50k expansions, action limit 200): in_range 1.000, gen_large 0.95,
  boxoban_unfiltered 0.70 (15 unresolved), boxoban_medium 0.74 (13 unresolved). All failures are
  budget-outs, not proofs.
- **Agent smoke results (from the agent-building pass, not benchmark results).** On 3 tiny inline
  puzzles with the *sparse* reward and default lr, Double DQN solved only 2/3 by 80k transitions;
  Rainbow solved 3/3. Logged as an early sign that sparse reward is hard for plain Double DQN.
- **Throughput (20k-step GPU smoke, transitions/s).** dqn 2635, double_dqn 2595-2867,
  dueling 2222, PER 2034, dueling+PER 1846, rainbow 1243-1628, ppo 7045-9194.
- **Fix.** Hand reward logged `potential` (= Phi(s')) as a per-step component; its per-episode
  sum is meaningless (~ -670). Removed from components; shaping term still logged.
- **PushPush implemented** (`pushbench/environments/pushpush.py`), sliding + Sokoban goal. PushWorld moved to
  `archive/pushworld/` (code, vendored reference, data, tests, configs, baseline results).
- **PushPush data v1.** Reverse play adapted to sliding (a reverse push un-slides a box that is resting
  against a wall/box back to the player's cell). 60,000 small + 4,000 large raw attempts:
  generator found no box-off-target state in 36,976 small / 3,349 large attempts (62% / 84% rejected);
  6,058 kept puzzles had optimal length < 4 and were rejected; 0 A* failures at 300k expansions;
  707 duplicates removed. Splits 15,659 / 300 / 500 (in_range 300 stratified by 1-3 boxes,
  gen_large 200: 10x10 with 3 and 4 boxes). Optimal length medians: 5 / 9 / 12 (1/2/3 boxes),
  gen_large 14.5 / 17. **Limitation:** every PushPush puzzle passed an A* filter, so there is no
  "hard for search" PushPush tier (unlike Boxoban for Sokoban); A* solves 500/500 at 50k expansions.
- **A* heuristic for PushPush** is only "boxes off target" (+ corner deadlocks). Wall-aware push distances
  are not admissible with sliding (other boxes act as stoppers). Verified optimal vs BFS in tests.
- **Bug found and fixed (reward sandbox).** NumPy array methods (`.sum`, `.min`) import NumPy
  submodules through the caller's builtins; the restricted builtins had no `__import__`, so any
  generated reward using `arr.sum()` crashed with `KeyError: '__import__'`. Added an import hook
  that only admits numpy/math/collections (generated code still cannot import or name `__import__`).
- **Sokoban A* baseline re-run at action limit 120** (matches RL training/eval limit); identical
  numbers to the limit-200 run (optimal plans are <= 111 moves). Old files in `results/baselines/superseded/`.
- **Pilot throughput problem.** 4 concurrent runs on the one GPU ran at ~430 transitions/s each
  (~1.7k/s total) versus ~2.9k/s for one run alone: GPU time-slicing across processes is slower
  than running one at a time. (CUDA MPS would help but would touch the fragile NVIDIA setup; not done.)
- **Sokoban pilot, first results (negative so far).** At 100k transitions with the hand reward,
  DQN / Double DQN / Dueling Double DQN reach only 0.7-2% greedy validation success (300 val puzzles),
  with 1-6.5% success on epsilon-greedy training episodes. Most episodes time out at 120 steps.
  Note: with Phi <= 0 the shaping term pays (1-gamma)|Phi| per step even when nothing moves
  (mean shaping per episode ~ +6); this is standard PBRS and policy-invariant, but it is a large
  dense signal relative to the step cost.
- **User: "Drop pushworld for now, focus more on Sokoban."** PushWorld already archived; Sokoban is the
  main study; PushPush is secondary.
- **Failure analysis tool** (`pushbench/evaluation/failures.py`, `scripts/analyse_failures.py`). For each
  failed eval episode, A* (sound pruning) on the final state decides *proven deadlock* vs *timeout while
  still solvable* vs *unknown*; for deadlocks, binary search over the trajectory finds the first fatal
  action (unsolvability is monotone along a trajectory). Also logs no-op and state-revisit fractions.
- **Finding (DQN pilot, seed 0, 100k, greedy eval on 300 val):** success 1.3%, proven deadlock 7.3%,
  timeout-while-solvable 91.3%; 79% of actions are no-ops and 97% of steps revisit a state. The greedy
  policy mostly walks into a wall forever (deterministic env + deterministic policy => an argmax no-op
  repeats until the limit). Deadlocks happen early (median fatal step 2.5) and always by a push.
- **Sokoban v2 dataset** = v1 + `boxoban_hard` tier (50 levels from Boxoban hard, separate RNG). Rebuilt
  from scratch: train/val SHA-256 identical to v1 and the first 500 test lines byte-identical to v1,
  confirming the builder is reproducible. All 50 hard levels have A*-proven optimal lengths
  (median 58.5, max 96 moves); A* at 50k expansions solves 72% of them (14 unresolved) - "hard"
  Boxoban means hard for trained agents, not for search.
- **Mistake, fixed:** the baseline script's output name lacked the dataset version, so the v2 run
  overwrote the v1 Sokoban baseline file. A* is deterministic and v2 test is a superset of v1, so no
  information was lost; files are now named `<env>_<dataset>_<split>_astar<budget>`.
- **Sokoban pilot complete (21/21 runs, 0 crashes; `results/pilot_sokoban_v1_summary.md`).** Final greedy
  validation success at 100k transitions, mean over 3 seeds: DQN 1.2%, Double DQN 1.1%, Dueling Double
  DQN 0.7%, Double DQN+PER 0.1%, Double+Dueling+PER 0.0%, Rainbow 0.0%, PPO 0.0% (PPO's sampled
  training episodes succeed 4.3%, the highest of all, but its argmax policy solves none). **Negative
  result: at this budget no method learns Sokoban; rankings are noise.** The PER-based methods are
  lowest; worth checking whether that is an implementation issue or just early-training behaviour.
- **Project page** published as a private artifact (https://claude.ai/artifact/6MPYnNbCECcpPwti643oxy);
  built by `scripts/build_site.py` from `docs/site/template.html` + current results. GIF replays in `videos/`
  (`scripts/make_replays.py`).
- **1-box diagnostic (200k transitions, seed 0, hand reward).** Double DQN *does* learn: greedy val
  success 0 -> 3% (75k) -> 13% (100k) -> 21% (125k) -> 30% (175k) -> 22% (200k); training-episode
  success 44%. So the pipeline learns; the pilot's near-zero scores are a budget/difficulty problem.
  **PPO does not learn** with the default preset: greedy val 0% throughout, training success flat at
  ~10%, entropy stays at 1.34-1.37 (max 1.386), approx-KL ~5e-4, only 1,488 updates in 200k steps.
  PPO did solve the tiny corridor puzzle in the unit test, so this looks like under-tuning, not a bug;
  a documented 6-variant PPO tuning sweep on the 1-box task is running (each ~30 s).
- **PER implementation issue (found from the pilot).** IS weights were divided by the largest weight
  over the *whole buffer* (Schaul et al.; OpenAI baselines), which is set by the lowest-priority
  transition. With priorities |TD|+1e-6, near-zero TD errors make that normaliser huge, shrinking every
  update (pilot PER runs: loss ~5e-5, grad-norm ~5e-4 vs ~1e-2 without PER). Unit test reproduces a
  >1000x shrink. Added `per_weight_norm: batch` (divide by the batch max, as Dopamine's Rainbow does)
  and logging of the mean IS weight (`is_weight_mean`). The pilot PER/Rainbow numbers were produced with
  buffer normalisation and are kept as-is in the record.
- **PPO tuning sweep (1-box, 200k, seed 0; greedy val / sampled val at the end).** default 0.00/–;
  lr 1e-3 0.01/–; lr 1e-3 + grad-clip 10 0.00/–; 8 epochs x 8 minibatches 0.02/0.14; lr 1e-3 + ent 0.001
  0.00/0.15; lr 1e-3 + 8x8 + clip 0.2 0.12/0.36; **lr 1e-3 + 8x8 + clip 0.2 + ent 0.001 0.20/0.38 (selected,
  `configs/algos/ppo_tuned.yaml`)**. Lesson: the default PPO preset made almost no policy change per
  update (KL ~1e-5..1e-4); more epochs and a larger clip were needed. The pilot's PPO used the default
  preset, so its 0% is partly a tuning failure. Tuning budget used: 7 runs x 200k = 1.4M transitions;
  the DQN family will be given a comparable budget before the main runs.
- **Secondary "behaviour-policy" evaluation added** (epsilon 0.05 for the DQN family, sampling for PPO;
  private seeded RNG; never used for checkpoint selection). For tuned PPO it roughly doubles success
  (0.20 -> 0.38), confirming that deterministic argmax loops cost a lot.
- **PER diagnostic confirms the collapse (Sokoban, 40k steps, seed 0; mean IS weight / grad norm at 40k).**
  buffer-max: 0.003 / ~0 (falls from 1.0 at 10k to 0.016 at 15k); batch-max: 0.17 / 0.012;
  Double DQN without PER: 1.0 / 0.023. **Decision:** the PER presets (double_dqn_per,
  double_dueling_per, rainbow) now use `per_weight_norm: batch`. Pilot PER numbers (buffer-max) stay in
  the record as a negative result of that implementation choice.
- **User: "we're not trying to find solutions by brute force; use proper algorithms so we don't time
  out."** The move-level A* baseline expanded every walking step and ran out of budget on 28-30% of
  Boxoban puzzles. Replaced by a **push-level A*** (`pushbench/solvers/push_solver.py`): nodes are states
  after a push, one BFS per node gives walking costs, edges cost walk + 1 (exactly move-optimal);
  Hungarian lower bound on lone-box push distances (Sokoban) / boxes-off-target (PushPush); sound
  pruning of dead squares, PushPush corners and freeze deadlocks (recursive, incl. 2x2 blocks).
  **Result at the same 50k-expansion budget: 100% of all 1,050 test puzzles in both games**
  (Sokoban: in_range/gen_large/Boxoban unfiltered/medium/hard all 1.000; medians 0.03-0.05 s on
  Boxoban, max 1.8 s), every length equal to the proven optimum, every plan replays to success.
  Tests: optimality vs BFS and pruning soundness vs BFS on 120 random (often deadlocked) states per
  game. Failure analysis now uses this solver too (same verdicts on the pilot DQN eval, faster).
  The old move-level results are kept (`*_astar50000.*`; new files `*_pushastar50000.*`).
- **Shared training recipe added (default off; same for every algorithm, so the 7-way comparison stays
  fair).** Evidence that the bottleneck is not only budget: on the 2M probe tuned PPO climbs 0 -> 33%
  greedy val and is still rising, Double DQN is ~8% at 500k; in the pilot failure analysis 91% of
  failures are timeouts on solvable puzzles and 79% of moves are no-ops; 1-box puzzles are learned fast
  (Double DQN 30% val by 175k). Two options:
  (1) `env.augment_d4: true` - each *sampled* training reset applies a random rotation/reflection
  (`pushbench/environments/augment.py`; id suffix `@d4<k>`; explicit-puzzle resets, i.e. evaluation,
  are never augmented). Splits are already deduplicated up to D4, so augmented training puzzles never
  coincide with val/test. Tested: all 8 transforms keep the A* optimal length on sampled train puzzles
  of both games; every train puzzle (max 8x8) fits 10x10 in every orientation.
  (2) `curriculum: {enabled: true, key: n_boxes, levels: [1,2,3], threshold: 0.5, window: 200}`
  (`pushbench/training/curriculum.py`) - start on 1-box puzzles, unlock the next box count when rolling
  train success over the last 200 episodes of the newest level reaches 0.5; sample uniformly over
  unlocked levels, then over puzzles (no forgetting of earlier levels). Unlocks are logged as
  `type: "curriculum"` records, train records carry `curriculum_level`, state is checkpointed.
  Validation is always the full val set. Train counts per level (Sokoban v2): 6,264 / 12,430 / 8,210.
  Default runs are unchanged (same RNG draws, same configs); 12 new tests, 109 total passing.
  **Planned screen** (`scripts/recipe_screen.sh`, starts after the DQN tuning sweep):
  {base, d4, cur, d4cur} x {Double DQN, tuned PPO} x 2 seeds x 1M steps on full Sokoban v2.

## 2026-12-01 17:30 - Budget probe result (2M steps, seed 0, Sokoban v2 val 300; greedy / sampled)
- **Tuned PPO: still rising at 2M.** 0% (100k) -> 7% / 22% (1M) -> **33% / 48% (2M)**; train success 46%.
  3,979 sps (8.5 min). Gains doubled between 1.2M and 2M, so 1M would understate PPO.
- **Double DQN: gets worse with more steps (negative result).** Best 8.3% / 15.7% at 400-500k, which is
  exactly when epsilon reaches its 0.05 floor (eps_fraction 0.2 x 2M = 400k); then declines to 0% / 2.7%
  at 2M. Train success falls with it, 18% -> 5%. Q mean rises to ~8.9 then flattens; TD loss -> 0.002.
  1,606 sps (21 min).
- **No-op share in greedy val episodes** (moves that change nothing): Double DQN 0.71-0.80 at every
  checkpoint; PPO 0.84 (500k) -> 0.61 (1.3M) -> 0.43 (2M), falling as success rises.
- **Hypothesis (untested): action gaps too small.** With the hand reward a wasted move (walk or no-op, no
  box moved) earns shaping (1 - gamma) * d where d = Hungarian push distance; median d at the start of
  train puzzles is 4 / 5 / 6 (1 / 2 / 3 boxes), so +0.04-0.06 against a 0.01 step cost: net *positive*.
  PBRS keeps the optimal policy, but the advantage of a useful move over a wasted one is ~0.06 while
  Q ~ 8, so small Q errors make greedy pick no-ops. Test: a `step` variant (step_cost 0.1) added to the
  recipe screen.
- **Throughput correction:** Double DQN runs at 1.6k sps, not the 2-3k used for my earlier timeline, so
  Experiment A at 2M x 5 seeds is ~12 h, not 8-9 h. Budget decision moved after the recipe screen: if
  the recipe makes 1M enough, A takes ~6 h.
- Recipe screen now 5 variants {base, d4cur, step, cur, d4} x {Double DQN, tuned PPO} x seeds {0,1} x 1M
  = 20 runs (~2.5 h), ordered so the most informative variants finish first.

## 2026-12-01 17:31 - DQN-family tuning sweep (1-box diagnostic, 200k, seed 0, 100 val puzzles): no change
Greedy val success, final (peak); sampled (eps 0.05) final where recorded:
- default (lr 1e-4, target 2000, bs 64, train_freq 4): 0.22 (0.30) - sampled not recorded (run predates it)
- lr 2.5e-4: 0.13 (0.28); sampled 0.25 · lr 5e-4: 0.15 (0.30); sampled 0.29 (peak 0.45, highest)
- target_update 1000: 0.20 (0.20); sampled 0.28 · lr 2.5e-4 + target 1000: 0.03 (0.19); sampled 0.16
- train_freq 2: 0.04 (0.20); sampled 0.12 (0.9k sps) · batch 128: 0.21 (0.23); sampled 0.34 (1.2k sps)
**Decision: keep the default DQN-family hyperparameters.** No variant beats the default beyond single-seed
noise (SE ~0.04 on 100 puzzles, before seed variance). Negative result worth noting: the more aggressive
variants (more updates per step, faster target sync) peak earlier and then decline, the same
rise-then-fall seen in the 2M probe, so the Double DQN decline looks like an instability of the learner,
not just lack of exploration. Recipe screen started 17:31 with default settings (no EXTRA_OVERRIDE).

## 2026-12-01 18:26 - Recipe screen, first half: curriculum + rotations (d4cur) vs current (base), 1M, seeds 0-1
Greedy / sampled val success at 1M (300 val puzzles), per seed; peak in brackets where it differs:
- **PPO tuned base:** 13.0% / 22.7%, 2.3% / 17.0% -> mean **7.7% / 19.8%**; train success 13% / 9%.
- **PPO tuned d4cur:** 36.3% / 49.3%, 30.7% / 44.3% -> mean **33.5% / 46.8%**; train success 49% / 45%.
  About what base reached at 2M in the probe (33% / 48%), at half the steps. By box count (greedy /
  sampled): 1 box 0.79 / 0.84 and 0.72 / 0.81; 2 boxes 0.25 / 0.46 and 0.18 / 0.36; 3 boxes 0.05 / 0.18
  and 0.02 / 0.16. Base by box count: 1 box 0.31 and 0.04 greedy, 2 boxes 0.07 and 0.02, 3 boxes 0.01.
  The curriculum unlocked 2 boxes at 201k / 208k and **never unlocked 3 boxes** (rolling 2-box train
  success stayed < 0.5), so 3-box success is transfer only.
- **Double DQN base:** final 0.0% / 2.3%, 1.0% / 5.0% (peaks 8.0% and 6.0% at 400k). Same decay as the
  probe.
- **Double DQN d4cur:** final 5.0% / 8.0%, 2.3% / 9.0% (peaks 8.0% and 7.3% at 200k, then decay and a
  partial recovery); train success 16% vs 8%; 2 boxes unlocked at 173k / 149k. 1-box greedy 0.14 / 0.07,
  2+ boxes ~0. **The recipe does not fix Double DQN's decay**: it is the learner, not the data.
- Throughput unchanged by the recipe (DQN ~1.65k sps, PPO ~5.1k sps).
- Remaining: step (step_cost 0.1), cur, d4 for both algos (12 runs, ~1.4 h).

## 2026-12-01 19:50 - Recipe screen complete (20 runs, 0 failures) and Experiment A started
Final greedy / sampled val success at 1M, mean of seeds 0-1 (Double DQN also best greedy checkpoint):
| variant | PPO tuned | Double DQN final | Double DQN best |
|---|---|---|---|
| base (current) | 7.7% / 19.8% | 0.5% / 3.7% | 7.0% |
| cur (curriculum) | 31.3% / 46.8% | 3.2% / 8.2% | 10.5% (200k) |
| d4 (rotations) | 9.8% / 23.0% | 1.8% / 6.5% | 5.8% |
| d4cur (both) | **33.5% / 46.8%** | 3.7% / 8.5% | 7.7% |
| step (step_cost 0.1) | 6.2% / 17.5% | 4.2% / 10.2% | 5.7% |
- **The curriculum does the work** (PPO 7.7% -> 31.3%); rotations add ~2 points on top (within seed
  noise). Per seed PPO cur 30.3 / 32.3, d4cur 36.3 / 30.7.
- **Step cost 0.1: negative for PPO** (6.2% vs 7.7%) and **no better peak for Double DQN** (5.7% vs 7.0%).
  One real effect: with step 0.1 Double DQN no longer decays (flat 4-5% from 500k to 1M, vs 0.5% final
  for base), so the small-action-gap story may explain the decay, not the low level. Not adopted.
- **Double DQN is ~10% at best under every variant**; its decay after an early peak survives every recipe.
- **Decision: Experiment A recipe = d4cur** (curriculum + rotations) for all 7 methods. Judgment call:
  d4cur and cur tie on the combined score (mean of PPO final and DQN best: 20.6 vs 20.9); rotations kept
  because they cost nothing and add layout diversity that val (in-distribution) cannot measure but the
  harder test tiers in Experiment C may reward. Logged as a choice, not a finding.
- **Decision: budget 2M** for every method (plan §9): under d4cur PPO is still rising at 1M and the
  curriculum never unlocked 3-box puzzles within 1M (2-box unlocked at ~200k in all runs).
  Eval every 50k as in the plan (measured eval overhead ~0.7 s per eval).
- **Experiment A started 19:50**: `scripts/run_expA.sh`, configs/experiments/expA_sokoban_v2.yaml,
  7 methods x 5 seeds x 2M, sequential, seed-major (all 7 methods for seed 0 first). Estimate ~2.5 h
  per seed, ~12-13 h total; three complete seeds by ~3:30 am.

## 2026-12-01 21:30 - Seeds capped at 3 (user decision); overnight queue; Experiment C script
- **User capped Experiment A at 3 seeds** (plan said 5). Reason: ~2.4 h per seed for 7 methods; GPU time
  goes to the sparse-reward arm and PushPush instead. Caveat for the write-up: close DQN-family
  comparisons get wider confidence intervals with 3 seeds.
- run_expA.sh (5 seeds) stopped between runs without touching the running job; replaced by
  `scripts/queue_overnight.sh`: Expt A Sokoban seeds 0-2 -> Expt B sparse arm (Double DQN + PPO, seeds
  0-2, configs/experiments/expB_sokoban_v2.yaml; the hand arm is expA) -> Expt A PushPush reduced (PPO,
  Double DQN, DQN, Rainbow x seeds 0-2, configs/experiments/expA_pushpush_v1.yaml, same recipe; no
  PushPush pilot, seed 0 doubles as the check that it learns).
- Seed 0 so far (best greedy val): PPO 47.7% (at 2M, still rising), Double DQN 9.3%, Dueling 8.3%,
  Double DQN + PER 8.3%, DQN 5.7%. Run times: DQN-family 18-22 min, PPO 7 min per 2M.
- **`scripts/eval_test.py`** (Experiment C): rebuilds each run's best-val checkpoint, evaluates greedy and
  sampled once per test puzzle, per-tier summaries + aggregate CSV. Check: re-evaluating 3 checkpoints on
  val reproduces the recorded best val exactly (0.3633, 0.1167, 0.0833); 2 s per 300 puzzles on CPU.
  Queued to run automatically after Expt A, plus failure analysis on seed 0 of each method.

## 2026-12-01 22:15 - PushPush dropped from the queue (user: "focus everything on Sokoban")
- PushPush code, data and tests stay; no PushPush training runs are planned. The PushPush leg of
  queue_overnight.sh (4 methods x 3 seeds, ~4 h) is replaced by `scripts/queue_sokoban.sh` (swapped between
  runs; Rainbow seed 0 kept running): Expt A seeds 0-2 -> Expt B sparse arm -> **budget extension: tuned
  PPO 10M x seeds 0-2** (configs/experiments/long_sokoban_v2.yaml, ~35 min each), because PPO is the only
  method still rising at 2M (seed 0: 47.7% at 2M; curriculum unlocked 2 boxes at 261k, 3 boxes at 1.19M).
  Reported separately from the equal-budget comparison. Queue ends ~6:30 am.

## 2026-12-01 22:30 - Experiment A seed 0 complete (all 7 methods, 0 failures); Rainbow diagnostic started
Best greedy val (step of best) / final, Sokoban v2 val 300, curriculum + rotations, hand reward, 2M:
- **PPO 47.7% (2.0M) / 47.7%**, still rising; curriculum unlocked 2 boxes at 261k, 3 boxes at 1.19M.
- Double DQN 9.3% (1.85M) / 6.0% · Dueling Double DQN 8.3% (250k) / 7.7% · Double DQN + PER 8.3% (1.85M)
  / 4.7% · DQN 5.7% (200k) / 4.3% · Double + Dueling + PER 4.0% (200k) / 2.7% · **Rainbow 0.7% (650k) / 0.3%**.
- DQN-family curricula unlocked 2 boxes at 159-223k and never 3 boxes.
- **Rainbow looks broken or badly suited, not just weak:** its curriculum never left 1-box puzzles; training
  success on 1-box fell from 11.5% (20k) to 3-6%, *below* the ~11% a uniform-random policy gets in the
  first 10k steps. Epsilon is 0 (noisy nets do all exploration); mean Q 14 -> 3.6; mean IS weight 0.72 ->
  0.21 even with batch normalisation. Rainbow on 1-box at 10k steps (before any learning): 3.7% vs ~11%
  for the epsilon-greedy agents, i.e. a freshly initialised noisy net explores much less than epsilon=1.
- **Diagnostic** (`scripts/diag_rainbow.sh`, CPU, parallel to the GPU queue): Rainbow on the 1-box
  diagnostic (200k) with one component removed at a time: none / noisy nets (-> epsilon-greedy) / C51 /
  3-step returns. Double DQN reached 22-30% on this diagnostic. Rainbow seeds 1-2 in the queue run at
  ~1:40 am and ~3:00 am; if this finds a bug, those runs will be redone after a fix.

## 2026-12-01 23:05 - Rainbow CPU ablation (partial) and a self-inflicted slowdown
- **Mistake (logged):** the 4 CPU Rainbow ablation runs (4 torch threads each, 16 threads on a 12-core
  laptop) slowed the main GPU run 3x (Double DQN seed 1: 1.7k -> 0.55k sps) for ~40 min; renicing did not
  help (likely shared laptop power/thermal budget and SMT). Stopped them at 125-150k of 200k; main run back
  to 1.65k sps. Lesson: no CPU training alongside the GPU queue on this machine. Queue shifts ~25 min.
- **What the ablation showed before it was stopped** (1-box diagnostic, greedy val, 100 puzzles): Rainbow,
  Rainbow without noisy nets (epsilon-greedy), without C51, and with 1-step returns are **all 0-1% through
  125-150k**, while Double DQN had 13-21% by then. Removing any one of those three components does not
  fix it, so the cause is in what they share: dueling + PER (+ double). Consistent with Double + Dueling +
  PER being the weakest DQN variant in Experiment A seed 0 (4.0%) while Dueling (8.3%) and PER (8.3%)
  alone are fine.
- **GPU follow-up** inserted at the head of the queue (`scripts/queue_sokoban2.sh`, ~12 min, after the
  current Double DQN seed 1 run): 1-box diagnostic for Double + Dueling + PER, Rainbow without PER, and
  Rainbow without dueling.
- GPU check: one training run uses ~70% GPU and 263 MB of 8 GB; earlier measurement showed parallel GPU
  runs are slower in total, so there is no useful spare GPU capacity for a second job.

## 2026-12-01 23:35 - Rainbow diagnosis: implementation works on tiny puzzles; fails on real Sokoban
- **GPU 1-box diagnostic (200k, seed 0, greedy val, peak):** Double + Dueling + PER learns (15% at 125k,
  sampled 21%; Double DQN 30%). Rainbow without PER: 0%. Rainbow without dueling: 0%. With the CPU
  ablation (without noisy / without C51 / 1-step: all 0% through 125-150k), **no single-component removal
  rescues Rainbow**, while removing noisy + C51 + n-step together (= Double + Dueling + PER) does.
- **Tiny-puzzle check** (CPU, 2 threads, 30-40k steps, single seed; scratch script): Rainbow solves both a
  4-move corridor and a 6-move two-stage puzzle, with sparse and with hand reward, optimally. So no hard
  bug. Failures there: Double+Dueling+PER **+ C51 with the hand reward** (value range [-10, 40], atom
  spacing 1.0) failed both puzzles (but solved them with sparse reward, range [0, 1]); **+ noisy nets**
  failed the two-stage puzzle under both rewards; + 3-step returns solved everything.
- **Reading:** Rainbow's failure looks genuine for this setup, with C51's wide support under the shaped
  reward and noisy-net exploration (weaker than epsilon=1 from the start) as the likely causes, each
  enough to break it, not an implementation bug. Not verified beyond single seeds. Rainbow seeds 1-2 run
  as configured (same protocol for every method); a Rainbow value-range / exploration study would be a
  follow-up, not part of the equal-protocol comparison.

## 2026-12-02 02:00 - Budget extension (PPO 10M) dropped; GPU handover moved up
- The user (relayed via another session) moved the laptop GPU to another project as soon as the runs
  needed for a conclusion are done. The optional PPO 10M x 3 extension is dropped (never started).
  `scripts/queue_sokoban3.sh` replaced v2 between runs: Experiment A seed 2 -> Experiment B sparse arm ->
  QUEUE_END. Expected GPU release ~05:15-05:20. configs/experiments/long_sokoban_v2.yaml kept for later.
- Seed 1 of Experiment A finished at 01:19 (all 7 methods, 0 failures).

## 2026-12-02 03:50 - Experiment A done (7 methods x 3 seeds x 2M) and Experiment C (test tiers)
- 21/21 runs finished, 0 failures (seed 2 ended 03:49). Same recipe for all: hand reward, box-count
  curriculum + D4 rotations, 2M steps, best greedy-val checkpoint frozen for test.
- **3-seed means, +/- 95% t-interval (n=3), greedy:**

  | method | best val | final val | test in-range | test all 550 | test in-range, sampled | curriculum level reached |
  |---|---|---|---|---|---|---|
  | PPO (tuned) | 48.0 +/- 0.8 | 47.8 +/- 0.5 | **47.8 +/- 2.5** | 26.2 +/- 1.6 | 60.3 +/- 7.4 | 3/3/3 |
  | DQN | 10.0 +/- 9.6 | 4.2 +/- 0.5 | 10.1 +/- 4.2 | 5.5 +/- 2.3 | 16.8 +/- 1.3 | 2/2/2 |
  | Double DQN | 8.9 +/- 4.2 | 5.1 +/- 2.1 | 8.2 +/- 3.9 | 4.5 +/- 2.1 | 16.7 +/- 9.1 | 2/2/2 |
  | Double DQN + PER | 8.1 +/- 0.5 | 5.0 +/- 0.8 | 8.0 +/- 6.8 | 4.4 +/- 3.7 | 12.9 +/- 7.5 | 2/2/2 |
  | Dueling Double DQN | 8.0 +/- 3.0 | 6.2 +/- 3.7 | 7.9 +/- 7.7 | 4.3 +/- 4.2 | 14.8 +/- 5.1 | 2/2/2 |
  | Double + Dueling + PER | 6.7 +/- 5.8 | 4.8 +/- 4.7 | 5.6 +/- 7.0 | 3.0 +/- 3.8 | 10.1 +/- 7.7 | 2/1/2 |
  | Rainbow | 1.9 +/- 3.3 | 1.1 +/- 4.1 | 2.2 +/- 6.9 | 1.2 +/- 3.8 | 3.0 +/- 5.8 | 1/1/1 |

- **PPO beats every DQN variant by ~5x** with non-overlapping intervals; the six DQN-family methods are
  statistically indistinguishable from each other at n=3 except Rainbow (lowest; never left 1-box level).
  Adding Double / Dueling / PER to DQN gave no measurable gain here, and stacking them did not help.
- **Val -> test transfer is clean on in-range puzzles** (same generator, unseen): PPO 48.0 val -> 47.8 test.
- **Experiment C, by tier (greedy, mean of 3 seeds):** everything collapses outside the training
  distribution. PPO: in-range 47.8%, gen_large 0.7%, Boxoban unfiltered / medium / hard 0 / 0 / 0%.
  Every DQN variant: 0% on all four out-of-range tiers. A* baseline solves all tiers (see baselines).
- **By box count (in-range test, 100 puzzles each, 3 seeds pooled):** PPO 87.0 / 37.3 / 19.0% for
  1 / 2 / 3 boxes; DQN 27.7 / 2.3 / 0.3%; Double DQN 23.0 / 1.7 / 0.0%; Rainbow 6.7 / 0 / 0%.
- **Failure types (seed 0, in-range test):** PPO fails by deadlock 12%, timeout-while-solvable 39%,
  25% of moves are no-ops. Double DQN: deadlock 4%, timeout 89%, 77% no-op moves, 92% revisits; DQN
  similar. DQN-family failures are loops (wasted moves), not bad pushes, consistent with the small-
  action-gap reading of the hand reward (see the DQN tuning entry: a wasted move nets about +0.03 to +0.05).
- DQN-family best checkpoints are mostly early (150k-250k, while epsilon is still high) and final val is
  below best: the late decay seen in the probe persists under the recipe. PPO's best is at/near 2M.
- Sampled (epsilon 0.05 / policy sampling) beats greedy for every method (PPO 60 vs 48%), because noise
  breaks no-op loops; greedy stays the primary metric as pre-registered.
- Files: results/expA_sokoban_v2_test_best.csv, results/expA_sokoban_v2_*/test_best.json,
  results/expC_sokoban_eval.log, failure analyses in results/expA_sokoban_v2_*_s0/eval/test_best.analysis.json.

## 2026-12-02 05:10 - Experiment B sparse arm done; queue ended; GPU handed over
- Queue ended 05:09:14 (QUEUE_END), 0 failed runs across the whole night. nvidia-smi showed no compute
  processes; GPU released to the opt2vla session first, then likiwi notified (as agreed). From here CPU-only.
- **Sparse (+1 on solve) vs hand reward (PBRS), same recipe (curriculum + D4), 2M, 3 seeds, +/- 95% t (n=3):**

  | method | reward | best val | final val | test in-range | 1 / 2 / 3 boxes | sampled in-range | best ckpt (k) |
  |---|---|---|---|---|---|---|---|
  | PPO | sparse | 43.4 +/- 9.1 | 42.4 +/- 7.0 | 44.6 +/- 4.6 | 84.0 / 35.3 / 14.3 | 59.1 | 1900, 1900, 1998 |
  | PPO | hand | 48.0 +/- 0.8 | 47.8 +/- 0.5 | 47.8 +/- 2.5 | 87.0 / 37.3 / 19.0 | 60.3 | 1998, 1851, 1998 |
  | Double DQN | sparse | 14.1 +/- 8.3 | 13.3 +/- 9.3 | **14.2 +/- 7.0** | 41.3 / 1.3 / 0.0 | 18.9 | 1750, 2000, 2000 |
  | Double DQN | hand | 8.9 +/- 4.2 | 5.1 +/- 2.1 | 8.2 +/- 3.9 | 23.0 / 1.7 / 0.0 | 16.7 | 1850, 200, 200 |

- **Reading:** the hand reward helps PPO slightly (+3 points test, tighter seeds) and *hurts* Double DQN
  (8.2 vs 14.2%; 1-box 23 vs 41%). Intervals overlap at n=3 in both cases, so neither difference is
  established; the direction is consistent across val, final val and test.
- **The late decay of Double DQN disappears with sparse reward:** best checkpoints move from 200k (2 of 3
  hand seeds) to 1750k-2000k, and final val ~= best. This is the first direct evidence for the small-
  action-gap explanation: under PBRS a wasted move nets about +0.03 to +0.05, so a value learner has
  little reason to prefer pushing; with sparse reward no move is paid for. Sparse Double DQN still loops
  (seed 0 in-range test: 77% timeout-solvable, 67% no-op moves vs 89% / 77% with hand reward).
- Out of distribution is unchanged: 0% Boxoban for both rewards; PPO sparse 0.3% on larger generated.
- Sparse PPO runs took ~380 s each (5.4k sps); Double DQN ~1200 s (1.65k sps).
- Eureka (third arm) still blocked: no ANTHROPIC_API_KEY and no spend approval.
- Files: results/expB_sokoban_v2_test_best.csv, results/expB_sokoban_v2_*/test_best.json, analyses in
  results/expB_sokoban_v2_*_s0/eval/test_best.analysis.json.

## 2026-12-02 08:05 - NVIDIA driver crash (not caused by this project; GPU already handed over)
- Reported by the opt2vla and likiwi sessions: the NVIDIA kernel driver crashed at 07:59:36 (Xid 31 MMU
  fault, general protection faults in the nvidia module, hard lockups on CPU 5 and CPU 10). Any
  nvidia-smi / GPU call now hangs in the kernel. A reboot is needed, which is Allen's decision.
- This project had no process on the GPU: the queue ended at 05:09, and everything after that (test eval,
  failure analysis, page build) ran on the CPU. All results are on disk; filesystem synced. No pushbench
  process is running. Do not rerun anything on the GPU until after a reboot.

## 2026-12-02 14:55 - Project page rewritten as a final exhibit report
- User asked for an exhibit report rather than a progress report. docs/site/template.html rewritten:
  finding as title, key figures, headline chart (test in-range with seed dots and 95% intervals), six
  findings, replays of one 3-box test puzzle (A* / PPO / Double DQN from the frozen seed-0 checkpoints)
  plus a PPO dead end, test ladder, full protocol table, Experiments A/B/C with learning curves, failure
  breakdown, recipe screen, ledger of every experiment, limitations, negative results, reproduce commands.
  Progress-only material removed (status line, pilot/diagnostic charts, PushPush panels).
- build_site.py: adds final-run replays, mean learning curves for A and B, failure breakdowns, per-seed
  test values, best-checkpoint step and curriculum stage. Published as version 12 of the project page.

## 2026-12-02 15:10 - Project pushed to GitHub
- User created git@github.com:AllenDevaraj/Solving-Sokoban.git (empty) and asked to push the project.
  `git init`, one initial commit on main (19,901 files, ~460 MB): code, configs, tests, datasets,
  archive, all per-run metrics/evals/logs, LOG.md, final report. Excluded via .gitignore: .venv,
  caches, and all model checkpoints (*.pt, 13.8 GB; largest 56 MB). README gained a scope note and a
  final results table; pyproject description fixed (said PushWorld).

## 2026-12-02 15:30 - Review of the teammate's PushWorld repo (Arvind-Balajee/pushworld) for salvage
- Read-only review of a clone (81 commits, last 2026-12-01; MIT; CPU-only, Python 3.10). Separate
  project on DeepMind PushWorld Level 0: DQN / Double DQN, discrete TD3-ST, NEAT, Eureka-style search.
  Their result: 0/20 validation for every method (38 Level 0 runs, up to 200k steps); Double DQN
  memorises small training sets (16/20) but not 60+; TD3-ST collapsed; NEAT below random; Eureka built
  but never called a real LLM.
- **Directly useful here:**
  1. Their shaping potential is normalised so idling never earns more than the 0.01 step cost
     (Phi in [-1, 0], beta = 1). Ours is not (idle nets +0.03 to +0.05), which is our leading
     explanation for DQN dithering. Candidate follow-up: an "idle-safe" shaped reward arm for Double DQN.
  2. Eureka safety: bounded formula DSL (never executed), interval-arithmetic bounds, and a cycle check
     that rejects any reward positive around a loop of moves on toy puzzles; a hard pre-charged spend
     cap. Ours runs Python in a sandbox, has no loop-farming check and only logs cost.
  3. A size-agnostic global-pool (max + mean) head, built but never trained by them. Our heads flatten
     the 10x10 feature map; relevant to the Experiment C collapse on larger rooms and Boxoban.
- **Corroborating (cross-game) for the write-up:** most failures end on moves with no effect; DQN vs
  Double DQN unresolved at 3 seeds; shaping did not help Double DQN (worse on all 3 seeds on their
  20-puzzle task); without many puzzles and augmentation nothing generalises. Their "next steps" (far
  more puzzles, rotations/reflections, global pooling) are what our recipe did for the first two.
- Not reusable: their env adapter, PushWorld data, learners and infrastructure (game-specific or
  duplicated by ours); TD3-ST and NEAT (negative results only).

## 2026-12-02 15:45 - Checkpoint release prepared (upload pending GitHub CLI)
- User chose a GitHub release for the important checkpoints (over Git LFS / Google Drive).
  scripts/pack_checkpoints.py packed the 27 best-validation checkpoints of Experiment A and the B
  sparse arm into release/sokoban-checkpoints-v1.tar (786 MB; repo-relative paths; MODELS.csv/json
  with method, seed, reward, step, val/test success, SHA-256). Archive SHA-256 4a814f38...6c0f.
  release/ is git-ignored. README gained a "Trained models" section pointing at release v1.0-results.
- Not verified by loading the checkpoints (the NVIDIA driver crash makes any torch/CUDA call risky);
  checksums tie each file to the run that produced the reported numbers.
- 16:05: gh 2.106.0 installed to ~/.local/bin (checksum-verified; user logged in). Release
  v1.0-results created on the public repo with sokoban-checkpoints-v1.tar and MODELS.csv; a fresh
  download of the public asset matched SHA-256 4a814f38...6c0f.
