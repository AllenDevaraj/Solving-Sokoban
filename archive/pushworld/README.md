# Archived: PushWorld (out of scope)

Built on 2026-12-01 from the written plan, then dropped the same day: the second game for this
project is PushPush; a collaborator covers PushWorld. Kept for the record and possible reuse;
nothing here is imported by the active code.

- `third_party_pushworld/`: DeepMind `puzzle.py` (Apache-2.0, commit 103043f7), unmodified.
- `pushbench_environments/pushworld.py`: adapter to the shared env contract (14x14 grid channels incl.
  link channels for rigid objects). Replayed all 223 official level 1-4 human solutions.
- `datasets/pushworld_v1`: 11,699 / 300 / 510 split from official level0 (+50 level1) with A* labels.
- `results/`: A* 50k-expansion baseline (97.6% of test solved, 12 budget-outs).
- Copies of state_views / build_datasets / prompts as they were with PushWorld support.
