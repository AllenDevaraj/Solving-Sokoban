"""Read-only state views given to LLM-generated reward functions.

Generated code sees only what an agent could observe in the current puzzle:
layout, object positions and task events. It never sees puzzle ids, tiers,
solver output, optimal lengths or any other puzzle. Arrays are made
read-only. Coordinates are (row, col) with row 0 at the top; the outer border
of every grid is wall.
"""

from __future__ import annotations

import numpy as np

SOKOBAN_SPEC = """\
static (fixed for the puzzle; passed to prepare() once per episode start):
  walls:    np.ndarray bool (H, W)   True = wall
  targets:  np.ndarray bool (H, W)   True = target cell
  height, width: int
  n_boxes:  int (== number of targets)
state (passed to compute_reward for the previous and next state):
  player:   tuple (row, col)
  boxes:    np.ndarray int (n_boxes, 2) of (row, col), sorted
  boxes_on_target: int
event:
  action: int (0=up, 1=down, 2=left, 3=right)
  moved: bool    the player changed cell
  pushed: bool   a box moved
  success: bool  all boxes are on targets after this step (episode ends)
  truncated: bool  action limit reached without success (episode ends)
  step: int      steps taken so far in this episode (1-based, after this step)
  max_steps: int
"""

def _ro(a):
    a = np.array(a)
    a.setflags(write=False)
    return a


# ---------------------------------------------------------------- Sokoban
def sokoban_static(env) -> dict:
    lv = env.level
    h, w = lv.walls.shape
    return dict(walls=_ro(lv.walls), targets=_ro(lv.targets), height=h, width=w, n_boxes=len(lv.target_list))


def sokoban_state(env, state) -> dict:
    boxes = _ro(sorted(state.boxes)) if state.boxes else _ro(np.zeros((0, 2), int))
    t = env.level.targets
    return dict(player=tuple(int(x) for x in state.player), boxes=boxes,
                boxes_on_target=int(sum(1 for b in state.boxes if t[b])))


VIEWS = {
    "sokoban": (sokoban_static, sokoban_state, SOKOBAN_SPEC),
    "pushpush": (sokoban_static, sokoban_state, SOKOBAN_SPEC.replace("a box moved", "a box was pushed (it slid one or more cells)")),
}
