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

PUSHWORLD_SPEC = """\
static (fixed for the puzzle; passed to prepare() once per episode start):
  walls:        np.ndarray bool (H, W)  True = wall (blocks every object)
  agent_walls:  np.ndarray bool (H, W)  True = blocks only the agent
  height, width: int
  n_goals:      int   number of goal objects (each must cover its own goal)
  n_obstacles:  int   movable objects without a goal
  goal_cells:   list of n_goals arrays (k_i, 2): target cells of goal i
  goal_shapes:  list of n_goals arrays (k_i, 2): cell offsets of goal object i
state (passed to compute_reward for the previous and next state):
  agent_cells:        np.ndarray (k, 2) cells occupied by the agent
  goal_object_cells:  list of n_goals arrays (k_i, 2)
  obstacle_cells:     list of n_obstacles arrays
  goal_object_pos:    np.ndarray (n_goals, 2) anchor (min row, min col) of each goal object
  goal_pos:           np.ndarray (n_goals, 2) anchor of each goal (object i is on its goal iff equal)
  goals_achieved:     int
event: same fields as Sokoban (pushed = any non-agent object moved;
  success = every goal object exactly covers its goal).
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


# -------------------------------------------------------------- PushWorld
def pushworld_static(env) -> dict:
    lv = env.level
    pz = lv.puzzle
    h, w = lv.height, lv.width
    walls = np.zeros((h, w), bool)
    for x, y in pz.wall_positions:
        walls[y, x] = True
    aw = np.zeros((h, w), bool)
    for x, y in pz.agent_wall_positions:
        aw[y, x] = True
    k = lv.num_goals
    return dict(walls=_ro(walls), agent_walls=_ro(aw), height=h, width=w, n_goals=k,
                n_obstacles=pz.num_movables - 1 - k,
                goal_cells=[_ro(c) for c in lv.goal_cells],
                goal_shapes=[_ro(lv.cell_rc[i + 1]) for i in range(k)])


def pushworld_state(env, state) -> dict:
    lv = env.level
    k = lv.num_goals

    def cells(i):
        x, y = state[i]
        return _ro(lv.cell_rc[i] + np.array([y, x]))

    gpos = _ro([(y, x) for x, y in lv.puzzle.goal_state]) if k else _ro(np.zeros((0, 2), int))
    opos = _ro([(state[i + 1][1], state[i + 1][0]) for i in range(k)]) if k else _ro(np.zeros((0, 2), int))
    return dict(agent_cells=cells(0), goal_object_cells=[cells(i + 1) for i in range(k)],
                obstacle_cells=[cells(i) for i in range(k + 1, len(state))], goal_object_pos=opos,
                goal_pos=gpos, goals_achieved=int(lv.puzzle.count_achieved_goals(state)))


VIEWS = {
    "sokoban": (sokoban_static, sokoban_state, SOKOBAN_SPEC),
    "pushworld": (pushworld_static, pushworld_state, PUSHWORLD_SPEC),
}
