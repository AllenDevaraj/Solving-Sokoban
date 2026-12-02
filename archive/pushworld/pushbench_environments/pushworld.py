"""PushWorld, using DeepMind's reference transition model unchanged.

Transitions, collisions, agent-only walls, multi-cell objects, chained pushes
and the success test all come from ``third_party/pushworld/puzzle.py``
(vendored, unmodified). This module only adapts the interface:

* actions are remapped to the shared ``UP, DOWN, LEFT, RIGHT`` order;
* coordinates are converted from the reference ``(x, y)`` to ``(row, col)``;
* observations are compact grid channels instead of rendered images.

Observation channels, for ``max_goals = K``::

    0            wall (puzzle border, interior walls, and padding)
    1            agent-only wall
    2            agent
    3 + 2k       goal object k   (k = 0..K-1; the object that must reach goal k)
    4 + 2k       goal k          (target cells for goal object k)
    3 + 2K       obstacle        (every movable without a goal)
    4 + 2K       link-right      (cell and its right neighbour belong to the same movable)
    5 + 2K       link-down       (cell and the cell below belong to the same movable)

The link channels keep rigid-object identity even when several obstacles touch,
so the agent receives the same information the transition model uses.
Puzzles with more than ``max_goals`` goals are rejected when loaded.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np

from third_party.pushworld.puzzle import Actions as PWActions
from third_party.pushworld.puzzle import PushWorldPuzzle

from .base import DOWN, LEFT, RIGHT, UP, PuzzleEnv, PuzzleSpec

# shared action -> reference action
TO_PW_ACTION = {UP: PWActions.UP, DOWN: PWActions.DOWN, LEFT: PWActions.LEFT, RIGHT: PWActions.RIGHT}
_PW_ACTION_TABLE = tuple(TO_PW_ACTION[a] for a in range(4))


def load_reference_puzzle(text: str) -> PushWorldPuzzle:
    """Builds the reference puzzle object from .pwp text (the reference loader needs a path)."""
    fd, path = tempfile.mkstemp(suffix=".pwp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        return PushWorldPuzzle(path)
    finally:
        os.unlink(path)


@dataclass
class PushWorldLevel:
    puzzle: PushWorldPuzzle
    num_goals: int
    height: int  # including border
    width: int
    # per movable: (rows, cols) offsets; link offsets; channel id
    cell_rc: list
    link_r: list
    link_d: list
    channel: list
    static_obs: np.ndarray
    goal_cells: list  # per goal: absolute (row, col) array of target cells


class PushWorldEnv(PuzzleEnv):
    env_name = "pushworld"

    def __init__(self, puzzles, obs_hw, max_steps=200, reward_fn=None, max_goals: int = 2, **kw):
        self.max_goals = int(max_goals)
        self.num_channels = 6 + 2 * self.max_goals
        self.CH_OBSTACLE = 3 + 2 * self.max_goals
        self.CH_LINK_R = self.CH_OBSTACLE + 1
        self.CH_LINK_D = self.CH_OBSTACLE + 2
        super().__init__(puzzles, obs_hw=obs_hw, max_steps=max_steps, reward_fn=reward_fn, **kw)

    def _load(self, spec: PuzzleSpec) -> PushWorldLevel:
        pz = load_reference_puzzle(spec.text)
        width, height = pz.dimensions
        num_goals = len(pz.goal_state)
        oh, ow = self.obs_hw
        if height > oh or width > ow:
            raise ValueError(f"puzzle {spec.puzzle_id} is {height}x{width}, obs is {oh}x{ow}")
        if num_goals > self.max_goals:
            raise ValueError(f"puzzle {spec.puzzle_id} has {num_goals} goals > max_goals={self.max_goals}")

        static = np.zeros((self.num_channels, oh, ow), dtype=np.uint8)
        static[0] = 1
        static[0, :height, :width] = 0
        for x, y in pz.wall_positions:
            static[0, y, x] = 1
        for x, y in pz.agent_wall_positions:
            static[1, y, x] = 1

        # goals: reference stores goal objects in `_goals` in the same order as goal_state
        goal_cells = []
        for k, (goal_obj, (gx, gy)) in enumerate(zip(pz._goals, pz.goal_state)):
            cells = np.array([(gy + dy, gx + dx) for dx, dy in goal_obj.cells], dtype=np.int64)
            static[4 + 2 * k, cells[:, 0], cells[:, 1]] = 1
            goal_cells.append(cells)

        cell_rc, link_r, link_d, channel = [], [], [], []
        for i, obj in enumerate(pz.movable_objects):
            cells = obj.cells  # set of (dx, dy) relative to the object position
            cell_rc.append(np.array([(dy, dx) for dx, dy in cells], dtype=np.int64).reshape(-1, 2))
            link_r.append(np.array([(dy, dx) for dx, dy in cells if (dx + 1, dy) in cells], dtype=np.int64).reshape(-1, 2))
            link_d.append(np.array([(dy, dx) for dx, dy in cells if (dx, dy + 1) in cells], dtype=np.int64).reshape(-1, 2))
            if i == 0:
                channel.append(2)
            elif i <= num_goals:
                channel.append(3 + 2 * (i - 1))
            else:
                channel.append(self.CH_OBSTACLE)
        return PushWorldLevel(pz, num_goals, height, width, cell_rc, link_r, link_d, channel, static, goal_cells)

    def _initial_state(self):
        return self.level.puzzle.initial_state

    def _transition(self, state, action: int):
        nxt = self.level.puzzle.get_next_state(state, _PW_ACTION_TABLE[action])
        if nxt is state or nxt == state:
            return state, False, False
        pushed = nxt[1:] != state[1:]
        return nxt, True, bool(pushed)

    def _is_solved(self, state) -> bool:
        return self.level.puzzle.is_goal_state(state)

    def _encode(self, state) -> np.ndarray:
        lv = self.level
        obs = lv.static_obs.copy()
        for i, (x, y) in enumerate(state):
            rc = lv.cell_rc[i]
            obs[lv.channel[i], rc[:, 0] + y, rc[:, 1] + x] = 1
            lr = lv.link_r[i]
            if len(lr):
                obs[self.CH_LINK_R, lr[:, 0] + y, lr[:, 1] + x] = 1
            ld = lv.link_d[i]
            if len(ld):
                obs[self.CH_LINK_D, ld[:, 0] + y, ld[:, 1] + x] = 1
        return obs

    # ----- extras --------------------------------------------------------
    def object_cells(self, state, i: int) -> np.ndarray:
        """Absolute (row, col) cells of movable ``i`` (0 = agent, 1..K = goal objects)."""
        x, y = state[i]
        return self.level.cell_rc[i] + np.array([y, x])

    def goals_achieved(self, state) -> int:
        return self.level.puzzle.count_achieved_goals(state)

    def render(self, state=None, pixels_per_cell: int = 16) -> np.ndarray:
        state = self.state if state is None else state
        return self.level.puzzle.render(state, border_width=1, pixels_per_cell=pixels_per_cell)
