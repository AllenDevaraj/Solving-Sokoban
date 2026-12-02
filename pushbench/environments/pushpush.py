"""PushPush (sliding-block Sokoban variant), storage goal.

Rules (user decision 2026-12-01; dynamics after Demaine et al., "PushPush and
Push-1 are NP-hard in 2D", with Sokoban's goal):

* The player moves one cell per action (up/down/left/right) and never slides.
* Moving into a box pushes it, provided the cell beyond the box is free. The
  box then slides in that direction until the next cell is a wall or another
  box. The player moves into the box's former cell. Only one box is pushed;
  a box directly behind the pushed box blocks the push (nothing moves).
* Targets do not stop a sliding box.
* Solved when every box is on a target (as in Sokoban).

Same XSB puzzle format, observation channels (wall, target, box, player),
state type and rendering as :mod:`sokoban`. Puzzles must be enclosed by walls.
"""

from __future__ import annotations

from .base import DELTAS
from .sokoban import SokobanEnv, SokobanState


class PushPushEnv(SokobanEnv):
    env_name = "pushpush"

    def _load(self, spec):
        lv = super()._load(spec)
        w = lv.walls
        if not (w[0, :].all() and w[-1, :].all() and w[:, 0].all() and w[:, -1].all()):
            raise ValueError(f"PushPush puzzle {spec.puzzle_id} must be enclosed by walls")
        return lv

    def _transition(self, state: SokobanState, action: int):
        walls = self.level.walls
        dr, dc = DELTAS[action]
        r, c = state.player
        nr, nc = r + dr, c + dc
        if walls[nr, nc]:
            return state, False, False
        boxes = state.boxes
        if (nr, nc) in boxes:
            br, bc = nr + dr, nc + dc
            if walls[br, bc] or (br, bc) in boxes:
                return state, False, False
            while not walls[br + dr, bc + dc] and (br + dr, bc + dc) not in boxes:
                br += dr
                bc += dc
            return SokobanState((nr, nc), frozenset((boxes - {(nr, nc)}) | {(br, bc)})), True, True
        return SokobanState((nr, nc), boxes), True, False
