"""Sokoban with four directional actions (push only, no pull).

Puzzles use the standard XSB text format::

    # wall   ' ' floor   . target   $ box   * box on target   @ player   + player on target

Cells beyond the end of a ragged line are walls. A puzzle is solved when every
box is on a target. Moving into a wall, or pushing a box into a wall or another
box, leaves the state unchanged (the step still counts).

Observation channels: 0 wall (padding counts as wall), 1 target, 2 box, 3 player.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .base import DELTAS, PuzzleEnv, PuzzleSpec

CH_WALL, CH_TARGET, CH_BOX, CH_PLAYER = range(4)


class SokobanState(NamedTuple):
    player: tuple[int, int]
    boxes: frozenset  # of (row, col)


@dataclass
class SokobanLevel:
    walls: np.ndarray  # (H, W) bool
    targets: np.ndarray  # (H, W) bool
    target_list: tuple
    player: tuple[int, int]
    boxes: frozenset
    static_obs: np.ndarray  # (C, obs_h, obs_w) uint8 with walls+targets filled

    @property
    def shape(self):
        return self.walls.shape


def parse_xsb(text: str):
    lines = [ln.rstrip("\n") for ln in text.strip("\n").split("\n")]
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(";")]
    h, w = len(lines), max(len(ln) for ln in lines)
    walls = np.ones((h, w), dtype=bool)
    targets = np.zeros((h, w), dtype=bool)
    boxes, player = set(), None
    for r, ln in enumerate(lines):
        for c, ch in enumerate(ln):
            if ch == "#":
                continue
            walls[r, c] = False
            if ch in ".*+":
                targets[r, c] = True
            if ch in "$*":
                boxes.add((r, c))
            if ch in "@+":
                if player is not None:
                    raise ValueError("multiple players")
                player = (r, c)
            if ch not in " .$*@+-_":
                raise ValueError(f"unknown XSB char {ch!r}")
    if player is None:
        raise ValueError("no player")
    if len(boxes) != int(targets.sum()) or not boxes:
        raise ValueError(f"{len(boxes)} boxes vs {int(targets.sum())} targets")
    return walls, targets, player, frozenset(boxes)


def to_xsb(walls: np.ndarray, targets: np.ndarray, player, boxes) -> str:
    h, w = walls.shape
    rows = []
    for r in range(h):
        row = []
        for c in range(w):
            if walls[r, c]:
                row.append("#")
                continue
            t, b, p = targets[r, c], (r, c) in boxes, (r, c) == tuple(player)
            row.append("*" if (b and t) else "$" if b else "+" if (p and t) else "@" if p else "." if t else " ")
        rows.append("".join(row))
    return "\n".join(rows)


class SokobanEnv(PuzzleEnv):
    env_name = "sokoban"
    num_channels = 4

    def _load(self, spec: PuzzleSpec) -> SokobanLevel:
        walls, targets, player, boxes = parse_xsb(spec.text)
        h, w = walls.shape
        oh, ow = self.obs_hw
        if h > oh or w > ow:
            raise ValueError(f"puzzle {spec.puzzle_id} is {h}x{w}, obs is {oh}x{ow}")
        static = np.zeros((self.num_channels, oh, ow), dtype=np.uint8)
        static[CH_WALL] = 1
        static[CH_WALL, :h, :w] = walls
        static[CH_TARGET, :h, :w] = targets
        tl = tuple(map(tuple, np.argwhere(targets)))
        return SokobanLevel(walls, targets, tl, player, boxes, static)

    def _initial_state(self) -> SokobanState:
        return SokobanState(self.level.player, self.level.boxes)

    def _transition(self, state: SokobanState, action: int):
        walls = self.level.walls
        dr, dc = DELTAS[action]
        r, c = state.player
        nr, nc = r + dr, c + dc
        if walls[nr, nc]:
            return state, False, False
        if (nr, nc) in state.boxes:
            br, bc = nr + dr, nc + dc
            if walls[br, bc] or (br, bc) in state.boxes:
                return state, False, False
            boxes = (state.boxes - {(nr, nc)}) | {(br, bc)}
            return SokobanState((nr, nc), frozenset(boxes)), True, True
        return SokobanState((nr, nc), state.boxes), True, False

    def _is_solved(self, state: SokobanState) -> bool:
        t = self.level.targets
        return all(t[b] for b in state.boxes)

    def _encode(self, state: SokobanState) -> np.ndarray:
        obs = self.level.static_obs.copy()
        for b in state.boxes:
            obs[CH_BOX][b] = 1
        obs[CH_PLAYER][state.player] = 1
        return obs

    # ----- extras --------------------------------------------------------
    def boxes_on_target(self, state: SokobanState) -> int:
        t = self.level.targets
        return sum(1 for b in state.boxes if t[b])

    def render(self, state: SokobanState | None = None, cell: int = 16) -> np.ndarray:
        state = self.state if state is None else state
        lv = self.level
        h, w = lv.walls.shape
        img = np.full((h * cell, w * cell, 3), 235, dtype=np.uint8)
        colors = {"wall": (60, 60, 70), "target": (230, 170, 60), "box": (150, 95, 40),
                  "box_ok": (60, 160, 70), "player": (50, 110, 220)}

        def fill(r, c, col, inset=0):
            img[r * cell + inset:(r + 1) * cell - inset, c * cell + inset:(c + 1) * cell - inset] = col

        for r in range(h):
            for c in range(w):
                if lv.walls[r, c]:
                    fill(r, c, colors["wall"])
                elif lv.targets[r, c]:
                    fill(r, c, colors["target"], inset=cell // 3)
        for b in state.boxes:
            fill(*b, colors["box_ok"] if lv.targets[b] else colors["box"], inset=2)
        fill(*state.player, colors["player"], inset=3)
        return img
