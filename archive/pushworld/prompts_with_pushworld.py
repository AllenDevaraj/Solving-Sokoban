"""Prompts for Eureka-style reward search (adapted from Ma et al. 2023, arXiv:2310.12931).

The system prompt is fixed per environment (so it can be cached): task
description, rules, the environment's transition source, the read-only state
interface, code constraints and output format. The user message carries the
round-specific request: either the initial request, or the reward reflection
of the previous round (scores and per-component training statistics).

Nothing in these prompts refers to validation or test puzzles individually,
their ids, solutions or optimal lengths.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from ..rewards.state_views import VIEWS

ROOT = Path(__file__).resolve().parents[2]

TASKS = {
    "sokoban": """\
Environment: Sokoban on small grids (rooms up to 10x10 including the outer wall, 1-3 boxes).
The agent moves up/down/left/right. Walking into a box pushes it one cell if the cell beyond is
free floor; boxes cannot be pulled, and a box cannot push another box. Walls and blocked pushes
leave the state unchanged (the step still counts). The episode ends with success when every box
is on a target, or is truncated after the action limit. Pushing a box into a corner or along a
wall away from targets can make the puzzle unsolvable for the rest of the episode.""",
    "pushworld": """\
Environment: PushWorld (DeepMind) on small grids (up to 12x12 including the outer wall).
Objects occupy one or more cells and keep their shape. The agent moves up/down/left/right and
pushes every object it touches in the direction of motion; pushed objects push further objects
(chains). If any object in the chain would hit a wall, nothing moves. Agent-only walls block the
agent but not other objects. Each puzzle has 1-2 goal objects, each with its own goal region of
the same shape; obstacles are movable objects without goals. The episode ends with success when
every goal object exactly covers its goal, or is truncated after the action limit.""",
}

SOURCE_FILES = {
    "sokoban": [("pushbench/environments/sokoban.py", None)],
    "pushworld": [("third_party/pushworld/puzzle.py", ["get_next_state", "is_goal_state"])],
}

LEARNER = """\
Learner: Double DQN (discount gamma = 0.99, Huber loss, epsilon-greedy exploration) trained on a
fixed set of training puzzles, one puzzle sampled per episode. Training action limit: {max_steps}
steps. Each candidate reward trains for {steps:,} environment steps. Candidates are ranked only by
the fraction of held-out validation puzzles solved by the greedy policy within {eval_limit} actions;
the reward value itself is not part of the score."""

INTERFACE = """\
Write a Python reward function with this interface:

    def prepare(static: dict) -> dict:
        # optional; called once at the start of every episode (cached per puzzle);
        # use it for per-puzzle precomputation such as BFS distance maps
        ...
    def compute_reward(prev: dict, next: dict, event: dict, static: dict, cache: dict) -> tuple[float, dict]:
        # called after every step; prev/next describe the state before/after the action
        # return (reward, components) where components maps short names to the float value
        # of each additive term in this step's reward
        ...

Available inputs (read-only numpy arrays; do not modify them):
{spec}
Rules for the code:
- No imports. `np` (numpy), `math` and `deque` (collections.deque) are already available.
- No file, network or system access; no classes, globals, eval/exec or attribute names starting with "_".
- Must be fast: compute_reward should take well under 100 microseconds; put expensive work in prepare().
- Return a finite float with |reward| <= 1000, and a dict of finite floats.
- Use only the inputs above. You have no access to solutions or other puzzles.

Output: a short explanation, then exactly one ```python code block containing the complete code."""

TIPS = """\
Analyse the feedback and write an improved reward function. Some useful observations:
(1) If the success rate stays near zero, consider rewriting the whole reward function.
(2) If a component's values are nearly identical across training, the agent cannot use it; rescale or drop it.
(3) If one component is orders of magnitude larger than the others, rescale it.
(4) Successful puzzles end the episode early, so per-step bonuses that accumulate can make the agent avoid finishing.
Describe briefly what you change and why, then give the complete code."""


def _source(env_name: str) -> str:
    parts = []
    for rel, funcs in SOURCE_FILES[env_name]:
        text = (ROOT / rel).read_text()
        if funcs:
            ns = {}
            if "pushworld" in rel:
                from third_party.pushworld import puzzle as mod

                ns = {f: inspect.getsource(getattr(mod.PushWorldPuzzle, f)) for f in funcs}
            text = "\n".join(ns.values())
        parts.append(f"# --- {rel} ---\n{text}")
    return "\n".join(parts)


def system_prompt(env_name: str, max_steps: int, steps: int, eval_limit: int) -> str:
    spec = VIEWS[env_name][2]
    return "\n\n".join([
        "You are a reward engineer. You write reward functions that help reinforcement-learning agents "
        "learn to solve pushing puzzles they have not seen before.",
        TASKS[env_name],
        LEARNER.format(max_steps=max_steps, steps=steps, eval_limit=eval_limit),
        "Environment transition source code (reference):\n```python\n" + _source(env_name) + "\n```",
        INTERFACE.format(spec=spec),
    ])


def initial_user_prompt() -> str:
    return ("Write a reward function that makes the agent solve as many unseen puzzles as possible "
            "within the training budget.")


def reflection_prompt(round_results: list[dict], best: dict | None) -> str:
    lines = ["Results of the previous round of candidate rewards:"]
    for r in round_results:
        lines.append(f"\n## Candidate {r['candidate_id']}")
        if r.get("error"):
            lines.append(f"Rejected: {r['error']}")
            continue
        lines.append(f"validation success rate: {r['val_success']:.3f}  (training-episode success at checkpoints: "
                     + ", ".join(f"{x:.2f}" for x in r.get("train_success_curve", [])) + ")")
        lines.append("mean episode length at checkpoints: " + ", ".join(f"{x:.1f}" for x in r.get("ep_len_curve", [])))
        for name, curve in sorted(r.get("component_curves", {}).items()):
            lines.append(f"component {name!r} (mean per-episode sum): " + ", ".join(f"{x:.3g}" for x in curve))
    if best is not None:
        lines.append(f"\nThe best reward so far is candidate {best['candidate_id']} "
                     f"(validation success {best['val_success']:.3f}). Its code:\n```python\n{best['code']}```")
    lines.append("\n" + TIPS)
    return "\n".join(lines)
