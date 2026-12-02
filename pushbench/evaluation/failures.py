"""Post-hoc analysis of evaluation episodes (no policy needed, only the action strings).

For every episode:
  * ``noop_frac``: fraction of actions that changed nothing (walking into walls,
    blocked pushes);
  * ``revisit_frac``: fraction of steps that returned to an already-visited state
    (loops are common for greedy policies).

For every failed episode, the final state is classified by exhaustive push-level
search (``solvers/push_solver.py``):
  * ``deadlock``: the solver exhausts the state space with sound pruning, so the puzzle is
    provably unsolvable from the final state. Unsolvability is monotone along a
    trajectory, so binary search finds ``fatal_step``: the first action after which
    the puzzle could no longer be solved (and whether it was a push);
  * ``timeout_solvable``: A* solves the final state; ``remaining_opt_len`` is the
    optimal number of moves still needed;
  * ``unknown``: A* hit its budget (neither proven solvable nor unsolvable).
"""

from __future__ import annotations

from ..environments import make_env
from ..environments.base import ACTION_NAMES, PuzzleSpec
from ..solvers.push_solver import solve_env


def _trajectory(env, actions: str):
    s = env._initial_state()
    states, pushed, noops = [s], [], 0
    for ch in actions:
        n, moved, p = env._transition(s, ACTION_NAMES.index(ch))
        noops += int(not moved)
        pushed.append(bool(p))
        states.append(n)
        s = n
    return states, pushed, noops


def analyse_episode(env_name: str, spec: PuzzleSpec, record: dict, obs_hw=(10, 10), budget: int = 50_000) -> dict:
    env = make_env(env_name, [spec], obs_hw=obs_hw, max_steps=10**6)
    env.reset()
    actions = record.get("actions") or ""
    states, pushed, noops = _trajectory(env, actions)
    n = max(1, len(actions))
    seen, revisits = set(), 0
    for s in states:
        revisits += int(s in seen)
        seen.add(s)
    out = dict(puzzle_id=spec.puzzle_id, tier=spec.tier, success=record["success"], steps=len(actions),
               noop_frac=noops / n, revisit_frac=revisits / n, distinct_states=len(seen))
    if record["success"]:
        out["outcome"] = "success"
        return out

    def status(i):
        return solve_env(env, max_expansions=budget, start=states[i]).status

    final_res = solve_env(env, max_expansions=budget, start=states[-1])
    final = final_res.status
    if final == "solved":
        out["outcome"] = "timeout_solvable"
        out["remaining_opt_len"] = final_res.length
    elif final == "budget":
        out["outcome"] = "unknown"
    else:
        out["outcome"] = "deadlock"
        lo, hi = 0, len(states) - 1  # states[lo] solvable-or-unknown, states[hi] unsolvable
        if status(0) == "unsolvable":
            out["fatal_step"] = 0
            return out
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if status(mid) == "unsolvable":
                hi = mid
            else:
                lo = mid
        out["fatal_step"] = hi  # 1-based count of actions taken when the deadlock happened
        out["fatal_action_was_push"] = pushed[hi - 1]
        out["fatal_step_frac"] = hi / len(actions)
    return out


def summarise_outcomes(rows: list[dict]) -> dict:
    import numpy as np

    def block(rs):
        n = len(rs)
        fails = [r for r in rs if not r["success"]]
        dl = [r for r in fails if r["outcome"] == "deadlock"]
        d = dict(n=n, success_rate=sum(r["success"] for r in rs) / n if n else float("nan"),
                 deadlock_rate=len(dl) / n if n else float("nan"),
                 timeout_solvable_rate=sum(r["outcome"] == "timeout_solvable" for r in fails) / n if n else float("nan"),
                 unknown_rate=sum(r["outcome"] == "unknown" for r in fails) / n if n else float("nan"),
                 mean_noop_frac=float(np.mean([r["noop_frac"] for r in rs])) if rs else float("nan"),
                 mean_revisit_frac=float(np.mean([r["revisit_frac"] for r in rs])) if rs else float("nan"))
        if dl:
            d["median_fatal_step"] = float(np.median([r["fatal_step"] for r in dl]))
            d["fatal_by_push_frac"] = float(np.mean([r.get("fatal_action_was_push", True) for r in dl]))
        return d

    out = {"ALL": block(rows)}
    for t in sorted({r["tier"] for r in rows}):
        out[t] = block([r for r in rows if r["tier"] == t])
    return out
