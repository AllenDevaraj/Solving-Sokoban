"""Eureka-style reward search (adaptation of Ma et al. 2023 to grid puzzles).

Loop, per environment:
  1. sample K reward programs from the LLM (fixed, cached system prompt);
  2. statically check each program and smoke-test it on random rollouts over
     *training* puzzles; failures are recorded and fed back like execution errors;
  3. train Double DQN with each valid candidate (separate subprocess, wall-clock limit);
  4. score each candidate by validation success rate (greedy policy);
  5. build the reward reflection (scores, training curves, per-component
     statistics) and ask for revised candidates; repeat for R rounds;
  6. re-train the top candidates with extra seeds and select by mean validation
     success; freeze the winner into ``pushbench/rewards/generated/``.

Everything is logged under ``out_dir``: prompts, raw responses, extracted code,
validation errors, run summaries, LLM usage and cost, training compute.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..data.manifest import load_split
from ..environments import make_env
from ..rewards.generated import GENERATED_DIR, GeneratedReward
from .llm import extract_code
from .prompts import initial_user_prompt, reflection_prompt, system_prompt
from .sandbox import RewardCodeError, Timer

ROOT = Path(__file__).resolve().parents[2]


def smoke_test(src: str, env_name: str, env_cfg: dict, n_puzzles: int = 20, steps: int = 1500, seed: int = 0,
               max_us: float = 500.0) -> dict:
    """Runs the candidate on random rollouts over training puzzles. Raises RewardCodeError."""
    try:
        rf = GeneratedReward(src, env_name)
    except RewardCodeError:
        raise
    rng = np.random.default_rng(seed)
    specs = load_split(env_name, env_cfg["train_puzzles"]["dataset"], env_cfg["train_puzzles"]["split"])
    specs = [specs[i] for i in rng.choice(len(specs), size=min(n_puzzles, len(specs)), replace=False)]
    kw = dict(env_cfg.get("env_kwargs") or {})
    env = make_env(env_name, specs, obs_hw=tuple(env_cfg["obs_hw"]), max_steps=env_cfg["max_steps"], reward_fn=rf, **kw)
    timer = Timer()
    rewards = []
    try:
        env.reset(seed=seed)
        for _ in range(steps):
            with timer:
                _, r, te, tr, _ = env.step(int(rng.integers(4)))
            rewards.append(r)
            if te or tr:
                env.reset()
    except RewardCodeError:
        raise
    except Exception as e:  # noqa: BLE001 - any runtime error in generated code is a rejection
        raise RewardCodeError(f"runtime error during rollout: {type(e).__name__}: {e}") from e
    if timer.mean_us > max_us:
        raise RewardCodeError(f"too slow: {timer.mean_us:.0f} us per step including env (limit {max_us:.0f})")
    r = np.array(rewards)
    return dict(step_us=round(timer.mean_us, 1), reward_mean=float(r.mean()), reward_std=float(r.std()),
                reward_min=float(r.min()), reward_max=float(r.max()))


def _launch(config: dict, run_dir: Path, timeout_s: float) -> subprocess.Popen:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launch_config.json").write_text(json.dumps(config, indent=2))
    log = open(run_dir / "stdout.log", "w")
    return subprocess.Popen([sys.executable, "-m", "pushbench.reward_search.worker", str(run_dir / "launch_config.json"),
                             str(run_dir)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONPATH": str(ROOT)})


def run_parallel(jobs: list[tuple[dict, Path]], workers: int, timeout_s: float) -> list[dict]:
    """Runs training jobs in subprocesses, at most ``workers`` at a time. Returns summaries (or errors)."""
    results: list[dict | None] = [None] * len(jobs)
    pending = list(range(len(jobs)))
    running: dict[int, tuple[subprocess.Popen, float]] = {}
    while pending or running:
        while pending and len(running) < workers:
            i = pending.pop(0)
            running[i] = (_launch(jobs[i][0], jobs[i][1], timeout_s), time.time())
        time.sleep(2)
        for i, (p, t0) in list(running.items()):
            if p.poll() is None and time.time() - t0 > timeout_s:
                p.kill()
                p.wait()
                results[i] = {"error": f"training exceeded {timeout_s:.0f}s wall-clock"}
                del running[i]
            elif p.poll() is not None:
                summ = jobs[i][1] / "summary.json"
                if p.returncode == 0 and summ.exists():
                    results[i] = json.loads(summ.read_text())
                else:
                    tail = (jobs[i][1] / "stdout.log").read_text()[-1500:]
                    results[i] = {"error": f"training failed (exit {p.returncode}): {tail}"}
                results[i]["wall_clock_s"] = round(time.time() - t0, 1)
                del running[i]
    return results


def _feedback_from_summary(s: dict) -> dict:
    """Maps a trainer summary to the reflection fields (tolerates missing keys)."""
    curve = s.get("eval_curve") or []
    comps = s.get("component_curves") or {}
    if not comps and curve and isinstance(curve[0], dict) and "components" in curve[0]:
        names = sorted({k for c in curve for k in (c.get("components") or {})})
        comps = {n: [float((c.get("components") or {}).get(n, float("nan"))) for c in curve] for n in names}
    return dict(
        val_success=float(s.get("best_val_success", s.get("final_val_success", 0.0)) or 0.0),
        final_val_success=float(s.get("final_val_success", 0.0) or 0.0),
        train_success_curve=[float(c.get("train_success", float("nan"))) for c in curve if isinstance(c, dict)],
        ep_len_curve=[float(c.get("train_ep_len", float("nan"))) for c in curve if isinstance(c, dict)],
        component_curves=comps,
    )


def search(env_name: str, base_config: dict, llm, out_dir: Path, rounds: int = 3, k: int = 4,
           steps: int = 100_000, seed: int = 0, workers: int = 2, timeout_s: float = 3 * 3600,
           shortlist: int = 2, recheck_seeds: tuple[int, ...] = (1, 2), freeze_name: str | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = base_config["env"]
    eval_limit = (base_config.get("eval") or {}).get("action_limit") or env_cfg["max_steps"]
    sys_prompt = system_prompt(env_name, env_cfg["max_steps"], steps, eval_limit)
    (out_dir / "system_prompt.txt").write_text(sys_prompt)

    def cand_config(path: Path, s: int) -> dict:
        cfg = copy.deepcopy(base_config)
        cfg["env"]["reward"] = f"generated:{path.resolve()}"
        cfg.setdefault("train", {})["total_steps"] = steps
        cfg["train"]["seed"] = s
        return cfg

    t_start = time.time()
    all_cands: list[dict] = []
    best = None
    prev_round = []
    for r in range(rounds):
        rdir = out_dir / f"round{r}"
        rdir.mkdir(exist_ok=True)
        user = initial_user_prompt() if r == 0 else reflection_prompt(prev_round, best)
        (rdir / "user_prompt.txt").write_text(user)
        responses = llm.sample(sys_prompt, user, k, tag=f"{env_name}/round{r}")
        cands, jobs = [], []
        for i, resp in enumerate(responses):
            cid = f"r{r}c{i}"
            (rdir / f"{cid}_response.md").write_text(resp.text)
            c = dict(candidate_id=cid, round=r, llm_model=resp.model, llm_cost_usd=resp.cost_usd, llm_usage=resp.usage,
                     stop_reason=resp.stop_reason)
            code = extract_code(resp.text)
            if code is None:
                c["error"] = "no python code block found in the response"
            else:
                path = rdir / f"{cid}.py"
                path.write_text(code)
                c["code"], c["path"] = code, str(path)
                try:
                    c["smoke"] = smoke_test(code, env_name, env_cfg, seed=seed)
                except RewardCodeError as e:
                    c["error"] = str(e)
            if "error" not in c:
                jobs.append((cand_config(Path(c["path"]), seed), rdir / f"{cid}_run_s{seed}"))
            cands.append(c)
        summaries = run_parallel(jobs, workers, timeout_s)
        it = iter(summaries)
        for c in cands:
            if "error" in c:
                continue
            s = next(it)
            c["run"] = {k_: v for k_, v in s.items() if k_ != "eval_curve"} if isinstance(s, dict) else s
            if s.get("error"):
                c["error"] = s["error"]
                continue
            c.update(_feedback_from_summary(s))
        (rdir / "candidates.json").write_text(json.dumps(cands, indent=2, default=str))
        all_cands += cands
        scored = [c for c in all_cands if "error" not in c]
        if scored:
            best = max(scored, key=lambda c: c["val_success"])
        prev_round = cands

    # shortlist re-check with fresh seeds (selection uses validation only)
    scored = sorted([c for c in all_cands if "error" not in c], key=lambda c: -c["val_success"])[:shortlist]
    jobs = [(cand_config(Path(c["path"]), s), out_dir / "recheck" / f"{c['candidate_id']}_s{s}")
            for c in scored for s in recheck_seeds]
    rech = run_parallel(jobs, workers, timeout_s)
    for j, c in enumerate(scored):
        vals = [c["val_success"]] + [_feedback_from_summary(x)["val_success"] for x in
                                     rech[j * len(recheck_seeds):(j + 1) * len(recheck_seeds)] if not x.get("error")]
        c["recheck_val"] = vals
        c["recheck_mean"] = float(np.mean(vals))
    winner = max(scored, key=lambda c: c["recheck_mean"]) if scored else None

    llm_cost = sum(c.get("llm_cost_usd") or 0.0 for c in all_cands)
    train_s = sum((c.get("run") or {}).get("wall_clock_s", 0) for c in all_cands) + sum(x.get("wall_clock_s", 0) for x in rech)
    report = dict(env=env_name, rounds=rounds, k=k, steps_per_candidate=steps, seed=seed, recheck_seeds=list(recheck_seeds),
                  llm_model_requested=getattr(llm, "model", None), llm_effort=getattr(llm, "effort", None),
                  llm_cost_usd=llm_cost,
                  llm_tokens={t: sum((c.get("llm_usage") or {}).get(t, 0) for c in all_cands) for t in
                              ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")},
                  candidate_env_steps=steps * (sum(1 for c in all_cands if "run" in c) + len(jobs)),
                  candidate_training_wall_clock_s=train_s, total_wall_clock_s=round(time.time() - t_start, 1),
                  n_candidates=len(all_cands), n_rejected=sum(1 for c in all_cands if "error" in c),
                  shortlist=[{k_: c.get(k_) for k_ in ("candidate_id", "val_success", "recheck_val", "recheck_mean")} for c in scored],
                  winner=None if winner is None else winner["candidate_id"])
    if winner is not None and freeze_name:
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        frozen = GENERATED_DIR / f"{freeze_name}.py"
        header = (f'"""Frozen Eureka-style reward for {env_name} (candidate {winner["candidate_id"]}, '
                  f'LLM {winner.get("llm_model")}).\nSelected by mean validation success {winner["recheck_mean"]:.3f} '
                  f'over seeds; search log: {out_dir}\n"""\n')
        frozen.write_text(header + winner["code"])
        shutil.copy(out_dir / "system_prompt.txt", GENERATED_DIR / f"{freeze_name}.system_prompt.txt")
        report["frozen_path"] = str(frozen)
    (out_dir / "search_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
