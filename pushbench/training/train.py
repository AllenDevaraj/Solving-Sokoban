"""Training entry point for every learner.

Usage::

    python -m pushbench.training.train --config configs/experiments/X.yaml \
        [--algo double_dqn] [--override train.seed=3 env.max_steps=150] [--resume] [--run-name NAME]

Config layout (experiment file; the algorithm preset is merged under ``algo``)::

    run_name: optional              # default: <experiment>_<algo>_s<seed>
    algo_preset: double_dqn         # name in configs/algos/ or a path
    algo_by_type: {dqn: {...}, ppo: {...}}   # overrides applied only to presets of that type
    algo: {...}                     # overrides of preset values (all types; wins over algo_by_type)
    env:
      name: sokoban
      obs_hw: [10, 10]
      max_steps: 120
      reward: sparse                # sparse | hand | generated:<path>
      reward_kwargs: {}
      value_range: [-10, 10]        # used for C51 support when algo.v_min/v_max are null
      train_puzzles: {dataset: NAME, split: train}   # or {inline: [XSB, ...]}
      eval_puzzles:  {dataset: NAME, split: valid}
    train:
      total_steps: 1000000          # environment transitions summed over parallel envs
      seed: 0
      device: auto
      log_every: 10000
      save_replay: false            # include replay in the resume checkpoint (exact resume)
    eval:
      every: 50000
      action_limit: null            # default env.max_steps
      batch: 64
      max_puzzles: null
    checkpoint:
      every: 50000

Outputs go to ``results/<run_name>/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..agents.dqn import DQNAgent, DQNConfig
from ..agents.ppo import PPOAgent, PPOConfig
from ..environments import make_env
from ..environments.base import PuzzleSpec
from ..environments.vector import SyncVectorEnv
from ..evaluation.evaluate import evaluate
from ..rewards import make_reward
from .curriculum import make_curriculum

ROOT = Path(__file__).resolve().parents[2]
ALGO_DIR = ROOT / "configs" / "algos"

DEFAULTS = {
    "run_name": None,
    "results_dir": "results",
    "algo_preset": None,
    "algo": {},
    "env": {"name": "sokoban", "obs_hw": [10, 10], "max_steps": 120, "reward": "sparse",
            "reward_kwargs": {}, "value_range": [-10.0, 10.0], "env_kwargs": {}},
    "train": {"total_steps": 100_000, "seed": 0, "device": "auto", "log_every": 10_000, "save_replay": False},
    "eval": {"every": 50_000, "action_limit": None, "batch": 64, "max_puzzles": None},
    "checkpoint": {"every": 50_000},
}


# ----------------------------------------------------------------------------- config
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_preset(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.suffix:
        p = ALGO_DIR / f"{name_or_path}.yaml"
    with open(p) as f:
        d = yaml.safe_load(f)
    return d.get("algo", d)


def apply_override(cfg: dict, item: str) -> None:
    key, _, raw = item.partition("=")
    if not _:
        raise ValueError(f"override must be key=value, got {item!r}")
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)


def build_config(exp: dict | str, algo: str | None = None, overrides=()) -> dict:
    if isinstance(exp, (str, Path)):
        with open(exp) as f:
            exp_d = yaml.safe_load(f)
        exp_name = Path(exp).stem
    else:
        exp_d, exp_name = exp, exp.get("experiment", "inline")
    cfg = deep_merge(DEFAULTS, exp_d)
    for o in overrides:  # first pass so --override algo_preset=... works
        apply_override(cfg, o)
    preset_name = algo or cfg.get("algo_preset")
    if not preset_name:
        raise ValueError("no algorithm: set algo_preset in the config or pass --algo")
    cfg["algo_preset"] = preset_name
    preset = load_preset(preset_name)
    by_type = (cfg.get("algo_by_type") or {}).get(preset.get("type", "dqn"), {})
    cfg["algo"] = deep_merge(deep_merge(preset, by_type), cfg.get("algo") or {})
    for o in overrides:  # second pass so algo.* overrides beat the preset
        apply_override(cfg, o)
    cfg.setdefault("experiment", exp_name)
    if cfg["eval"]["action_limit"] is None:
        cfg["eval"]["action_limit"] = cfg["env"]["max_steps"]
    if not cfg.get("run_name"):
        cfg["run_name"] = f"{cfg['experiment']}_{Path(str(preset_name)).stem}_s{cfg['train']['seed']}"
    return cfg


# ----------------------------------------------------------------------------- data
def load_puzzles(env_name: str, spec: dict | None, max_n: int | None = None) -> list[PuzzleSpec]:
    if spec is None:
        raise ValueError("puzzle source missing")
    if "inline" in spec:
        out = [PuzzleSpec(f"inline-{i}", env_name, "inline", t, tier=spec.get("tier", ""))
               for i, t in enumerate(spec["inline"])]
    else:
        from ..data.manifest import load_split  # owned by the data module

        out = list(load_split(env_name, spec["dataset"], spec["split"]))
    # optional subset, e.g. {meta: {n_boxes: [1]}, tier: [in_range]}; used for diagnostics/curricula
    for key, allowed in (spec.get("meta_filter") or {}).items():
        allowed = set(allowed if isinstance(allowed, (list, tuple)) else [allowed])
        out = [p for p in out if p.meta.get(key) in allowed]
    if spec.get("tiers"):
        out = [p for p in out if p.tier in set(spec["tiers"])]
    if not out:
        raise ValueError(f"puzzle filter left no puzzles: {spec}")
    if max_n is not None:
        out = out[: int(max_n)]
    return out


# ----------------------------------------------------------------------------- system info
def system_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "argv": sys.argv,
    }
    try:
        import gymnasium

        info["gymnasium"] = gymnasium.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import subprocess

        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, timeout=5).stdout.strip() or None
    except Exception:  # pragma: no cover
        info["git_commit"] = None
    return info


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(d: dict) -> None:
    random.setstate(d["python"])
    np.random.set_state(d["numpy"])
    # RNG states must be CPU ByteTensors; torch.load(map_location="cuda") moves them to the GPU, which made
    # every resume of a GPU run fail with "RNG state must be a torch.ByteTensor".
    torch.set_rng_state(d["torch"].cpu())
    if d.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in d["cuda"]])


# ----------------------------------------------------------------------------- logging
class RunLogger:
    def __init__(self, run_dir: Path, use_tb: bool = True):
        self.run_dir = run_dir
        self.metrics = open(run_dir / "metrics.jsonl", "a")
        self.tb = None
        if use_tb:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb = SummaryWriter(str(run_dir / "tb"))
            except Exception:  # pragma: no cover - tensorboard optional
                self.tb = None

    def log(self, kind: str, step: int, **values) -> None:
        values = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in values.items()}
        rec = {"type": kind, "env_steps": int(step), **values}
        self.metrics.write(json.dumps(rec, default=float) + "\n")
        self.metrics.flush()
        if self.tb is not None:
            for k, v in values.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.tb.add_scalar(f"{kind}/{k}", v, step)

    def episode(self, step: int, ep: dict, components: dict) -> None:
        """One ``train_episode`` record per finished training episode (not sent to TensorBoard)."""
        rec = {"type": "train_episode", "env_steps": int(step)}
        rec.update({k: ep[k] for k in ("puzzle_id", "success", "steps", "pushes", "return")})
        rec["components"] = components
        self.metrics.write(json.dumps(rec, default=float) + "\n")

    def close(self) -> None:
        self.metrics.close()
        if self.tb is not None:
            self.tb.close()


class EpisodeWindow:
    """Running aggregate of training episodes (success, length, return, reward components)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = self.succ = 0
        self.steps = self.ret = 0.0
        self.components: dict[str, float] = {}

    def add(self, ep, components: dict | None = None):
        self.n += 1
        self.succ += int(ep["success"])
        self.steps += ep["steps"]
        self.ret += ep["return"]
        for k, v in (components or {}).items():
            self.components[k] = self.components.get(k, 0.0) + float(v)

    def components_mean(self) -> dict:
        return {k: v / self.n for k, v in self.components.items()} if self.n else {}

    def summary(self):
        if self.n == 0:
            return {"episodes": 0}
        return {"episodes": self.n, "success_rate": self.succ / self.n,
                "mean_steps": self.steps / self.n, "mean_return": self.ret / self.n}


# ----------------------------------------------------------------------------- trainer
class Trainer:
    def __init__(self, cfg: dict, resume: bool = False, use_tb: bool = True, run_dir: Path | str | None = None):
        self.cfg = cfg
        tcfg, ecfg = cfg["train"], cfg["env"]
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        elif Path(cfg["results_dir"]).is_absolute():
            self.run_dir = Path(cfg["results_dir"]) / cfg["run_name"]
        else:
            self.run_dir = ROOT / cfg["results_dir"] / cfg["run_name"]
        self.ckpt_dir = self.run_dir / "checkpoints"
        latest = self.ckpt_dir / "latest.pt"
        if self.run_dir.exists() and not resume and (self.run_dir / "metrics.jsonl").exists():
            raise FileExistsError(f"{self.run_dir} exists; pass --resume or choose another run_name")
        if resume and not latest.exists():
            raise FileNotFoundError(f"nothing to resume at {latest}")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        seed = int(tcfg["seed"])
        seed_everything(seed)
        dev = tcfg["device"]
        self.device = torch.device("cuda" if (dev == "auto" and torch.cuda.is_available()) else
                                   ("cpu" if dev == "auto" else dev))
        self.total_steps = int(tcfg["total_steps"])
        self.env_name = ecfg["name"]
        self.obs_hw = tuple(ecfg["obs_hw"])

        acfg = dict(cfg["algo"])
        self.algo_type = acfg.get("type", "dqn")
        gamma = float(acfg.get("gamma", 0.99))
        self.train_puzzles = load_puzzles(self.env_name, ecfg.get("train_puzzles"))
        self.eval_puzzles = load_puzzles(self.env_name, ecfg.get("eval_puzzles") or ecfg.get("train_puzzles"),
                                         cfg["eval"].get("max_puzzles"))
        # Shared training recipe, default off and identical for every algorithm: `curriculum:` block
        # and `env.augment_d4`. Training envs only; evaluation envs never see them.
        self.curriculum = make_curriculum(cfg.get("curriculum"), self.train_puzzles)
        train_env_kwargs = dict(ecfg.get("env_kwargs") or {})
        if ecfg.get("augment_d4"):
            train_env_kwargs["augment_d4"] = True
        if self.curriculum is not None:
            train_env_kwargs["sampler"] = self.curriculum.sample

        def env_fn():
            reward = make_reward(ecfg["reward"], self.env_name, gamma=gamma, **(ecfg.get("reward_kwargs") or {}))
            return make_env(self.env_name, self.train_puzzles, obs_hw=self.obs_hw, max_steps=int(ecfg["max_steps"]),
                            reward_fn=reward, **train_env_kwargs)

        if self.algo_type == "dqn":
            if acfg.get("distributional"):
                lo, hi = ecfg.get("value_range", [-10.0, 10.0])
                acfg["v_min"] = lo if acfg.get("v_min") is None else acfg["v_min"]
                acfg["v_max"] = hi if acfg.get("v_max") is None else acfg["v_max"]
            self.algo_cfg = DQNConfig.from_dict(acfg)
            num_envs = self.algo_cfg.num_envs
        elif self.algo_type == "ppo":
            self.algo_cfg = PPOConfig.from_dict(acfg)
            num_envs = self.algo_cfg.num_envs
        else:
            raise KeyError(f"unknown algo type {self.algo_type}")
        self.vec = SyncVectorEnv([env_fn for _ in range(num_envs)])
        obs_shape = self.vec.obs_shape
        Agent = DQNAgent if self.algo_type == "dqn" else PPOAgent
        self.agent = Agent(self.algo_cfg, obs_shape, self.vec.single_action_space.n, self.device,
                           self.total_steps, seed=seed + 10_000)

        self.env_steps = 0
        self.episodes_done = 0
        self.wall_time = 0.0
        self.eval_time = 0.0
        self.next_eval = 0
        self.next_ckpt = int(cfg["checkpoint"]["every"])
        self.next_log = int(tcfg["log_every"])
        self.window = EpisodeWindow()  # since the last "train" log record
        self.eval_window = EpisodeWindow()  # since the last eval/checkpoint record
        self.run_window = EpisodeWindow()  # whole run (reported in the summary)
        self.comp_acc = [dict() for _ in range(num_envs)]  # per-env running episode component sums
        self.resumed_from = None
        self.last_eval, self.last_eval_step = None, -1
        self.best_eval, self.best_eval_step = None, -1
        self.eval_history: list[dict] = []
        if resume:
            self._load(latest)
        else:
            self.obs, _ = self.vec.reset(seed=seed)
            with open(self.run_dir / "config.yaml", "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            with open(self.run_dir / "system.json", "w") as f:
                json.dump(system_info() | {"num_parameters": self.agent.num_parameters,
                                           "device": str(self.device)}, f, indent=2)
        self.logger = RunLogger(self.run_dir, use_tb=use_tb)
        if resume:
            self.logger.log("resume", self.env_steps, from_checkpoint=str(latest),
                            replay_restored=bool(self.resumed_from))
        elif self.curriculum is not None:
            self.logger.log("curriculum", self.env_steps, **self.curriculum.describe())

    # ----- checkpoint -------------------------------------------------------
    def _state(self, include_replay: bool) -> dict:
        d = {
            "agent": self.agent.state_dict(include_replay=include_replay),
            "env_steps": self.env_steps,
            "episodes_done": self.episodes_done,
            "wall_time": self.wall_time,
            "eval_time": self.eval_time,
            "next_eval": self.next_eval,
            "next_ckpt": self.next_ckpt,
            "next_log": self.next_log,
            "best_eval": self.best_eval,
            "best_eval_step": self.best_eval_step,
            "eval_history": self.eval_history,
            "rng": rng_state(),
            "env_rng": [e._rng.bit_generator.state for e in self.vec.envs],
            "config": self.cfg,
        }
        if self.curriculum is not None:
            d["curriculum"] = self.curriculum.state_dict()
        return d

    def save_checkpoint(self, tag: str | None = None) -> Path:
        include_replay = bool(self.cfg["train"].get("save_replay")) and self.algo_type == "dqn"
        latest = self.ckpt_dir / "latest.pt"
        torch.save(self._state(include_replay), str(latest) + ".tmp")
        os.replace(str(latest) + ".tmp", latest)
        path = self.ckpt_dir / f"{tag or f'step_{self.env_steps:09d}'}.pt"
        torch.save({"agent": self.agent.state_dict(include_replay=False), "env_steps": self.env_steps,
                    "config": self.cfg}, path)
        return path

    def _load(self, path: Path) -> None:
        d = torch.load(path, map_location=self.device, weights_only=False)
        restored = self.agent.load_state_dict(d["agent"])
        self.resumed_from = restored
        for k in ("env_steps", "episodes_done", "wall_time", "eval_time", "next_eval", "next_ckpt", "next_log",
                  "best_eval", "best_eval_step", "eval_history"):
            setattr(self, k, d[k])
        if self.eval_history:
            self.last_eval, self.last_eval_step = self.eval_history[-1]["summary"], self.eval_history[-1]["env_steps"]
        set_rng_state(d["rng"])
        for e, st in zip(self.vec.envs, d["env_rng"]):
            e._rng.bit_generator.state = st
        if self.curriculum is not None and d.get("curriculum"):
            self.curriculum.load_state_dict(d["curriculum"])
        # in-progress episodes at checkpoint time are discarded: every env starts a fresh episode
        self.obs, _ = self.vec.reset(seed=None)
        if self.algo_type == "dqn" and not restored:
            self.agent.pause_for_refill(self.env_steps)

    # ----- evaluation ---------------------------------------------------------
    def run_eval(self) -> dict:
        t0 = time.perf_counter()
        ecfg = self.cfg["eval"]
        res = evaluate(self.agent.policy_fn(), self.env_name, self.eval_puzzles, self.obs_hw,
                       int(ecfg["action_limit"]), batch=int(ecfg["batch"]),
                       env_kwargs=self.cfg["env"].get("env_kwargs") or {})
        dt = time.perf_counter() - t0
        self.eval_time += dt
        eval_dir = self.run_dir / "eval"
        eval_dir.mkdir(exist_ok=True)
        with open(eval_dir / f"step_{self.env_steps:09d}.jsonl", "w") as f:
            for r in res["records"]:
                f.write(json.dumps(r) + "\n")
        s = {k: v for k, v in res["summary"].items() if k != "by_tier"}
        # Secondary metric: the behaviour policy (epsilon-greedy for DQN family, sampling for PPO).
        # Deterministic greedy policies can repeat a no-op forever; this shows how much that costs.
        # Never used for checkpoint selection.
        if ecfg.get("stochastic", True) and hasattr(self.agent, "stochastic_policy_fn"):
            t1 = time.perf_counter()
            rs = evaluate(self.agent.stochastic_policy_fn(seed=int(ecfg.get("stochastic_seed", 12345)),
                                                          epsilon=float(ecfg.get("epsilon", 0.05))),
                          self.env_name, self.eval_puzzles, self.obs_hw, int(ecfg["action_limit"]),
                          batch=int(ecfg["batch"]), env_kwargs=self.cfg["env"].get("env_kwargs") or {})
            with open(eval_dir / f"step_{self.env_steps:09d}.stochastic.jsonl", "w") as f:
                for r in rs["records"]:
                    f.write(json.dumps(r) + "\n")
            s["success_rate_stochastic"] = rs["summary"]["success_rate"]
            res["summary"]["success_rate_stochastic"] = rs["summary"]["success_rate"]
            dt += time.perf_counter() - t1
            self.eval_time += time.perf_counter() - t1
        w = self.eval_window
        self.logger.log("eval", self.env_steps, **s, eval_seconds=dt,
                        train_episodes_since_eval=w.n,
                        train_success_since_eval=(w.succ / w.n) if w.n else None,
                        train_components_mean=w.components_mean())
        self.eval_window.reset()
        self.last_eval, self.last_eval_step = res["summary"], self.env_steps
        self.eval_history.append({"env_steps": self.env_steps, "summary": res["summary"]})
        if self.best_eval is None or res["summary"]["success_rate"] > self.best_eval["success_rate"]:
            # strict improvement keeps the earliest checkpoint among ties
            self.best_eval, self.best_eval_step = res["summary"], self.env_steps
            torch.save({"agent": self.agent.state_dict(include_replay=False), "env_steps": self.env_steps,
                        "eval": res["summary"], "config": self.cfg}, self.ckpt_dir / "best.pt")
        return res["summary"]

    # ----- main loop --------------------------------------------------------
    def _on_episodes(self, infos, done_mask) -> None:
        """Accumulates per-step reward components; logs finished episodes with their sums."""
        for i, info in enumerate(infos):
            acc = self.comp_acc[i]
            for k, v in (info.get("reward_components") or {}).items():
                acc[k] = acc.get(k, 0.0) + float(v)
        for i in np.flatnonzero(done_mask):
            ep = infos[i]["episode"]
            comps = self.comp_acc[i]
            self.comp_acc[i] = {}
            self.episodes_done += 1
            for w in (self.window, self.eval_window, self.run_window):
                w.add(ep, comps)
            self.logger.episode(self.env_steps, ep, comps)
            if self.curriculum is not None:
                event = self.curriculum.record(ep["puzzle_id"], ep["success"])
                if event:
                    self.logger.log("curriculum", self.env_steps, **event)

    def _periodic(self, extra: dict | None) -> None:
        if self.env_steps >= self.next_log:
            if self.curriculum is not None:
                extra = dict(extra or {}, curriculum_level=self.curriculum.max_level)
            self.logger.log("train", self.env_steps, **self.window.summary(), **(extra or {}),
                            grad_updates=self.agent.grad_updates, wall_time=self.wall_time,
                            sps=self.env_steps / max(self.wall_time, 1e-9))
            self.window.reset()
            self.next_log += int(self.cfg["train"]["log_every"])
        if self.env_steps >= self.next_eval:
            self.run_eval()
            self.next_eval += int(self.cfg["eval"]["every"])
        if self.env_steps >= self.next_ckpt:
            path = self.save_checkpoint()
            self.logger.log("checkpoint", self.env_steps, path=str(path.relative_to(self.run_dir)))
            self.next_ckpt += int(self.cfg["checkpoint"]["every"])

    def train(self) -> dict:
        """Runs training. Any exception (or Ctrl-C) still leaves a record: ``failure.json``
        and a ``summary.json`` with ``status`` "failed"/"interrupted", then re-raises."""
        try:
            return self._train()
        except BaseException as exc:  # noqa: BLE001 - every run must be logged, incl. crashes
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            write_failure(self.run_dir, self.cfg, exc, status=status, progress=self._progress())
            try:
                self.logger.log(status, self.env_steps, error=repr(exc))
                self.logger.close()
            except Exception:
                pass
            raise

    def _progress(self) -> dict:
        return {"env_steps": self.env_steps, "grad_updates": self.agent.grad_updates,
                "episodes": self.episodes_done, "wall_time": self.wall_time,
                "best_val_success": self.best_eval["success_rate"] if self.best_eval else None,
                "best_val_step": self.best_eval_step,
                "eval_curve": [{"env_steps": h["env_steps"], "success_rate": h["summary"]["success_rate"],
                                "success_rate_stochastic": h["summary"].get("success_rate_stochastic")}
                               for h in self.eval_history]}

    def _train(self) -> dict:
        t_start = time.perf_counter() - self.wall_time
        n = self.vec.num_envs
        if self.env_steps == 0 and self.next_eval == 0:  # untrained baseline point of the curve
            self.run_eval()
            self.next_eval = int(self.cfg["eval"]["every"])
        if self.algo_type == "dqn":
            last = None
            while self.env_steps < self.total_steps:
                actions = self.agent.act(self.obs, self.env_steps)
                next_obs, r, te, tr, infos = self.vec.step(actions)
                self.agent.observe(self.obs, actions, r, next_obs, te, tr, infos)
                self.obs = next_obs
                self.env_steps += n
                self._on_episodes(infos, te | tr)
                stats = self.agent.maybe_train(self.env_steps)
                last = stats or last
                self.wall_time = time.perf_counter() - t_start
                self._periodic(dict(last or {}, epsilon=self.agent.epsilon(self.env_steps)))
        else:
            # PPO consumes whole rollouts; never exceed the transition budget
            # (the actual count is recorded in summary.json).
            rollout = n * self.algo_cfg.num_steps
            while self.env_steps + rollout <= self.total_steps:

                def on_step(r, te, tr, infos):
                    self.env_steps += n
                    self._on_episodes(infos, te | tr)

                self.obs = self.agent.collect(self.vec, self.obs, on_step)
                stats = self.agent.update()
                self.wall_time = time.perf_counter() - t_start
                self._periodic(stats)
        self.wall_time = time.perf_counter() - t_start
        summary = self.last_eval if self.last_eval_step == self.env_steps else self.run_eval()
        self.save_checkpoint(tag="final")
        result = {"status": "completed", "run_dir": str(self.run_dir),
                  "final_val_success": summary["success_rate"],
                  "best_val_success": self.best_eval["success_rate"],
                  "best_val_step": self.best_eval_step,
                  "env_steps": self.env_steps, "grad_updates": self.agent.grad_updates,
                  "wall_time": self.wall_time, "eval_time": self.eval_time,
                  "sps": self.env_steps / max(self.wall_time, 1e-9),
                  "episodes": self.episodes_done,
                  "train_success_rate": (self.run_window.succ / self.run_window.n) if self.run_window.n else None,
                  "train_components_mean": self.run_window.components_mean(),
                  "final_eval": summary, "best_eval": self.best_eval,
                  "eval_curve": [{"env_steps": h["env_steps"], "success_rate": h["summary"]["success_rate"],
                                "success_rate_stochastic": h["summary"].get("success_rate_stochastic")}
                                 for h in self.eval_history],
                  "num_parameters": self.agent.num_parameters}
        if self.curriculum is not None:
            result["curriculum_final_level"] = self.curriculum.max_level
        if self.device.type == "cuda":
            result["max_gpu_mem_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(result, f, indent=2, default=float)
        self.logger.log("final", self.env_steps,
                        **{k: v for k, v in result.items() if not isinstance(v, (dict, list)) and k not in ("run_dir", "status")})
        self.logger.close()
        self.vec.close()
        return result


def write_failure(run_dir: Path, cfg: dict | None, exc: BaseException, status: str = "failed",
                  progress: dict | None = None) -> None:
    """Records a failed/crashed/interrupted run: ``failure.json`` plus a ``summary.json``
    with the same content, so every run directory has a summary whatever happened."""
    import traceback

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = {"status": status, "error": repr(exc),
           "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), **(progress or {"env_steps": 0}), "config": cfg}
    for name in ("failure.json", "summary.json"):
        with open(run_dir / name, "w") as f:
            json.dump(rec, f, indent=2, default=str)


def run_training(config: dict, run_dir: Path | str, resume: bool = False, use_tb: bool = True,
                 algo: str | None = None, overrides=()) -> dict:
    """Programmatic entry point (e.g. for reward-search workers in a subprocess).

    ``config`` may be an experiment dict (with ``algo_preset``) or an already resolved
    config; it is resolved with :func:`build_config` either way (idempotent). All outputs
    go to ``run_dir``. Returns the JSON-serialisable summary that is also written to
    ``run_dir/summary.json``: final/best validation success, best step, env steps,
    gradient updates, wall-clock, eval curve, and mean per-episode reward components.
    """
    cfg = build_config(copy.deepcopy(config), algo, overrides)
    run_dir = Path(run_dir)
    cfg["run_name"] = run_dir.name
    cfg["results_dir"] = str(run_dir.parent.resolve())
    if resume and (run_dir / "config.yaml").exists():
        with open(run_dir / "config.yaml") as f:
            cfg = yaml.safe_load(f)
    try:
        trainer = Trainer(cfg, resume=resume, use_tb=use_tb, run_dir=run_dir)
    except BaseException as exc:  # setup failures (bad config, missing data) are logged too
        if not isinstance(exc, FileExistsError):  # never overwrite another run's records
            write_failure(run_dir, cfg, exc, status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    return trainer.train()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--algo", default=None, help="algorithm preset name (configs/algos/<name>.yaml) or path")
    ap.add_argument("--override", nargs="*", default=[], help="dotted key=value (YAML-parsed)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-tb", action="store_true")
    args = ap.parse_args(argv)
    overrides = list(args.override)
    if args.run_name:
        overrides.append(f"run_name={args.run_name}")
    if args.resume:
        # resume uses the saved, resolved config of the run
        cfg = build_config(args.config, args.algo, overrides)
        saved = ROOT / cfg["results_dir"] / cfg["run_name"] / "config.yaml"
        if saved.exists():
            with open(saved) as f:
                cfg = yaml.safe_load(f)
    else:
        cfg = build_config(args.config, args.algo, overrides)
    try:
        trainer = Trainer(cfg, resume=args.resume, use_tb=not args.no_tb)
    except BaseException as exc:
        if not isinstance(exc, FileExistsError):
            base = Path(cfg["results_dir"]) if Path(cfg["results_dir"]).is_absolute() else ROOT / cfg["results_dir"]
            write_failure(base / cfg["run_name"], cfg, exc,
                          status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    result = trainer.train()
    print(json.dumps({k: v for k, v in result.items()}, indent=2, default=float))
    return result


if __name__ == "__main__":
    main()
