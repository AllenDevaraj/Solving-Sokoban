"""Probes saved DQN-family checkpoints (CPU): greedy-action histogram and entropy on a fixed state set,
agreement with the previous checkpoint, action gap, and for C51 the mass on the edge atoms and the largest
atom probability (uniform = 1/51 = 0.020). Usage: python scripts/c51_probe.py <run> [<run> ...]
"""
import sys, json, math
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from eval_test import load_agent
from pushbench.data.manifest import load_split
from pushbench.environments.sokoban import SokobanEnv
torch.set_num_threads(1)
dev = torch.device("cpu")
# fixed state set: start states of the 1-box val puzzles + states along a random-walk from each (seeded)
P = [p for p in load_split("sokoban", "v1", "val") if p.meta["n_boxes"] == 1]
env = SokobanEnv(P, obs_hw=(10, 10), max_steps=120)
rng = np.random.default_rng(0); S = []
for p in P:
    o, _ = env.reset(options={"puzzle_id": p.puzzle_id}); S.append(o)
    for t in range(30):
        o, r, term, trunc, _ = env.step(int(rng.integers(4)))
        if t % 6 == 5: S.append(o)
        if term or trunc: break
S = torch.as_tensor(np.stack(S))
print("states", len(S))
def probe(run, steps):
    prev = None
    for st in steps:
        ck = ROOT / "results" / run / "checkpoints" / f"step_{st:09d}.pt"
        if not ck.exists(): continue
        agent, cfg, step, _ = load_agent(ck, dev); net = agent.online; net.eval()
        with torch.no_grad():
            q = net(S)
            a = q.argmax(1)
            top2 = q.topk(2, 1).values; gap = (top2[:, 0] - top2[:, 1])
            hist = torch.bincount(a, minlength=4).float() / len(a)
            ent = -(hist[hist > 0] * hist[hist > 0].log()).sum().item() / math.log(4)
            line = f"{run[18:]:28s} {st//1000:4d}k  greedy-hist {np.round(hist.numpy(),2)} ent {ent:.2f}  Qmean {q.mean():.3f} Qstd-across-actions {q.std(1).mean():.4f} gap {gap.mean():.4f}"
            if prev is not None: line += f"  same-action-as-prev {(a == prev).float().mean():.2f}"
            prev = a
            if getattr(agent.cfg, "distributional", False):
                pr = net.log_probs(S).exp()  # (N, A, K)
                line += f"  mass@lo {pr[..., 0].mean():.3f} mass@hi {pr[..., -1].mean():.3f} max-atom-prob {pr.max(-1).values.mean():.3f}"
        print(line, flush=True)
steps = [50000, 100000, 150000, 200000]
for run in sys.argv[1:]:
    probe(run, steps)
