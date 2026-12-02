#!/usr/bin/env python
"""Packs the frozen best-validation checkpoints of finished experiments for a GitHub release.

    python scripts/pack_checkpoints.py expA_sokoban_v2 expB_sokoban_v2 --out release/sokoban-checkpoints-v1.tar

The archive keeps repository-relative paths (results/<run>/checkpoints/best.pt), so extracting it at
the repository root puts every file where scripts/eval_test.py expects it. It also contains
MODELS.json / MODELS.csv: run, method, seed, reward, checkpoint step, validation and test success,
size and SHA-256 of each file. Reads only files on disk; never loads a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = []
    for prefix in a.prefixes:
        for d in sorted(glob.glob(str(ROOT / "results" / f"{prefix}_*_s*"))):
            m = re.match(rf".*/{re.escape(prefix)}_(.+)_s(\d+)$", d)
            run = Path(d)
            ck = run / "checkpoints" / "best.pt"
            if not m or not ck.exists() or not (run / "summary.json").exists():
                continue
            s = json.loads((run / "summary.json").read_text())
            cfg = json.loads((run / "test_best.json").read_text()) if (run / "test_best.json").exists() else {}
            reward = "sparse" if prefix.startswith("expB") else "shaped"
            rows.append(dict(
                file=str(ck.relative_to(ROOT)), experiment=prefix, method=m.group(1), seed=int(m.group(2)), reward=reward,
                checkpoint_step=s.get("best_val_step"), val_success=s.get("best_val_success"),
                test_in_range=cfg.get("greedy", {}).get("in_range", {}).get("success_rate"),
                test_all=cfg.get("greedy", {}).get("ALL", {}).get("success_rate"),
                bytes=ck.stat().st_size, sha256=sha256(ck)))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(rows, indent=1).encode()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    meta_csv = buf.getvalue().encode()
    (out.parent / "MODELS.json").write_bytes(meta_json)
    (out.parent / "MODELS.csv").write_bytes(meta_csv)
    with tarfile.open(out, "w") as tar:
        for name, data in (("MODELS.json", meta_json), ("MODELS.csv", meta_csv)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for r in rows:
            tar.add(ROOT / r["file"], arcname=r["file"])
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(rows)} checkpoints)")
    print(f"archive sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
