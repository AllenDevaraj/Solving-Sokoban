"""Subprocess entry point: train one reward candidate and write summary.json.

    python -m pushbench.reward_search.worker <config.json> <run_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    cfg_path, run_dir = sys.argv[1], Path(sys.argv[2])
    config = json.loads(Path(cfg_path).read_text())
    from pushbench.training.train import run_training

    summary = run_training(config, run_dir, use_tb=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
