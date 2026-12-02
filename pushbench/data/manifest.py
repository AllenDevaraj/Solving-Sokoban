"""Puzzle manifests: ``datasets/<env>/<dataset>/<split>.jsonl``, one PuzzleSpec per line.

Splits are ``train``, ``val`` and ``test``. Test puzzles carry a ``tier`` so the
analysis can report in-range and harder tiers separately. ``MANIFEST.json`` in
the same folder records counts, generator settings, seeds, source commits and a
SHA-256 of every split file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..environments.base import PuzzleSpec

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "datasets"


def split_path(env_name: str, dataset: str, split: str) -> Path:
    return DATASETS / env_name / dataset / f"{split}.jsonl"


def load_split(env_name: str, dataset: str, split: str, tier: str | None = None) -> list[PuzzleSpec]:
    """Loads a split. ``tier`` filters test puzzles (e.g. "in_range")."""
    out = []
    with open(split_path(env_name, dataset, split)) as f:
        for line in f:
            d = json.loads(line)
            if tier is not None and d.get("tier") != tier:
                continue
            out.append(PuzzleSpec(d["puzzle_id"], d["env"], d["source"], d["text"], d.get("tier", ""), d.get("meta", {})))
    return out


def write_split(env_name: str, dataset: str, split: str, specs: list[PuzzleSpec]) -> str:
    path = split_path(env_name, dataset, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in specs:
            f.write(json.dumps(dict(puzzle_id=s.puzzle_id, env=s.env, source=s.source, tier=s.tier,
                                    text=s.text, meta=s.meta), sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()
