"""Split integrity: no layout (up to rotation/reflection) crosses splits; manifests are intact."""

import hashlib
import json

import numpy as np
import pytest

from pushbench.data.canonical import canonical_key, sokoban_key
from pushbench.data.manifest import DATASETS, load_split, split_path
from pushbench.environments import make_env

OBS = {"sokoban": (10, 10), "pushpush": (10, 10)}


@pytest.mark.parametrize("env_name", ["sokoban", "pushpush"])
def test_splits_disjoint_under_d4(env_name):
    keys = {}
    for split in ("train", "val", "test"):
        specs = load_split(env_name, "v1", split)
        keys[split] = [canonical_key(env_name, s.text) for s in specs]
        assert len(set(keys[split])) == len(keys[split]), f"duplicate inside {split}"
    assert not set(keys["train"]) & set(keys["val"])
    assert not set(keys["train"]) & set(keys["test"])
    assert not set(keys["val"]) & set(keys["test"])


@pytest.mark.parametrize("env_name", ["sokoban", "pushpush"])
def test_manifest_hashes_and_counts(env_name):
    man = json.loads((DATASETS / env_name / "v1" / "MANIFEST.json").read_text())
    for split, sha in man["sha256"].items():
        assert hashlib.sha256(split_path(env_name, "v1", split).read_bytes()).hexdigest() == sha
        assert len(load_split(env_name, "v1", split)) == man["counts"][split]
    assert man["counts"]["test"] >= 500


@pytest.mark.parametrize("env_name", ["sokoban", "pushpush"])
def test_every_test_and_val_puzzle_loads_in_experiment_encoding(env_name):
    specs = load_split(env_name, "v1", "val") + load_split(env_name, "v1", "test")
    env = make_env(env_name, specs, obs_hw=OBS[env_name], max_steps=200)
    for i in range(len(specs)):
        obs, info = env.reset(options={"puzzle_index": i})
        assert obs.shape[1:] == OBS[env_name] and not info["is_success"]


def test_sokoban_key_invariant_to_d4_and_player_position():
    text = "#######\n#@  $.#\n#  #  #\n#######"
    rot = "\n".join("".join(r) for r in np.rot90(np.array([list(r) for r in text.split("\n")])))
    moved = text.replace("@", " ", 1).replace("#  #", "#@ #", 1)
    assert sokoban_key(text) == sokoban_key(rot) == sokoban_key(moved)
    assert sokoban_key(text) != sokoban_key(text.replace("$.", ".$"))


def test_trainer_meta_filter_selects_subset():
    from pushbench.training.train import load_puzzles

    one = load_puzzles("sokoban", {"dataset": "v1", "split": "val", "meta_filter": {"n_boxes": [1]}})
    assert len(one) == 100 and all(p.meta["n_boxes"] == 1 for p in one)
    tier = load_puzzles("sokoban", {"dataset": "v1", "split": "test", "tiers": ["boxoban_medium"]})
    assert len(tier) == 50
    with pytest.raises(ValueError):
        load_puzzles("sokoban", {"dataset": "v1", "split": "val", "meta_filter": {"n_boxes": [9]}})
