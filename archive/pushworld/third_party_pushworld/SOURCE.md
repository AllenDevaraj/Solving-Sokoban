Vendored from https://github.com/google-deepmind/pushworld (Apache-2.0)
commit 103043f78ad0ba70a055efe336aaeb29d96896a6 (2023-03-23)
- puzzle.py: python3/src/pushworld/puzzle.py, unmodified. Used as the reference
  transition model; pushbench re-implements transitions for speed and is
  differential-tested against this file (tests/test_pushworld_parity.py).
- benchmark puzzles/solutions copied to datasets/raw/pushworld/.
