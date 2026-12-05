#!/usr/bin/env bash
# One-time setup on CU Alpine. No modules: uv installs Python 3.12 and
# the laptop's exact package versions (cluster/alpine/requirements.txt, from `uv pip freeze`); the torch cu128
# wheels bring their own CUDA (cu128 supports the RTX PRO 6000 Blackwell slices). /home is 2 GB, so the venv,
# uv's Python and the caches live under /projects. Run on a compile node, not the login node:
#   srun -p acompile --qos=compile -A ucb-general -t 01:00:00 -c 4 --mem=16G bash cluster/alpine/setup.sh
set -euo pipefail
P=/projects/$USER
cd "$P/drl"
export UV_CACHE_DIR=$P/.cache/uv UV_PYTHON_INSTALL_DIR=$P/.local/uv-python PATH=$P/.local/bin:$PATH
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r cluster/alpine/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e .
mkdir -p results/slurm
.venv/bin/python -c "import torch, numpy, gymnasium; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'numpy', numpy.__version__)"
