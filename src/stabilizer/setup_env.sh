#!/usr/bin/env bash
# Create the v2 virtualenv (also the recipe for a rented GPU box).
# Usage: bash src/stabilizer/setup_env.sh [venv_dir=~/.venvs/entangle-v2] [cuda_tag=cu128]
set -euo pipefail
VENV="${1:-$HOME/.venvs/entangle-v2}"
CUDA="${2:-cu128}"
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q uv
# uv gives --extra-index-url priority, so torch comes from the CUDA index and
# everything the PyTorch index lacks (stim, qiskit, ...) from PyPI.
uv pip install -r "$HERE/requirements-v2.txt" \
    --index-url https://pypi.org/simple \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA}" \
    --index-strategy unsafe-best-match
python -c "import torch, numpy, qiskit, stim; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__, 'qiskit', qiskit.__version__, 'stim', stim.__version__)"
