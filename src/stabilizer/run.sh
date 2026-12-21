#!/usr/bin/env bash
# Run a command from the repo root inside the v2 venv.
# Usage: bash src/stabilizer/run.sh python -m src.stabilizer.train --preset line5
set -e
cd "$(dirname "$0")/../.."
source "${ENTANGLE_V2_VENV:-$HOME/.venvs/entangle-v2}/bin/activate"
exec "$@"
