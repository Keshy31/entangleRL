#!/usr/bin/env bash
# Run several v2 training configs concurrently on one GPU.
# Usage: bash src/stabilizer/sweep.sh <logdir> "<name> <train args...>" ["<name> <args...>" ...]
set -u
cd "$(dirname "$0")/../.."
LOGDIR="$1"; shift
mkdir -p "$LOGDIR"
for spec in "$@"; do
    name="${spec%% *}"
    args="${spec#* }"
    # shellcheck disable=SC2086
    bash src/stabilizer/run.sh python -u -m src.stabilizer.train --name "$name" $args \
        > "$LOGDIR/$name.log" 2>&1 &
    echo "started $name (pid $!)"
done
wait
echo "SWEEP_DONE"
