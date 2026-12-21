#!/usr/bin/env bash
# Stop a running threshold sweep (patterns are anchored so this script's own
# command line never matches).
pkill -f '^bash src/tools/threshold_sweep.sh'
pkill -f '^xargs -P'
pkill -f '^python -u -m src.tools.seed_sweep'
pkill -f '^[^ ]*python[0-9.]* -m src.training.train'
sleep 3
pgrep -fa 'src.training.train|src.tools.seed_sweep' | grep -v kill_sweep || echo "sweep stopped"
