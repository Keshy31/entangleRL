#!/usr/bin/env bash
# Ordered jobs for a rented NVIDIA GPU. Do not spend the rental on v1 Bell retrains.
# Usage (from repo root, v2 venv with CUDA torch):
#   bash scripts/gpu_jobs.sh bench
#   bash scripts/gpu_jobs.sh oracles
#   bash scripts/gpu_jobs.sh train_n5
#   bash scripts/gpu_jobs.sh bakeoff_n5
#   bash scripts/gpu_jobs.sh scale        # only if n=5 is near-optimal
#   bash scripts/gpu_jobs.sh noise        # last
set -euo pipefail
cd "$(dirname "$0")/.."

cmd="${1:-help}"
dev="${DEVICE:-cuda}"

case "$cmd" in
  bench)
    python -m src.stabilizer.bench --device "$dev" \
      --topologies line4 line5 t5 h7 --num_envs 4096 8192 16384
    ;;
  oracles)
    for t in line5 t5 full5; do
      python -m src.stabilizer.oracle --topology "$t" --device "$dev"
    done
    ;;
  train_n5)
    python -m src.stabilizer.train --preset line5 --device "$dev"
    python -m src.stabilizer.train --preset t5 --device "$dev"
    python -m src.stabilizer.train --preset full5 --device "$dev"
    ;;
  bakeoff_n5)
    # t5 was launched as t5_sg1_amp in the local sweep; fall back to that dir.
    for run in line5 t5 full5 t5_sg1_amp; do
      ckpt="models/v2/${run}/final.pt"
      if [ -f "$ckpt" ]; then
        python -m src.stabilizer.benchmark --device "$dev" \
          --checkpoint "$ckpt" --out "results/v2/${run}_benchmark.json"
      fi
    done
    ;;
  scale)
    python -m src.stabilizer.train --preset h7 --device "$dev"
    python -m src.stabilizer.train --preset line6 --device "$dev"
    python -m src.stabilizer.benchmark --device "$dev" \
      --checkpoint models/v2/h7/final.pt --out results/v2/h7_benchmark.json
    python -m src.stabilizer.benchmark --device "$dev" \
      --checkpoint models/v2/line6/final.pt --out results/v2/line6_benchmark.json
    ;;
  noise)
    # t5 is a tree: no coupler detour. Prefer a cyclic map for routing.
    python -m src.stabilizer.train --preset full5_noise --device "$dev"
    python -m src.stabilizer.train --preset h7_noise --device "$dev"
    ;;
  showcase)
    ckpt="${2:-models/v2/l4_sg1_fp32/final.pt}"
    python -m src.stabilizer.showcase --device "$dev" --checkpoint "$ckpt"
    ;;
  *)
    echo "usage: $0 {bench|oracles|train_n5|bakeoff_n5|scale|noise|showcase}"
    exit 1
    ;;
esac
