#!/usr/bin/env bash
# Threshold dose-response sweep for the multi-Bell + meta-noise capstone:
# Run 7 (0.80) vs Run 7b (0.85) was a single seed each; this trains 5 seeds
# at each of 5 thresholds so "the completion threshold is the de facto depth
# regularizer" becomes a curve. Results land in results/seed_sweeps/mbmn_t*.{md,json}.
#
# Usage (from the repo root, venv active):  bash src/tools/threshold_sweep.sh [parallel=3]
set -u
PARALLEL="${1:-3}"
mkdir -p logs/threshold_sweep
# Parallel sweeps x env workers x BLAS/torch thread pools oversubscribe the
# CPU badly (28 SPS instead of ~800); one thread per process fixes it.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_one() {
    local thr="$1" tag="$2"
    python -u -m src.tools.seed_sweep --experiment multi_bell_meta_noise \
        --num_seeds 5 --episodes 100 --device cpu \
        --completion_threshold "$thr" --name "mbmn_${tag}" \
        > "logs/threshold_sweep/${tag}.log" 2>&1
    echo "SWEEP_DONE ${tag} exit=$?"
}
export -f run_one

printf '%s\n' "0.80 t80" "0.85 t85" "0.875 t875" "0.825 t825" "0.90 t90" |
    xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$0" "$1"'
echo "ALL_SWEEPS_DONE"
