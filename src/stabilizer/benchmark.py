"""
Head-to-head benchmark on held-out uniformly random stabilizer states:
RL policy (greedy, best-of-K) vs the exact optimum (n <= 5), Qiskit's best
Clifford synthesis + routing, and GPU beam search with the RL shaping
potential as heuristic. All methods see the same targets; every RL and Qiskit
circuit is verified by simulation.

Usage:
    python -m src.stabilizer.benchmark --checkpoint models/v2/line5/final.pt
    python -m src.stabilizer.benchmark --checkpoint models/v2/h7/final.pt --qiskit_targets 500
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.baselines import beam_search, qiskit_baseline
from src.stabilizer.evaluate import (circuit_stats, load_policy, rollout, summarize,
                                     uniform_states)


def _qiskit_chunk(args):
    torch.set_num_threads(1)
    X, Z, R, n, edges, lnn = args
    return qiskit_baseline(X, Z, R, n, edges, lnn=lnn)


def qiskit_parallel(X, Z, R, n, edges, lnn, workers):
    chunks = [(X[i::workers], Z[i::workers], R[i::workers], n, edges, lnn) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_qiskit_chunk, chunks))
    out = {}
    for key in ("cx_free_perm", "cx_exact"):
        merged = torch.zeros(X.shape[0], dtype=torch.long)
        for i, p in enumerate(parts):
            merged[i::workers] = p[key]
        out[key] = merged
    return out


def compare(a, b):
    """Fraction of targets where cx a < b, a == b, a > b, and mean difference."""
    a, b = a.long(), b.long()
    return {"frac_fewer": float((a < b).float().mean()), "frac_equal": float((a == b).float().mean()),
            "frac_more": float((a > b).float().mean()), "mean_diff": float((a - b).float().mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num_targets", type=int, default=1000)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--qiskit_targets", type=int, default=300)
    p.add_argument("--beam_width", type=int, default=64,
                   help="Beam width; 0 skips beam search")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    net, cfg = load_policy(args.checkpoint, args.device)
    env_kwargs = dict(cfg["env"])
    topo_name = env_kwargs["topology"]
    n, edges = topo.get(topo_name)
    X, Z, R = uniform_states(n, args.num_targets, seed=args.seed,
                             heldout_modulus=env_kwargs.get("heldout_modulus", 10))
    report = {"checkpoint": args.checkpoint, "topology": topo_name, "n": n,
              "num_targets": args.num_targets, "methods": {}}
    optimum = None
    if n <= 5:
        from src.stabilizer.oracle import load_or_build, lookup
        keys, costs = load_or_build(topo_name, device=args.device)
        optimum = lookup(keys, costs, tb.exact_keys(X, Z, R).to(args.device)).cpu().long()
        report["methods"]["optimal"] = {"mean_cx": float(optimum.float().mean()),
                                        "max_cx": int(optimum.max())}

    cx = {}
    for label, samples in (("rl_greedy", 1), (f"rl_best_of_{args.samples}", args.samples)):
        t0 = time.time()
        res = rollout(net, env_kwargs, X, Z, R, samples=samples, device=args.device)
        dt = time.time() - t0
        summ = summarize(res, optimum)
        summ.update(circuit_stats(res, env_kwargs, X, Z, R))
        summ["ms_per_target"] = 1e3 * dt / args.num_targets
        report["methods"][label] = summ
        cx[label] = torch.where(res["success"], res["cx"], torch.full_like(res["cx"], 10 ** 6))
        print(f"{label:>16}: {json.dumps(summ)}", flush=True)

    if args.beam_width > 0:
        t0 = time.time()
        beam = beam_search(env_kwargs, X, Z, R, width=args.beam_width, device=args.device)
        dt = time.time() - t0
        bsum = {"success": float(beam["success"].float().mean()),
                "mean_cx": float(beam["cx"][beam["success"]].float().mean()),
                "ms_per_target": 1e3 * dt / args.num_targets}
        if optimum is not None:
            gap = (beam["cx"] - optimum)[beam["success"]].float()
            bsum.update({"mean_gap_cx": float(gap.mean()), "frac_optimal": float((gap <= 0).float().mean())})
        label = f"beam_{args.beam_width}"
        report["methods"][label] = bsum
        cx[label] = torch.where(beam["success"], beam["cx"], torch.full_like(beam["cx"], 10 ** 6))
        print(f"{label:>16}: {json.dumps(bsum)}", flush=True)

    if args.qiskit_targets > 0:
        k = min(args.qiskit_targets, args.num_targets)
        lnn = topo_name.startswith("line")
        t0 = time.time()
        if args.workers <= 1:
            qk = qiskit_baseline(X[:k], Z[:k], R[:k], n, edges, lnn=lnn)
        else:
            qk = qiskit_parallel(X[:k], Z[:k], R[:k], n, edges, lnn, args.workers)
        dt = time.time() - t0
        workers_used = max(1, args.workers)
        qsum = {"targets": k, "mean_cx_exact": float(qk["cx_exact"].float().mean()),
                "mean_cx_free_perm": float(qk["cx_free_perm"].float().mean()),
                "cpu_ms_per_target": 1e3 * dt * workers_used / k}
        if optimum is not None:
            gap = (qk["cx_exact"] - optimum[:k]).float()
            qsum.update({"mean_gap_cx": float(gap.mean()),
                         "frac_optimal": float((gap <= 0).float().mean())})
        for m, v in cx.items():
            qsum[f"{m}_vs_qiskit_exact"] = compare(v[:k], qk["cx_exact"])
            qsum[f"{m}_vs_qiskit_free_perm"] = compare(v[:k], qk["cx_free_perm"])
            qsum[f"{m}_mean_cx_on_subset"] = float(v[:k].float().mean())
        report["methods"]["qiskit"] = qsum
        print(f"{'qiskit':>16}: {json.dumps(qsum)}", flush=True)

    out = args.out or os.path.join("results", "v2", f"{cfg['name']}_benchmark.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
