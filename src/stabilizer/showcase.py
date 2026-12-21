"""
Roll the synthesis policy on named targets (GHZ, graph states, QEC codes)
and compare CX count to the exact oracle when n <= 5.

Usage:
    python -m src.stabilizer.showcase --checkpoint models/v2/l4_sg1_fp32/final.pt
    python -m src.stabilizer.showcase --checkpoint models/v2/t5_sg1_amp/step_104857600.pt --device cpu
"""
import argparse
import json
import os

import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.evaluate import circuit_stats, load_policy, rollout
from src.stabilizer.targets import catalog


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    net, cfg = load_policy(args.checkpoint, args.device)
    env_kwargs = dict(cfg["env"])
    n, edges = topo.get(env_kwargs["topology"])
    items = catalog(n, edges)
    X = torch.cat([t[0] for _, t in items])
    Z = torch.cat([t[1] for _, t in items])
    R = torch.cat([t[2] for _, t in items])
    optimum = None
    if n <= 5:
        from src.stabilizer.oracle import load_or_build, lookup
        keys, costs = load_or_build(env_kwargs["topology"], device=args.device)
        optimum = lookup(keys, costs, tb.exact_keys(X, Z, R).to(args.device)).cpu()

    res = rollout(net, env_kwargs, X, Z, R, samples=1, device=args.device)
    stats = circuit_stats(res, env_kwargs, X, Z, R)
    from src.stabilizer.circuits import merge_single_qubit
    from src.stabilizer.env import SynthesisEnv
    from src.stabilizer.evaluate import prep_circuit
    from src.stabilizer.noise import fidelity
    probe = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": "cpu"})
    e1 = [1e-3] * n
    e2 = [1e-2] * len(edges)
    rows = []
    print(f"{'target':<16} {'ok':>3} {'cx':>4} {'opt':>4} {'gap':>4} {'F@1%/0.1%':>10}  generators")
    for i, (name, (x, z, r)) in enumerate(items):
        cx = int(res["cx"][i]) if res["success"][i] else None
        opt = int(optimum[i]) if optimum is not None else None
        gap = (cx - opt) if cx is not None and opt is not None else None
        gens = tb.to_pauli_strings(x, z, r)
        F = None
        if res["success"][i]:
            circ = merge_single_qubit(prep_circuit(res["actions"][i], probe))
            F, _ = fidelity(circ, n, e1, e2, edges)
        row = {"target": name, "success": bool(res["success"][i]), "cx": cx,
               "opt_cx": opt, "gap": gap, "fidelity_1pct_cx": F, "generators": gens}
        rows.append(row)
        fstr = f"{F:.4f}" if F is not None else "-"
        print(f"{name:<16} {int(row['success']):>3} {str(cx or '-'):>4} "
              f"{str(opt if opt is not None else '-'):>4} "
              f"{str(gap if gap is not None else '-'):>4} {fstr:>10}  {gens}")
    report = {"checkpoint": args.checkpoint, "topology": env_kwargs["topology"],
              "n": n, "targets": rows, **stats}
    out = args.out or os.path.join("results", "v2",
                                   f"{cfg.get('name', 'run')}_showcase.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
