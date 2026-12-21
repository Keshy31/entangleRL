"""
Exact noise-aware compilation for n <= 5: min-CX vs min -log(1-e) on the
oracle graph, then exact Pauli-twirl fidelity of both circuits.

A tree coupling map has no coupler detour (the unique Steiner tree uses every
path edge). Use a graph with a cycle -- full3, ring, IBM H -- to see routing
change. A trained policy that *reads* a sampled calibration is `--preset
full5_noise` / `h7_noise` on a free GPU; this module is the ground-truth
compiler that training is measured against.

Usage:
    python -m src.stabilizer.noise_compile --topology full3 --target bell01
    python -m src.stabilizer.noise_compile --topology ring4 --target ghz --hot_edge 0-1
"""
import argparse
import json
import os

import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.circuits import merge_single_qubit
from src.stabilizer.env import SynthesisEnv
from src.stabilizer.evaluate import prep_circuit, verify_prep
from src.stabilizer.noise import env_cost, fidelity
from src.stabilizer.oracle import (load_or_build, lookup, reconstruct_path, transition_table,
                                   weighted_costs, zero_index)
from src.stabilizer.targets import from_generators, ghz


def _target(name, n):
    if name == "ghz":
        return ghz(n)
    if name == "bell01":
        stabs = ["+XX" + "I" * (n - 2), "+ZZ" + "I" * (n - 2)]
        stabs += ["+" + "I" * i + "Z" + "I" * (n - 1 - i) for i in range(2, n)]
        return from_generators(stabs)
    raise ValueError(f"unknown target {name!r} (ghz | bell01)")


def _parse_edge(s):
    a, b = s.replace(",", "-").split("-")
    return min(int(a), int(b)), max(int(a), int(b))


def compile_under(topology, X, Z, R, e1, e2, device="cpu"):
    """Exact min-CX circuit and exact min-infidelity (ESP) circuit for one state."""
    n, edges = topo.get(topology)
    keys, min_cx = load_or_build(topology, device=device, verbose=False)
    nxt = transition_table(topology, keys, device=device)
    zidx = zero_index(keys, n)
    qkey = tb.exact_keys(X, Z, R).to(device)
    start = int(torch.searchsorted(keys, qkey)[0])
    if int(keys[start]) != int(qkey[0]):
        raise KeyError("target is not in the oracle table")
    env = SynthesisEnv(topology, num_envs=1, device=device, noise_aware=True)
    env.set_calibration(torch.tensor([0], device=device),
                        torch.tensor([e1], device=device),
                        torch.tensor([e2], device=device))
    costs = env.cost_table[0]
    nom = env._nominal_costs()[0]
    dist_cx = weighted_costs(nxt, zidx, nom[None])[0]
    dist_n = weighted_costs(nxt, zidx, costs[None])[0]
    path_cx = reconstruct_path(nxt, dist_cx, start, zidx, nom)
    path_n = reconstruct_path(nxt, dist_n, start, zidx, costs)
    circ_cx = merge_single_qubit(prep_circuit(path_cx, env))
    circ_n = merge_single_qubit(prep_circuit(path_n, env))
    opt = int(lookup(keys, min_cx, qkey)[0])
    F_cx, esp_cx = fidelity(circ_cx, n, e1, e2, edges)
    F_n, esp_n = fidelity(circ_n, n, e1, e2, edges)
    ncx = lambda c: sum(1 for g, _, _ in c if g == tb.CX)
    return {
        "opt_cx": opt,
        "min_cx": {
            "cx": ncx(circ_cx), "cost": env_cost(circ_cx, e1, e2, edges),
            "F": F_cx, "esp": esp_cx, "ok": verify_prep(circ_cx, n, X[0], Z[0], R[0]),
            "circuit": [(int(g), int(a), int(b)) for g, a, b in circ_cx],
        },
        "min_infidelity": {
            "cx": ncx(circ_n), "cost": env_cost(circ_n, e1, e2, edges),
            "F": F_n, "esp": esp_n, "ok": verify_prep(circ_n, n, X[0], Z[0], R[0]),
            "circuit": [(int(g), int(a), int(b)) for g, a, b in circ_n],
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topology", default="full3")
    p.add_argument("--target", default="bell01")
    p.add_argument("--hot_edge", default="0-1")
    p.add_argument("--hot", type=float, default=0.20)
    p.add_argument("--cold", type=float, default=0.001)
    p.add_argument("--e1", type=float, default=1e-9)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    n, edges = topo.get(args.topology)
    X, Z, R = _target(args.target, n)
    hot = _parse_edge(args.hot_edge)
    e1 = [args.e1] * n
    e2 = [args.hot if tuple(sorted(e)) == hot else args.cold for e in edges]
    report = compile_under(args.topology, X, Z, R, e1, e2, args.device)
    report.update({"topology": args.topology, "target": args.target,
                   "hot_edge": list(hot), "e1": e1, "e2": e2})
    a, b = report["min_cx"], report["min_infidelity"]
    print(f"{args.topology} {args.target}  hot {hot} e2={args.hot} / {args.cold}")
    print(f"  min-CX:          {a['cx']} CX  F={a['F']:.4f}  ESP={a['esp']:.4f}  ok={a['ok']}")
    print(f"  min-infidelity:  {b['cx']} CX  F={b['F']:.4f}  ESP={b['esp']:.4f}  ok={b['ok']}")
    print(f"  oracle min-CX {report['opt_cx']}; infidelity circuit "
          f"{'DETOURS' if b['cx'] > a['cx'] and b['F'] > a['F'] else 'ties or loses'}")
    out = args.out or os.path.join("results", "v2",
                                   f"noise_compile_{args.topology}_{args.target}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
