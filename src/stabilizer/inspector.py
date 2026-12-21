"""
Glass-Box Inspector & Interactive Playground generator for EntangleRL v2.

Loads trained v2 checkpoints, runs step-by-step rollouts on named landmark
states and held-out random targets, queries the exact min-CX oracle at every
intermediate state, and computes the exact full3 noise-detour curve. Writes a
self-contained interactive HTML playground (`docs/playground.html`) that works
offline in any browser.

Usage:
    python -m src.stabilizer.inspector
    python -m src.stabilizer.inspector --out docs/playground.html --device cpu
"""
import argparse
import json
import os
from pathlib import Path

import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.circuits import counts, merge_single_qubit
from src.stabilizer.env import SynthesisEnv
from src.stabilizer.evaluate import load_policy, prep_circuit, uniform_states, verify_prep
from src.stabilizer.noise import fidelity
from src.stabilizer.noise_compile import _target, compile_under
from src.stabilizer.targets import catalog

DEFAULT_CHECKPOINTS = [
    ("line4", "4-Qubit Line (36,720 states)", "models/v2/l4_sg1_fp32/final.pt"),
    ("t5", "IBM 5-Qubit T-Chip (2.4M states)", "models/v2/t5_sg1_amp/final.pt"),
    ("line5", "5-Qubit Line (2.4M states)", "models/v2/line5/final.pt"),
    ("full5", "5-Qubit All-to-All (2.4M states)", "models/v2/full5/final.pt"),
]

TARGET_BLURBS = {
    "ghz": (
        "GHZ State",
        "All qubits linked together in (|00...0⟩ + |11...1⟩)/√2. "
        "Measuring any single qubit instantly determines all the others.",
    ),
    "device_graph": (
        "Device Cluster State",
        "A graph state matching the chip's own wiring—entanglement sits on every physical coupler.",
    ),
    "star": (
        "Star Graph State",
        "Qubit 0 is entangled with every other qubit like spokes on a wheel.",
    ),
    "ring": (
        "Ring State Compiled on Chip",
        "A closed loop of entanglement (0–1–...–0). On a non-cyclic chip like a line or T, "
        "the AI must route around the missing wrap-around wire!",
    ),
    "cluster_path": (
        "1D Path Cluster State",
        "A chain of entangled qubits used as a building block for measurement-based quantum computing.",
    ),
    "product_bells": (
        "Two Disjoint Bell Pairs",
        "Two completely independent Bell pairs: (Q0,Q1) and (Q2,Q3). Needs only 2 CX gates.",
    ),
    "code_422_10": (
        "[[4,2,2]] QEC Code |10⟩_L",
        "A 4-qubit quantum error-detecting code state that catches any single-qubit bit or phase flip.",
    ),
    "five_qubit_0": (
        "5-Qubit QEC Code |0⟩_L",
        "The smallest quantum error-correcting code that can correct ANY single-qubit error!",
    ),
}

# Clean 2D coordinates (normalized 0..1) for drawing each chip topology nicely.
TOPOLOGY_LAYOUTS = {
    "line4": [(0.12, 0.50), (0.37, 0.50), (0.63, 0.50), (0.88, 0.50)],
    "line5": [(0.08, 0.50), (0.29, 0.50), (0.50, 0.50), (0.71, 0.50), (0.92, 0.50)],
    "t5": [(0.18, 0.25), (0.50, 0.25), (0.82, 0.25), (0.50, 0.58), (0.50, 0.88)],
    "full5": [(0.50, 0.12), (0.86, 0.38), (0.72, 0.84), (0.28, 0.84), (0.14, 0.38)],
    "full3": [(0.20, 0.78), (0.80, 0.78), (0.50, 0.20)],
}


def _layout_for(topology_name, n):
    if topology_name in TOPOLOGY_LAYOUTS:
        return TOPOLOGY_LAYOUTS[topology_name]
    import math
    return [
        (0.5 + 0.38 * math.cos(2 * math.pi * i / n - math.pi / 2),
         0.5 + 0.38 * math.sin(2 * math.pi * i / n - math.pi / 2))
        for i in range(n)
    ]


@torch.no_grad()
def trace_episode(net, env_kwargs, X, Z, R, target_id, title, blurb,
                  oracle=None, device="cpu"):
    """Run one greedy glass-box episode and record every internal signal per step."""
    env = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": device, "cuda_graph": False})
    n, edges = env.n, env.edges
    obs = env.load(X.to(device), Z.to(device), R.to(device))
    oracle_keys, oracle_costs = oracle if oracle is not None else (None, None)

    def _oracle_lookup(cx_, cz_, cr_):
        if oracle_keys is None:
            return None
        from src.stabilizer.oracle import lookup
        k = tb.exact_keys(cx_, cz_, cr_).to(oracle_keys.device)
        return int(lookup(oracle_keys, oracle_costs, k)[0])

    steps = []
    chosen_actions = []
    success = False
    for t in range(env.max_steps + 1):
        feats = env._features(env.x, env.z, env.r)
        cX, cZ, cR, cut, q_ent, not_z, phi = feats
        h_val = float(torch.maximum(cut.sum(1) * env.cut_weight, q_ent.sum(1) / 2)[0])
        is_zero = bool(tb.is_zero_state(env.x, env.r)[0])
        opt_rem = _oracle_lookup(cX, cZ, cR)

        mask = env.action_mask()
        logits, value = net(obs, mask)
        probs = torch.softmax(logits[0], dim=0)
        val_scalar = float(value[0])

        # Record top 6 legal actions
        legal_idx = mask[0].nonzero(as_tuple=True)[0]
        top_k = min(6, legal_idx.numel())
        top_probs, rel = torch.topk(probs[legal_idx], top_k)
        top_actions = []
        for p_val, r_i in zip(top_probs.tolist(), rel.tolist()):
            ai = int(legal_idx[r_i])
            g, qa, qb, ei = env.actions[ai]
            top_actions.append({
                "id": ai,
                "name": env.action_names[ai],
                "gate": tb.GATE_NAMES[g],
                "qa": int(qa),
                "qb": int(qb),
                "edge": int(ei),
                "is_cx": bool(g == tb.CX),
                "prob": round(float(p_val), 4),
            })

        masked_name = None
        last_a = int(env.last_action[0])
        if last_a >= 0:
            inv_a = int(env.act_inverse[last_a])
            masked_name = env.action_names[inv_a]

        step_rec = {
            "step": t,
            "generators": tb.to_pauli_strings(cX, cZ, cR, b=0),
            "single_q_ent": [int(v) for v in q_ent[0].tolist()],
            "not_z": [bool(v) for v in not_z[0].tolist()],
            "cut_entropies": [int(v) for v in cut[0].tolist()],
            "heuristic_h": round(h_val, 3),
            "phi": round(float(phi[0]), 3),
            "critic_v": round(val_scalar, 3),
            "critic_est_cost": round(max(0.0, -val_scalar), 3),
            "oracle_min_cx": opt_rem,
            "is_zero": is_zero,
            "masked_action": masked_name,
            "top_actions": top_actions,
            "chosen": None,
        }

        if is_zero or t == env.max_steps:
            success = is_zero
            steps.append(step_rec)
            break

        best_a = int(logits[0].argmax())
        g, qa, qb, ei = env.actions[best_a]
        step_rec["chosen"] = {
            "id": best_a,
            "name": env.action_names[best_a],
            "gate": tb.GATE_NAMES[g],
            "qa": int(qa),
            "qb": int(qb),
            "edge": int(ei),
            "is_cx": bool(g == tb.CX),
            "prob": round(float(probs[best_a]), 4),
        }
        steps.append(step_rec)
        chosen_actions.append(best_a)
        obs, _, done, _ = env.step(torch.tensor([best_a], device=device))
        if bool(done[0]) and bool(env.info["success"][0]):
            # Capture the final |0...0> frame cleanly
            cX2, cZ2, cR2, cut2, q_ent2, not_z2, phi2 = env._features(env.x, env.z, env.r)
            steps.append({
                "step": t + 1,
                "generators": tb.to_pauli_strings(cX2, cZ2, cR2, b=0),
                "single_q_ent": [int(v) for v in q_ent2[0].tolist()],
                "not_z": [bool(v) for v in not_z2[0].tolist()],
                "cut_entropies": [int(v) for v in cut2[0].tolist()],
                "heuristic_h": 0.0,
                "phi": 0.0,
                "critic_v": 0.0,
                "critic_est_cost": 0.0,
                "oracle_min_cx": 0 if oracle_keys is not None else None,
                "is_zero": True,
                "masked_action": None,
                "top_actions": [],
                "chosen": None,
            })
            success = True
            break

    prep = merge_single_qubit(prep_circuit(chosen_actions, env)) if success else []
    cstats = counts(prep) if success else {"cx": 0, "oneq": 0, "depth_cx": 0}
    verified = verify_prep(prep, n, X[0].cpu(), Z[0].cpu(), R[0].cpu()) if success else False
    F_1pct, esp_1pct = (
        fidelity(prep, n, [1e-3] * n, [1e-2] * len(edges), edges, merge=False)
        if success else (0.0, 0.0)
    )
    return {
        "id": target_id,
        "title": title,
        "blurb": blurb,
        "success": success,
        "verified": verified,
        "cx": cstats["cx"],
        "oracle_cx": steps[0]["oracle_min_cx"],
        "oneq_merged": cstats["oneq"],
        "cx_depth": cstats["depth_cx"],
        "fidelity_1pct": round(F_1pct, 4),
        "esp_1pct": round(esp_1pct, 4),
        "prep_circuit": [
            {
                "gate": tb.GATE_NAMES[g],
                "qa": int(qa),
                "qb": int(qb),
                "name": f"CX({qa},{qb})" if g == tb.CX else f"{tb.GATE_NAMES[g]}({qa})",
                "is_cx": bool(g == tb.CX),
            }
            for g, qa, qb in prep
        ],
        "steps": steps,
    }


def noise_detour_sweep(topology="full3", target="bell01", cold=0.001, e1=1e-4, device="cpu"):
    """Exact min-CX vs min-infidelity sweep as coupler (0,1) error rises from 0.1% to 25%."""
    n, edges = topo.get(topology)
    X, Z, R = _target(target, n)
    hot_values = [
        0.001, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03,
        0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25,
    ]
    points = []
    for e_hot in hot_values:
        e2 = [e_hot if tuple(sorted(e)) == (0, 1) else cold for e in edges]
        rep = compile_under(topology, X, Z, R, [e1] * n, e2, device=device)
        a, b = rep["min_cx"], rep["min_infidelity"]

        def _fmt(circ):
            return [
                {
                    "gate": tb.GATE_NAMES[g],
                    "qa": qa,
                    "qb": qb,
                    "name": f"CX({qa},{qb})" if g == tb.CX else f"{tb.GATE_NAMES[g]}({qa})",
                    "is_cx": bool(g == tb.CX),
                }
                for g, qa, qb in circ
            ]

        points.append({
            "e_hot": e_hot,
            "direct": {"cx": a["cx"], "F": round(a["F"], 4), "esp": round(a["esp"], 4),
                       "circuit": _fmt(a["circuit"])},
            "optimal": {"cx": b["cx"], "F": round(b["F"], 4), "esp": round(b["esp"], 4),
                        "detours": bool(b["cx"] > a["cx"]), "circuit": _fmt(b["circuit"])},
        })
    return {
        "topology": topology,
        "n": n,
        "edges": [list(e) for e in edges],
        "layout": _layout_for(topology, n),
        "cold_error": cold,
        "e1_error": e1,
        "target_name": "Bell Pair Φ⁺ on Q0–Q1",
        "points": points,
    }


def _pick_interesting_heldout(env_kwargs, oracle, count=2, seed=2026):
    """Pick held-out states where the hand-crafted heuristic strictly underestimates
    the true oracle min-CX, showcasing where the neural net actually beats the heuristic."""
    n, _ = topo.get(env_kwargs["topology"])
    X, Z, R = uniform_states(n, 64, seed=seed, heldout_modulus=env_kwargs.get("heldout_modulus", 10))
    probe = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": "cpu", "cuda_graph": False})
    feats = probe._features(X, Z, R)
    cut, q_ent = feats[3], feats[4]
    h = torch.maximum(cut.sum(1) * probe.cut_weight, q_ent.sum(1) / 2)
    keys, costs = oracle
    from src.stabilizer.oracle import lookup
    opt = lookup(keys, costs, tb.exact_keys(X, Z, R).to(keys.device)).cpu().float()
    gap = opt - h
    order = torch.argsort(gap, descending=True)
    picks = []
    for idx in order[:count].tolist():
        picks.append((
            f"heldout_{idx}",
            f"Hard Held-Out State #{idx} (Oracle {int(opt[idx])} CX vs Heuristic {h[idx]:.1f})",
            "A random quantum state permanently withheld from training—and specifically one where "
            "our hand-crafted entanglement heuristic underestimates the true CX cost, so you can "
            "watch the AI's Critic outsmart the formula!",
            (X[idx:idx + 1], Z[idx:idx + 1], R[idx:idx + 1]),
        ))
    return picks


def build_playground_data(checkpoints=None, device="cpu"):
    """Build the full JSON dataset powering the interactive Glass-Box Playground."""
    checkpoints = checkpoints or DEFAULT_CHECKPOINTS
    models_data = []
    for topo_key, label, ckpt_path in checkpoints:
        if not os.path.exists(ckpt_path):
            continue
        net, cfg = load_policy(ckpt_path, device=device)
        env_kwargs = dict(cfg["env"])
        topo_name = env_kwargs["topology"]
        n, edges = topo.get(topo_name)
        oracle = None
        if n <= 5:
            from src.stabilizer.oracle import load_or_build
            oracle = load_or_build(topo_name, device=device, verbose=False)

        env_probe = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": "cpu", "cuda_graph": False})
        tree = topo.spanning_tree(n, edges)

        traces = []
        for tname, (x, z, r) in catalog(n, edges):
            title, blurb = TARGET_BLURBS.get(tname, (tname, "Named stabilizer state."))
            traces.append(trace_episode(net, env_kwargs, x, z, r, tname, title, blurb,
                                        oracle=oracle, device=device))

        if oracle is not None:
            for tid, title, blurb, (x, z, r) in _pick_interesting_heldout(env_kwargs, oracle, count=2):
                traces.append(trace_episode(net, env_kwargs, x, z, r, tid, title, blurb,
                                            oracle=oracle, device=device))

        models_data.append({
            "id": topo_key,
            "label": label,
            "topology": topo_name,
            "checkpoint": ckpt_path,
            "n": n,
            "num_states": topo.num_stabilizer_states(n),
            "edges": [list(e) for e in edges],
            "tree_edges": [list(e) for e in tree],
            "cut_sides": env_probe.cut_sides,
            "layout": _layout_for(topo_name, n),
            "traces": traces,
        })

    return {
        "models": models_data,
        "noise_detour": noise_detour_sweep(device=device),
    }


def render_html(data, out_path="docs/playground.html"):
    template_path = Path(__file__).with_name("playground_template.html")
    template = template_path.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"))
    html = template.replace("__PLAYGROUND_DATA__", payload)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return str(out)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="docs/playground.html")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    data = build_playground_data(device=args.device)
    out = render_html(data, args.out)
    n_models = len(data["models"])
    n_traces = sum(len(m["traces"]) for m in data["models"])
    print(f"Generated {out} ({n_models} trained models, {n_traces} glass-box traces + noise detour)")


if __name__ == "__main__":
    main()
