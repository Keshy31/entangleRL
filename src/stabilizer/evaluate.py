"""
Held-out evaluation of synthesis policies: uniform test states, greedy and
best-of-K sampled rollouts, optimality gap against the exact oracle (n <= 5).

Usage:
    python -m src.stabilizer.evaluate --checkpoint models/v2/line5/final.pt --num_targets 2000 --samples 16
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.env import SynthesisEnv
from src.stabilizer.policy import ActorCritic, sample_actions


def random_clifford_states(n, count, rng):
    """`count` exactly uniform stabilizer states: a uniform random Clifford
    (Qiskit, seeded) applied to |0...0>, read off its stabilizer rows."""
    from qiskit.quantum_info import random_clifford
    bx = torch.zeros(count, n, n, dtype=torch.bool)
    bz = torch.zeros(count, n, n, dtype=torch.bool)
    br = torch.zeros(count, n, dtype=torch.bool)
    for i in range(count):
        c = random_clifford(n, seed=int(rng.integers(2 ** 62)))
        bx[i] = torch.from_numpy(np.asarray(c.stab_x, dtype=bool))
        bz[i] = torch.from_numpy(np.asarray(c.stab_z, dtype=bool))
        br[i] = torch.from_numpy(np.asarray(c.stab_phase, dtype=bool))
    return bx, bz, br


def uniform_states(n, count, seed=0, heldout_modulus=10, heldout=True):
    """Exactly uniform random stabilizer states, filtered to the held-out (or
    training) side of the fixed partition."""
    rng = np.random.default_rng(seed)
    xs, zs, rs = [], [], []
    have = 0
    while have < count:
        batch = max(64, 2 * (count - have) * (heldout_modulus if heldout else 1))
        bx, bz, br = random_clifford_states(n, batch, rng)
        X, Z, R, _ = tb.canonicalize(bx, bz, br)
        keep = tb.heldout_mask(X, Z, R, heldout_modulus)
        if not heldout:
            keep = ~keep
        keep &= ~tb.is_zero_state(X, R)
        xs.append(X[keep]); zs.append(Z[keep]); rs.append(R[keep])
        have += int(keep.sum())
    return (torch.cat(xs)[:count], torch.cat(zs)[:count], torch.cat(rs)[:count])


@torch.no_grad()
def rollout(net, env_kwargs, x, z, r, samples=1, greedy=True, device="cuda",
            e1=None, e2=None, chunk=8192):
    """Roll out the policy on each target `samples` times (sample 0 greedy if greedy).

    Returns dict of per-target tensors for the best successful attempt
    (lowest cost): success, cx, gates, cost, and the action sequence.
    """
    T = x.shape[0]
    out = {k: [] for k in ("success", "cx", "gates", "cost", "actions")}
    per_chunk = max(1, chunk // samples)
    for s0 in range(0, T, per_chunk):
        sl = slice(s0, min(T, s0 + per_chunk))
        k = x[sl].shape[0]
        B = k * samples
        env = SynthesisEnv(**{**env_kwargs, "num_envs": B, "device": device})
        rep = lambda t: t.repeat_interleave(samples, 0) if t is not None else None
        obs = env.load(rep(x[sl]), rep(z[sl]), rep(r[sl]), rep(e1[sl]) if e1 is not None else None,
                       rep(e2[sl]) if e2 is not None else None)
        is_greedy = torch.zeros(B, dtype=torch.bool, device=device)
        if greedy:
            is_greedy[::samples] = True
        succ = torch.zeros(B, dtype=torch.bool, device=device)
        cx = torch.zeros(B, dtype=torch.long, device=device)
        gates = torch.zeros(B, dtype=torch.long, device=device)
        cost = torch.full((B,), float("inf"), device=device)
        acts = torch.full((env.max_steps, B), -1, dtype=torch.long, device=device)
        for t in range(env.max_steps):
            mask = env.action_mask()
            logits = net.logits(obs, mask)
            sampled, _ = sample_actions(logits)
            a = torch.where(is_greedy, logits.argmax(1), sampled)
            live = ~env.done_mask
            acts[t] = torch.where(live, a, torch.full_like(a, -1))
            obs, _, done, info = env.step(a)
            hit = done & info["success"]
            succ |= hit
            cx = torch.where(hit, info["cx"], cx)
            gates = torch.where(hit, info["gates"], gates)
            cost = torch.where(hit, info["cost"], cost)
            if bool(info["finished"].all()):
                break
        cost_v = cost.view(k, samples)
        best = cost_v.argmin(1)
        pick = torch.arange(k, device=device) * samples + best
        out["success"].append(succ[pick].cpu())
        out["cx"].append(cx[pick].cpu())
        out["gates"].append(gates[pick].cpu())
        out["cost"].append(cost[pick].cpu())
        out["actions"].append(acts[:, pick].T.cpu())
    res = {k: torch.cat(v) for k, v in out.items() if k != "actions"}
    width = max(a.shape[1] for a in out["actions"])
    res["actions"] = torch.cat([torch.nn.functional.pad(a, (0, width - a.shape[1]), value=-1)
                                for a in out["actions"]])
    return res


def prep_circuit(actions, env):
    """Forward preparation circuit (list of (gate, qa, qb)) from a disentangling episode."""
    seq = [int(a) for a in actions if a >= 0]
    circ = []
    for a in reversed(seq):
        g, qa, qb, _ = env.actions[a]
        circ.append((tb.INVERSE_GATE[g], qa, qb))
    return circ


def verify_prep(circ, n, X, Z, R):
    """Check that circuit |0> == target (canonical X, Z, R of one state)."""
    x, z, r = tb.zero_state(1, n)
    for g, qa, qb in circ:
        tb.apply_gate_uniform(x, z, r, g, qa, qb)
    cx_, cz_, cr_, _ = tb.canonicalize(x, z, r)
    return torch.equal(cx_[0], X) and torch.equal(cz_[0], Z) and torch.equal(cr_[0], R)


def circuit_stats(res, env_kwargs, X, Z, R, verify=True):
    """Merged-1q gate counts and CX depth of the successful preparation circuits;
    every circuit is re-simulated from |0> and checked against its target."""
    from src.stabilizer.circuits import counts, merge_single_qubit
    env = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": "cpu"})
    oneq, depth, bad = [], [], 0
    for i in res["success"].nonzero(as_tuple=True)[0].tolist():
        circ = merge_single_qubit(prep_circuit(res["actions"][i], env))
        c = counts(circ)
        oneq.append(c["oneq"])
        depth.append(c["depth_cx"])
        if verify and not verify_prep(circ, env.n, X[i], Z[i], R[i]):
            bad += 1
    if not oneq:
        return {}
    return {"mean_oneq_merged": sum(oneq) / len(oneq), "mean_cx_depth": sum(depth) / len(depth),
            "verify_failures": bad}


def summarize(res, optimum=None):
    s = res["success"]
    out = {"num_targets": int(s.numel()), "success": float(s.float().mean())}
    if s.any():
        out["mean_cx"] = float(res["cx"][s].float().mean())
        out["mean_gates"] = float(res["gates"][s].float().mean())
        out["mean_cost"] = float(res["cost"][s].mean())
    if optimum is not None and s.any():
        gap = (res["cx"][s] - optimum[s].to(res["cx"].dtype)).float()
        out["mean_opt_cx"] = float(optimum.float().mean())
        out["mean_gap_cx"] = float(gap.mean())
        out["frac_optimal"] = float((gap <= 0).float().mean())
        out["frac_within_1"] = float((gap <= 1).float().mean())
        out["max_gap_cx"] = int(gap.max())
    return out


def load_policy(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    net = ActorCritic(**cfg["policy"]).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--num_targets", type=int, default=2000)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--train_side", action="store_true",
                   help="Evaluate on training-side states instead of held-out ones")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    net, cfg = load_policy(args.checkpoint, args.device)
    env_kwargs = dict(cfg["env"])
    n, _ = topo.get(env_kwargs["topology"])
    X, Z, R = uniform_states(n, args.num_targets, seed=args.seed,
                             heldout_modulus=env_kwargs.get("heldout_modulus", 10),
                             heldout=not args.train_side)
    optimum = None
    if n <= 5:
        from src.stabilizer.oracle import load_or_build, lookup
        keys, costs = load_or_build(env_kwargs["topology"], device=args.device)
        optimum = lookup(keys, costs, tb.exact_keys(X, Z, R).to(args.device)).cpu()

    report = {"checkpoint": args.checkpoint, "topology": env_kwargs["topology"],
              "heldout": not args.train_side}
    for label, samples in (("greedy", 1), (f"best_of_{args.samples}", args.samples)):
        t0 = time.time()
        res = rollout(net, env_kwargs, X, Z, R, samples=samples, device=args.device)
        summ = summarize(res, optimum)
        summ["seconds"] = time.time() - t0
        summ.update(circuit_stats(res, env_kwargs, X, Z, R))
        report[label] = summ
        print(f"{label:>12}: " + json.dumps(summ))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
