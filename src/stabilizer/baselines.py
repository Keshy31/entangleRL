"""
Non-RL baselines for stabilizer-state preparation under a coupling map.

1. Qiskit: best of several synthesis methods (synth_stabilizer_layers,
   synth_stabilizer_depth_lnn, Clifford greedy / Aaronson-Gottesman), each
   transpiled with optimization_level=3 onto the device -- with the identity
   initial layout and with Qiskit's SABRE layout search -- over several
   transpiler seeds. Every circuit is verified with a statevector. Layout and
   routing may leave the qubits permuted, so two numbers are reported:
     cx_free_perm: CX count if the output may be any qubit relabeling of the
                   target -- a strictly easier task than the RL agent's, so
                   a lower bound on what Qiskit "really" costs;
     cx_exact:     the same plus 3 CX per SWAP of an optimal swap sequence
                   restoring the labels (token swapping solved exactly by BFS).
2. Beam search: GPU beam search over the same action set with the RL
   reward's entanglement potential as heuristic (f = cost + h). Isolates
   what the learned policy adds beyond its own shaping signal.
"""
import itertools
from collections import deque

import numpy as np
import torch

from src.stabilizer import tableau as tb
from src.stabilizer.env import SynthesisEnv

# Level-3 transpilation fuses single-qubit runs into `u`, which a discrete
# Clifford basis cannot express; single-qubit gates are free in CX counting,
# so transpile to {cx, u} and verify the result with a statevector.
QISKIT_BASIS = ["cx", "u"]


def _qiskit_label(pauli_str):
    """'+XZI' (qubit 0 first) -> Qiskit little-endian label '+IZX'."""
    return pauli_str[0] + pauli_str[1:][::-1]


def _canon(x, z, r):
    X, Z, R, _ = tb.canonicalize(x, z, r)
    return X, Z, R


def _prepares(circ, n, stabs, perm):
    """Does `circ` |0> satisfy every generator, with logical qubit q on wire perm[q]?"""
    from qiskit.quantum_info import Pauli, Statevector
    sv = Statevector(circ)
    for s in stabs:
        chars = ["I"] * n
        for q, p in enumerate(s[1:]):
            chars[perm[q]] = p
        ev = sv.expectation_value(Pauli("".join(chars[::-1])))
        if not np.isclose(ev, -1.0 if s[0] == "-" else 1.0, atol=1e-6):
            return False
    return True


_SWAP_DIST_CACHE = {}


def _swap_dist(edges, n):
    """BFS distances from the identity arrangement under adjacent-edge swaps."""
    key = (tuple(map(tuple, edges)), n)
    if key not in _SWAP_DIST_CACHE:
        start = tuple(range(n))
        dist = {start: 0}
        dq = deque([start])
        while dq:
            s = dq.popleft()
            for a, b in edges:
                t = list(s)
                t[a], t[b] = t[b], t[a]
                t = tuple(t)
                if t not in dist:
                    dist[t] = dist[s] + 1
                    dq.append(t)
        _SWAP_DIST_CACHE[key] = dist
    return _SWAP_DIST_CACHE[key]


def min_swaps(perm, edges, n):
    """Fewest adjacent-edge SWAPs turning the identity arrangement into `perm` (exact BFS)."""
    return _swap_dist(edges, n)[tuple(perm)]


def swap_sequence(perm, edges, n):
    """Optimal edge-swap sequence moving logical qubit q from wire perm[q] back to wire q."""
    dist = _swap_dist(edges, n)
    cur = [0] * n
    for q, w in enumerate(perm):
        cur[w] = q
    seq = []
    while dist[tuple(cur)]:
        for a, b in edges:
            t = list(cur)
            t[a], t[b] = t[b], t[a]
            if dist[tuple(t)] < dist[tuple(cur)]:
                seq.append((a, b))
                cur = t
                break
    return seq


def qiskit_candidates(X, Z, R, n, edges, seeds=(0, 1, 2, 3), lnn=False):
    """Every Qiskit candidate per target: list of dicts with cx_free_perm
    (transpiled CX count, output permutation allowed) and cx_exact (plus
    3 CX per SWAP of an optimal swap sequence restoring labels).

    Transpile basis is {cx, u}; `u` need not be a Clifford word, so we never
    convert the circuit back through Qiskit's Clifford class.
    """
    from qiskit import transpile
    from qiskit.quantum_info import StabilizerState
    from qiskit.synthesis import (synth_clifford_ag, synth_clifford_greedy,
                                  synth_stabilizer_depth_lnn, synth_stabilizer_layers)
    from qiskit.transpiler import CouplingMap

    cmap = CouplingMap([list(e) for e in edges] + [[b, a] for a, b in edges])
    out = []
    for i in range(X.shape[0]):
        stabs = tb.to_pauli_strings(X[i:i + 1], Z[i:i + 1], R[i:i + 1])
        stab = StabilizerState.from_stabilizer_list([_qiskit_label(s) for s in stabs])
        cands = [synth_stabilizer_layers(stab), synth_clifford_greedy(stab.clifford),
                 synth_clifford_ag(stab.clifford)]
        if lnn:
            cands.append(synth_stabilizer_depth_lnn(stab))
        found = []
        for circ, seed, fixed in itertools.product(cands, seeds, (True, False)):
            tc = transpile(circ, coupling_map=cmap, basis_gates=QISKIT_BASIS,
                           initial_layout=list(range(n)) if fixed else None,
                           optimization_level=3, seed_transpiler=seed)
            cx = int(tc.count_ops().get("cx", 0))
            perm = list(range(n))
            if tc.layout is not None and tc.layout.final_layout is not None:
                perm = list(tc.layout.final_index_layout())
            if not _prepares(tc, n, stabs, perm):
                if perm != list(range(n)) and _prepares(tc, n, stabs, list(range(n))):
                    perm = list(range(n))
                else:
                    continue
            found.append({"cx_free_perm": cx,
                          "cx_exact": cx + 3 * min_swaps(perm, edges, n)})
        if not found:
            raise RuntimeError(f"no verified Qiskit circuit for target {i}")
        out.append(found)
    return out


def qiskit_baseline(X, Z, R, n, edges, seeds=(0, 1, 2, 3), lnn=False):
    """Per-target dict lists: cx_free_perm, cx_exact (see module doc)."""
    free, exact = [], []
    for found in qiskit_candidates(X, Z, R, n, edges, seeds, lnn):
        free.append(min(c["cx_free_perm"] for c in found))
        exact.append(min(c["cx_exact"] for c in found))
    return {"cx_free_perm": torch.tensor(free), "cx_exact": torch.tensor(exact)}


@torch.no_grad()
def beam_search(env_kwargs, X, Z, R, width=64, device="cuda", max_depth=None,
                costs=None):
    """Beam search with f = cost-so-far + h, h = -Phi (the RL shaping potential).

    `costs` is an optional (num_actions,) tensor; default is unit CX / `oneq_cost`.
    Pass a noise-aware cost table to search under a device calibration.

    Returns per-target cx and cost of the first solution found (inf / -1 if none).
    """
    T = X.shape[0]
    probe = SynthesisEnv(**{**env_kwargs, "num_envs": 1, "device": device})
    A, n = probe.num_actions, probe.n
    depth_cap = max_depth or probe.max_steps
    gates, qas, qbs = probe.act_gate, probe.act_qa, probe.act_qb
    step_cost = probe._nominal_costs()[0] if costs is None else costs.to(device)
    is_cx = probe.act_is_cx

    def heuristic(x, z, r):
        feats = probe._features(x, z, r)
        return -feats[-1], feats[0], feats[1], feats[2]

    def tagged(key, tid):
        return (key ^ (tid * tb._MIX_B)) * tb._MIX_A

    x = X.to(device).clone(); z = Z.to(device).clone(); r = R.to(device).clone()
    tid = torch.arange(T, device=device)
    g = torch.zeros(T, device=device)
    ncx = torch.zeros(T, dtype=torch.long, device=device)
    last = torch.full((T,), -1, dtype=torch.long, device=device)
    best_cost = torch.full((T,), float("inf"), device=device)
    best_cx = torch.full((T,), -1, dtype=torch.long, device=device)
    # Closed set over all depths: without it the beam fills with single-qubit
    # variants of the same few states and cycles.
    closed = torch.sort(tagged(tb.hash_keys(*_canon(x, z, r)), tid)).values
    for _ in range(depth_cap):
        k = x.shape[0]
        # expand every beam entry by every action
        ex = x.repeat_interleave(A, 0); ez = z.repeat_interleave(A, 0); er = r.repeat_interleave(A, 0)
        act = torch.arange(A, device=device).repeat(k)
        tb.apply_gates(ex, ez, er, gates[act], qas[act], qbs[act])
        etid = tid.repeat_interleave(A)
        eg = g.repeat_interleave(A) + step_cost[act]
        encx = ncx.repeat_interleave(A) + is_cx[act].long()
        inv_block = act == probe.act_inverse[last.clamp(min=0)].repeat_interleave(A)
        inv_block &= last.repeat_interleave(A) >= 0
        done = tb.is_zero_state(ex, er) & ~inv_block
        if done.any():
            di = done.nonzero(as_tuple=True)[0]
            cand = torch.full((T,), float("inf"), device=device).scatter_reduce(
                0, etid[di], eg[di], reduce="amin")
            improved = cand < best_cost
            if improved.any():
                # cx of the cheapest solution per target
                for j in improved.nonzero(as_tuple=True)[0].tolist():
                    m = di[(etid[di] == j)]
                    best = m[eg[m].argmin()]
                    best_cx[j] = encx[best]
                best_cost = torch.minimum(best_cost, cand)
        keep = ~inv_block & ~done & (eg < best_cost[etid])
        if not keep.any():
            break
        ki = keep.nonzero(as_tuple=True)[0]
        ex, ez, er, etid, eg, encx, act = ex[ki], ez[ki], er[ki], etid[ki], eg[ki], encx[ki], act[ki]
        h, cX, cZ, cR = heuristic(ex, ez, er)
        f = eg + h
        key = tagged(tb.hash_keys(cX, cZ, cR), etid)
        pos = torch.searchsorted(closed, key).clamp(max=closed.numel() - 1)
        fresh = closed[pos] != key
        if not fresh.any():
            break
        ex, ez, er, etid, eg, encx, act, f, key = (t[fresh] for t in (ex, ez, er, etid, eg, encx, act, f, key))
        # dedupe identical states within a target, keep lowest g
        order = torch.argsort(eg)
        ex, ez, er, etid, eg, encx, act, f, key = (t[order] for t in (ex, ez, er, etid, eg, encx, act, f, key))
        _, inv_idx = torch.unique(key, return_inverse=True)
        first = torch.full((int(inv_idx.max()) + 1,), len(inv_idx), device=device, dtype=torch.long)
        first = first.scatter_reduce(0, inv_idx, torch.arange(len(inv_idx), device=device), reduce="amin")
        sel = first
        ex, ez, er, etid, eg, encx, act, f, key = (t[sel] for t in (ex, ez, er, etid, eg, encx, act, f, key))
        # keep the `width` lowest-f entries per target
        order = torch.argsort(f, stable=True)
        order = order[torch.argsort(etid[order], stable=True)]
        ex, ez, er, etid, eg, encx, act, f, key = (t[order] for t in (ex, ez, er, etid, eg, encx, act, f, key))
        counts = torch.bincount(etid, minlength=T)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(etid), device=device) - starts[etid]
        sel = rank < width
        x, z, r, tid, g, ncx, last = ex[sel], ez[sel], er[sel], etid[sel], eg[sel], encx[sel], act[sel]
        closed = torch.sort(torch.cat([closed, key[sel]])).values
    return {"cost": best_cost.cpu(), "cx": best_cx.cpu(), "success": torch.isfinite(best_cost).cpu()}
