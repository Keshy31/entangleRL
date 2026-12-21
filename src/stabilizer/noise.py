"""
Exact fidelity of a stabilizer-state preparation circuit under gate-local
depolarizing noise (no sampling).

Noise model, per calibration (e1 per qubit, e2 per coupling edge):
    after every CX on edge e: two-qubit depolarizing, each of the 15
        non-identity Paulis with probability e2[e] / 15;
    after every single-qubit Clifford on qubit q -- a maximal run of 1q
        gates between CXs, merged to one physical gate (runs that compose to
        the identity vanish): one-qubit depolarizing with probability e1[q].
The estimated success probability (ESP) is prod(1 - e) over those locations;
it is what the noise-aware reward optimizes (-log ESP) and a lower bound on
the fidelity.

Why the fidelity is exact and cheap: Pauli errors stay Pauli under Clifford
gates, so the output is a mixture of E|psi> with E the product of all errors
pushed to the end, and E|psi> = |psi> (up to phase) iff E commutes with every
stabilizer of |psi>. The fidelity <psi|rho|psi> is therefore the probability
that the syndrome (one commutation bit per stabilizer) is zero. Syndromes add
(XOR), and the syndrome of an error right after gate i is its commutation
with the stabilizer rows *at time i* (the final rows conjugated back), so one
forward pass over the circuit's tableau gives every location's syndromes and
a dynamic program over the 2^n syndromes gives the exact fidelity.
"""
import math

import numpy as np

from src.stabilizer import tableau as tb
from src.stabilizer.circuits import merge_single_qubit
from src.stabilizer.env import NOMINAL_CX_ERROR


def _locations(circ, n, e1, e2, edge_index):
    """Error locations of a (merged) circuit: list of (p, [syndromes])."""
    cx = [0] * n               # column q of the X part of the stabilizer rows, as a bitmask over rows
    cz = [1 << q for q in range(n)]
    dirty = [False] * n
    locs = []

    def one_q(q):
        locs.append((float(e1[q]), [cz[q], cx[q], cx[q] ^ cz[q]]))   # X, Z, Y
        dirty[q] = False

    for g, a, b in circ:
        if g == tb.CX:
            for q in (a, b):
                if dirty[q]:
                    one_q(q)
            cx[b] ^= cx[a]
            cz[a] ^= cz[b]
            pa = (0, cz[a], cx[a], cx[a] ^ cz[a])                     # I, X, Z, Y on a
            pb = (0, cz[b], cx[b], cx[b] ^ cz[b])
            locs.append((float(e2[edge_index[(a, b)]]),
                         [pa[i] ^ pb[j] for i in range(4) for j in range(4) if i or j]))
        else:
            if g == tb.H:
                cx[a], cz[a] = cz[a], cx[a]
            elif g in (tb.S, tb.SDG):
                cz[a] ^= cx[a]
            dirty[a] = True
    for q in range(n):
        if dirty[q]:
            one_q(q)
    return locs


def edge_index_map(edges):
    m = {}
    for i, (a, b) in enumerate(edges):
        m[(a, b)] = m[(b, a)] = i
    return m


def fidelity(circ, n, e1, e2, edges, merge=True):
    """(exact fidelity, ESP) of `circ` |0> to its ideal output under the model above."""
    if merge:
        circ = merge_single_qubit(circ)
    locs = _locations(circ, n, e1, e2, edge_index_map(edges))
    dist = np.zeros(1 << n)
    dist[0] = 1.0
    idx = np.arange(1 << n)
    esp = 1.0
    for p, synd in locs:
        esp *= 1.0 - p
        acc = np.zeros_like(dist)
        for s in synd:
            acc += dist[idx ^ s]
        dist = (1.0 - p) * dist + (p / len(synd)) * acc
    return float(dist[0]), esp


def env_cost(circ, e1, e2, edges):
    """The noise-aware environment's cost of a circuit of primitive gates
    (every gate costs -log(1 - e) in units of a 1%-error CX)."""
    em = edge_index_map(edges)
    norm = -math.log(1.0 - NOMINAL_CX_ERROR)
    c = 0.0
    for g, a, b in circ:
        e = e2[em[(a, b)]] if g == tb.CX else e1[a]
        c += -math.log(1.0 - float(e)) / norm
    return c


def to_stim_noisy(circ, e1, e2, edges, merge=True):
    """Stim circuit with the same noise model (for Monte Carlo cross-checks)."""
    import stim
    from src.stabilizer.circuits import to_stim
    if merge:
        circ = merge_single_qubit(circ)
    em = edge_index_map(edges)
    out = stim.Circuit()
    dirty = set()

    def flush(qs):
        for q in sorted(qs & dirty):
            out.append("DEPOLARIZE1", [q], float(e1[q]))
            dirty.discard(q)

    for g, a, b in circ:
        if g == tb.CX:
            flush({a, b})
            out += to_stim([(g, a, b)])
            out.append("DEPOLARIZE2", [a, b], float(e2[em[(a, b)]]))
        else:
            out += to_stim([(g, a, b)])
            dirty.add(a)
    flush(set(dirty))
    return out
