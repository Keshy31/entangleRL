"""
Circuit utilities: merge runs of single-qubit gates into minimal Clifford
words, gate counts, and export to Qiskit / Stim.

Circuits are lists of (gate, qa, qb) with gate codes from tableau.py.
"""
from collections import deque

from src.stabilizer import tableau as tb

_ONE_Q = (tb.H, tb.S, tb.SDG, tb.X, tb.Z)


def _conj(gate, p):
    """Conjugate a single-qubit signed Pauli (x, z, sign) by `gate` (same rules as the tableau)."""
    x, z, s = p
    if gate == tb.H:
        return z, x, s ^ (x & z)
    if gate == tb.S:
        return x, z ^ x, s ^ (x & z)
    if gate == tb.SDG:
        return x, z ^ x, s ^ (x & (1 - z))
    if gate == tb.X:
        return x, z, s ^ z
    if gate == tb.Z:
        return x, z, s ^ x
    raise ValueError(gate)


def _element(word):
    """Single-qubit Clifford (mod phase) of a gate word: images of X and Z."""
    px, pz = (1, 0, 0), (0, 1, 0)
    for g in word:
        px, pz = _conj(g, px), _conj(g, pz)
    return px, pz


def _minimal_words():
    """BFS over the 24 single-qubit Cliffords: shortest {H,S,Sdg,X,Z} word for each."""
    start = _element(())
    best = {start: ()}
    dq = deque([()])
    while dq:
        w = dq.popleft()
        for g in _ONE_Q:
            w2 = w + (g,)
            e = _element(w2)
            if e not in best:
                best[e] = w2
                dq.append(w2)
    assert len(best) == 24
    return best


MINIMAL_WORD = _minimal_words()


def merge_single_qubit(circ):
    """Equivalent circuit with every maximal run of 1q gates on a qubit replaced
    by its shortest word (1q gates commute past CXs on other qubits)."""
    pending = {}
    out = []

    def flush(q):
        word = pending.pop(q, ())
        if word:
            out.extend((g, q, q) for g in MINIMAL_WORD[_element(word)])

    for g, a, b in circ:
        if g == tb.CX:
            flush(a)
            flush(b)
            out.append((g, a, b))
        else:
            pending[a] = pending.get(a, ()) + (g,)
    for q in sorted(pending):
        flush(q)
    return out


def counts(circ):
    cx = sum(1 for g, _, _ in circ if g == tb.CX)
    return {"cx": cx, "oneq": len(circ) - cx, "depth_cx": cx_depth(circ)}


def cx_depth(circ):
    """Number of CX layers (ASAP scheduling of CX gates only)."""
    level = {}
    depth = 0
    for g, a, b in circ:
        if g == tb.CX:
            d = max(level.get(a, 0), level.get(b, 0)) + 1
            level[a] = level[b] = d
            depth = max(depth, d)
    return depth


def to_qiskit(circ, n):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    names = {tb.H: "h", tb.S: "s", tb.SDG: "sdg", tb.X: "x", tb.Z: "z"}
    for g, a, b in circ:
        if g == tb.CX:
            qc.cx(a, b)
        else:
            getattr(qc, names[g])(a)
    return qc


def from_qiskit(qc):
    """Clifford Qiskit circuit (cx + any single-qubit Cliffords, e.g. transpiled
    `u`) -> list of (gate, qa, qb), each 1q gate as its minimal word."""
    from qiskit.quantum_info import Clifford
    circ = []
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name in ("barrier", "delay", "id"):
            continue
        if name == "cx":
            circ.append((tb.CX, qs[0], qs[1]))
        elif len(qs) == 1:
            cl = Clifford(inst.operation)
            px = (int(cl.destab_x[0, 0]), int(cl.destab_z[0, 0]), int(cl.destab_phase[0]))
            pz = (int(cl.stab_x[0, 0]), int(cl.stab_z[0, 0]), int(cl.stab_phase[0]))
            circ.extend((g, qs[0], qs[0]) for g in MINIMAL_WORD[(px, pz)])
        else:
            raise ValueError(f"unsupported gate {name}")
    return circ


def swap_cx(a, b):
    return [(tb.CX, a, b), (tb.CX, b, a), (tb.CX, a, b)]


def to_stim(circ):
    import stim
    names = {tb.H: "H", tb.S: "S", tb.SDG: "S_DAG", tb.X: "X", tb.Z: "Z", tb.CX: "CX"}
    c = stim.Circuit()
    for g, a, b in circ:
        c.append(names[g], [a, b] if g == tb.CX else [a])
    return c
