"""
Batched stabilizer tableaux in torch (CPU or CUDA).

A batch of n-qubit stabilizer states is three bool tensors:
    x, z : (B, n, n)  -- row i is generator i, column q is qubit q
    r    : (B, n)     -- sign bit of each generator (True = -1)
Pauli (x, z) per qubit: (0,0)=I, (1,0)=X, (1,1)=Y, (0,1)=Z, following
Aaronson & Gottesman (2004). Only stabilizer rows are tracked (no
destabilizers): unitary Clifford updates never need them.

Every gate in a batch can differ per element: `apply_gates` takes per-element
gate codes and qubit indices, so B environments step in one call.

`canonicalize` puts each tableau in reduced row-echelon form over GF(2) with
columns ordered (x0, z0, x1, z1, ...), carrying signs through row products.
The RREF of a stabilizer group is unique, so (X, Z, R) after canonicalization
is a state fingerprint (used for hashing and as the policy observation), and
the pivot counts give every prefix-cut entanglement entropy for free:
S(qubits 0..k-1 | rest) = rank of those qubits' columns - k (Fattal et al. 2004).
"""
import torch

H, S, SDG, X, Z, CX = 0, 1, 2, 3, 4, 5
GATE_NAMES = {H: "H", S: "S", SDG: "Sdg", X: "X", Z: "Z", CX: "CX"}
INVERSE_GATE = {H: H, S: SDG, SDG: S, X: X, Z: Z, CX: CX}


def zero_state(batch, n, device="cpu"):
    """|0...0> for every batch element: generators Z_0..Z_{n-1}, all signs +."""
    x = torch.zeros(batch, n, n, dtype=torch.bool, device=device)
    z = torch.eye(n, dtype=torch.bool, device=device).expand(batch, n, n).clone()
    r = torch.zeros(batch, n, dtype=torch.bool, device=device)
    return x, z, r


def apply_gates(x, z, r, gate, qa, qb, active=None):
    """Apply one Clifford gate per batch element, in place.

    gate, qa, qb: (B,) long tensors. Single-qubit gates act on qa (qb is
    ignored but must be a valid index); CX uses qa as control, qb as target.
    active: optional (B,) bool; inactive elements are left unchanged.
    """
    bsz = x.shape[0]
    bi = torch.arange(bsz, device=x.device)
    xa, za = x[bi, :, qa], z[bi, :, qa]
    xb, zb = x[bi, :, qb], z[bi, :, qb]
    g = gate[:, None]
    if active is not None:
        g = torch.where(active[:, None], g, torch.full_like(g, -1))
    is_h, is_s, is_sdg = g == H, g == S, g == SDG
    is_x, is_z, is_cx = g == X, g == Z, g == CX

    dr = ((is_h | is_s) & xa & za) | (is_sdg & xa & ~za) | (is_x & za) | (is_z & xa)
    dr |= is_cx & xa & zb & ~(xb ^ za)
    r ^= dr

    new_xa = torch.where(is_h, za, xa)
    new_za = torch.where(is_h, xa,
             torch.where(is_s | is_sdg, za ^ xa,
             torch.where(is_cx, za ^ zb, za)))
    new_xb = torch.where(is_cx, xb ^ xa, xb)
    # qb first, then qa: for single-qubit gates qb may equal qa, and the qa
    # write must win.
    x[bi, :, qb] = new_xb
    x[bi, :, qa] = new_xa
    z[bi, :, qa] = new_za


def apply_gate_uniform(x, z, r, gate, qa, qb=None):
    """Apply the same gate to every batch element (fast path for search)."""
    xa, za = x[:, :, qa], z[:, :, qa]
    if gate == H:
        r ^= xa & za
        x[:, :, qa], z[:, :, qa] = za.clone(), xa.clone()
    elif gate == S:
        r ^= xa & za
        z[:, :, qa] = za ^ xa
    elif gate == SDG:
        r ^= xa & ~za
        z[:, :, qa] = za ^ xa
    elif gate == X:
        r ^= za
    elif gate == Z:
        r ^= xa
    elif gate == CX:
        xb, zb = x[:, :, qb], z[:, :, qb]
        r ^= xa & zb & ~(xb ^ za)
        x[:, :, qb] = xb ^ xa
        z[:, :, qa] = za ^ zb
    else:
        raise ValueError(f"unknown gate {gate}")


def _pauli_product_phase(x1, z1, x2, z2):
    """Sum over qubits of the AG g-function: the power of i picked up when
    multiplying Pauli rows P1 * P2. Inputs bool, broadcastable; sums the last dim."""
    x1, z1, x2, z2 = x1.to(torch.int8), z1.to(torch.int8), x2.to(torch.int8), z2.to(torch.int8)
    g = torch.where((x1 == 1) & (z1 == 1), z2 - x2,
        torch.where((x1 == 1) & (z1 == 0), z2 * (2 * x2 - 1),
        torch.where((x1 == 0) & (z1 == 1), x2 * (1 - 2 * z2),
                    torch.zeros_like(x1))))
    return g.to(torch.int32).sum(-1)


def _product_sign_bit(a, b):
    """Sign bit of the product of commuting Pauli rows a * b, in interleaved
    (x0, z0, x1, z1, ...) layout. Bit-parallel form of the AG g-function sum
    (as in Stim): each anticommuting position contributes +i or -i; for
    commuting rows the total power of i is even, so one bit carries it."""
    x1, z1 = a[..., 0::2], a[..., 1::2]
    x2, z2 = b[..., 0::2], b[..., 1::2]
    x1z2 = x1 & z2
    ac = (x2 & z1) ^ x1z2
    minus = (x1 ^ x2 ^ z1 ^ z2 ^ x1z2) & ac
    s = torch.div(ac.sum(-1), 2, rounding_mode="floor") + minus.sum(-1)
    return (s & 1).bool()


def canonicalize(x, z, r):
    """Reduced row-echelon form with columns (x0, z0, x1, z1, ...).

    Returns new tensors (X, Z, R, prefix_rank) where prefix_rank[:, q] is the
    GF(2) rank of the columns of qubits 0..q, i.e. the pivot count after
    processing them. Inputs are not modified. Free of host syncs (CUDA-graph
    capturable).
    """
    bsz, n, _ = x.shape
    dev = x.device
    M = torch.stack([x, z], dim=3).view(bsz, n, 2 * n)
    R = r.clone()
    rows = torch.arange(n, device=dev)[None, :]
    bi = torch.arange(bsz, device=dev)
    piv = torch.zeros(bsz, dtype=torch.long, device=dev)
    prefix = []
    for c in range(2 * n):
        cand = M[:, :, c] & (rows >= piv[:, None])
        has = cand.any(1)
        p = piv.clamp(max=n - 1)
        src = torch.where(has, torch.argmax(cand.to(torch.uint8), dim=1), p)
        m_src, r_src = M[bi, src], R[bi, src]
        m_p, r_p = M[bi, p], R[bi, p]
        at_p, at_src = rows == p[:, None], rows == src[:, None]
        # swap the pivot row into position p (identity where there is no pivot)
        M = torch.where(at_p[:, :, None], m_src[:, None, :],
                        torch.where(at_src[:, :, None], m_p[:, None, :], M))
        R = torch.where(at_p, r_src[:, None], torch.where(at_src, r_p[:, None], R))
        elim = M[:, :, c] & ~at_p & has[:, None]
        flip = r_src[:, None] ^ _product_sign_bit(m_src[:, None, :], M)
        R = torch.where(elim, R ^ flip, R)
        M = torch.where(elim[:, :, None], M ^ m_src[:, None, :], M)
        piv = piv + has.long()
        if c % 2:
            prefix.append(piv)
    X = M[:, :, 0::2].contiguous()
    Z = M[:, :, 1::2].contiguous()
    return X, Z, R, torch.stack(prefix, 1)


def cut_entropies(prefix_rank):
    """Entanglement entropy (ebits) across each prefix cut (0..k-1 | k..n-1), k=1..n-1."""
    n = prefix_rank.shape[1]
    k = torch.arange(1, n, device=prefix_rank.device)
    return prefix_rank[:, :-1] - k[None, :]


def single_qubit_entropies(x, z):
    """(B, n) entanglement entropy of each single qubit with the rest (0 or 1 ebit).

    Qubit q is entangled iff its X and Z columns are linearly independent over
    GF(2): both nonzero and different."""
    return (x.any(1) & z.any(1) & (x ^ z).any(1)).long()


def subset_rank(x, z, qubits):
    """(B,) GF(2) rank of the generator columns of `qubits`; S(A | rest) = rank - |A|."""
    bsz, n, _ = x.shape
    M = torch.cat([x[:, :, qubits], z[:, :, qubits]], dim=2)
    rows = torch.arange(n, device=x.device)[None, :]
    bi = torch.arange(bsz, device=x.device)
    used = torch.zeros(bsz, n, dtype=torch.bool, device=x.device)
    rank = torch.zeros(bsz, dtype=torch.long, device=x.device)
    for c in range(M.shape[2]):
        cand = M[:, :, c] & ~used
        has = cand.any(1)
        src = torch.argmax(cand.to(torch.uint8), dim=1)
        prow = M[bi, src]
        elim = cand & (rows != src[:, None])
        M = torch.where(elim[:, :, None], M ^ prow[:, None, :], M)
        used = used | ((rows == src[:, None]) & has[:, None])
        rank = rank + has.long()
    return rank


def is_zero_state(x, r):
    """True where the state is exactly |0...0> (no X support, all signs +)."""
    return ~(x.flatten(1).any(1) | r.any(1))


def flat_bits(X, Z, R):
    """(B, 2n^2 + n) bool fingerprint of a canonical tableau."""
    return torch.cat([X.flatten(1), Z.flatten(1), R], dim=1)


def exact_keys(X, Z, R):
    """Exact int64 key of a canonical tableau (requires n(2n+1) <= 63, i.e. n <= 5)."""
    bits = flat_bits(X, Z, R)
    nbits = bits.shape[1]
    if nbits > 63:
        raise ValueError(f"exact_keys needs n(2n+1) <= 63 bits, got {nbits}")
    w = torch.pow(2, torch.arange(nbits, device=bits.device, dtype=torch.int64))
    return (bits.to(torch.int64) * w).sum(1)


_MIX_A = 0x9E3779B97F4A7C15 - (1 << 64)  # golden-ratio constant as signed int64
_MIX_B = 0x632BE59BD9B4E019


def hash_keys(X, Z, R):
    """64-bit mixing hash of a canonical tableau, for any n (collisions negligible)."""
    bits = flat_bits(X, Z, R).to(torch.int64)
    nbits = bits.shape[1]
    nwords = (nbits + 61) // 62
    pad = nwords * 62 - nbits
    if pad:
        bits = torch.cat([bits, torch.zeros(bits.shape[0], pad, dtype=torch.int64,
                                            device=bits.device)], 1)
    w = torch.pow(2, torch.arange(62, device=bits.device, dtype=torch.int64))
    words = (bits.view(bits.shape[0], nwords, 62) * w).sum(2)
    h = torch.full((bits.shape[0],), _MIX_B, dtype=torch.int64, device=bits.device)
    for i in range(nwords):
        h = (h ^ words[:, i]) * _MIX_A
        h = h ^ (h >> 29)
    return h


def heldout_mask(X, Z, R, modulus=10):
    """Fixed train/test partition of state space: canonical hash % modulus == 0 is held out."""
    if modulus <= 1:
        return torch.zeros(X.shape[0], dtype=torch.bool, device=X.device)
    return torch.remainder(hash_keys(X, Z, R), modulus) == 0


def random_gates(batch, n, length, device, edges=None, generator=None):
    """Random scrambling circuits: (length, B) gate codes and qubit pairs.

    Each step is a uniformly random gate from {H, S, X, Z, CX}; CX pairs are
    drawn from `edges` (list of (a, b)) or all ordered pairs when None. Used
    to sample targets -- long scrambles approach the uniform distribution
    over stabilizer states.
    """
    if edges is None:
        edges = [(a, b) for a in range(n) for b in range(n) if a != b]
    e = torch.tensor(edges, dtype=torch.long, device=device)
    choice = torch.randint(0, 5, (length, batch), device=device, generator=generator)
    gate = torch.tensor([H, S, X, Z, CX], device=device)[choice]
    q1 = torch.randint(0, n, (length, batch), device=device, generator=generator)
    ei = torch.randint(0, len(edges), (length, batch), device=device, generator=generator)
    is_cx = gate == CX
    qa = torch.where(is_cx, e[ei, 0], q1)
    qb = torch.where(is_cx, e[ei, 1], q1)
    return gate, qa, qb


def scramble(x, z, r, lengths, edges=None, generator=None):
    """Apply per-element random circuits of the given lengths (B,) in place."""
    bsz, n, _ = x.shape
    lmax = int(lengths.max().item()) if bsz else 0
    if lmax == 0:
        return
    gate, qa, qb = random_gates(bsz, n, lmax, x.device, edges, generator)
    for t in range(lmax):
        apply_gates(x, z, r, gate[t], qa[t], qb[t], active=lengths > t)


def from_stim_stabilizers(stabs, device="cpu"):
    """Tableau batch (1 element) from a list of stim.PauliString generators."""
    n = len(stabs)
    x = torch.zeros(1, n, n, dtype=torch.bool)
    z = torch.zeros(1, n, n, dtype=torch.bool)
    r = torch.zeros(1, n, dtype=torch.bool)
    for i, p in enumerate(stabs):
        xs, zs = p.to_numpy()
        x[0, i] = torch.from_numpy(xs)
        z[0, i] = torch.from_numpy(zs)
        sign = p.sign
        if sign not in (1, -1):
            raise ValueError("stabilizer generator with imaginary sign")
        r[0, i] = sign == -1
    return x.to(device), z.to(device), r.to(device)


def to_pauli_strings(X, Z, R, b=0):
    """Human-readable generators of batch element b, e.g. ['+XX', '+ZZ']."""
    out = []
    n = X.shape[1]
    for i in range(n):
        s = "-" if bool(R[b, i]) else "+"
        for q in range(n):
            s += "IXZY"[int(X[b, i, q]) + 2 * int(Z[b, i, q])]
        out.append(s)
    return out
