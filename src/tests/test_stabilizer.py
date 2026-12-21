"""Correctness of the batched torch tableau simulator against Stim and exact statevectors."""
import numpy as np
import pytest
import torch

from src.stabilizer import tableau as tb

stim = pytest.importorskip("stim")

STIM_GATE = {tb.H: "h", tb.S: "s", tb.SDG: "s_dag", tb.X: "x", tb.Z: "z"}


def _random_circuits(n, batch, length, seed):
    g = torch.Generator().manual_seed(seed)
    choice = torch.randint(0, 6, (length, batch), generator=g)
    gate = torch.tensor([tb.H, tb.S, tb.SDG, tb.X, tb.Z, tb.CX])[choice]
    qa = torch.randint(0, n, (length, batch), generator=g)
    off = torch.randint(1, n, (length, batch), generator=g)
    qb = torch.where(gate == tb.CX, (qa + off) % n, qa)
    return gate, qa, qb


def _stim_state(n, gates, qas, qbs):
    sim = stim.TableauSimulator()
    sim.set_num_qubits(n)
    for g, a, b in zip(gates, qas, qbs):
        if g == tb.CX:
            sim.cx(a, b)
        else:
            getattr(sim, STIM_GATE[g])(a)
    return sim


def _entropies_from_statevector(psi, n):
    t = psi.reshape([2] * n).transpose(list(range(n - 1, -1, -1)))
    out = []
    for k in range(1, n):
        s = np.linalg.svd(t.reshape(2 ** k, 2 ** (n - k)), compute_uv=False)
        p = s ** 2
        p = p[p > 1e-12]
        out.append(float(-(p * np.log2(p)).sum()))
    return out


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_gates_and_canonical_form_match_stim(n):
    batch, length = 24, 40
    gate, qa, qb = _random_circuits(n, batch, length, seed=n)
    x, z, r = tb.zero_state(batch, n)
    for t in range(length):
        tb.apply_gates(x, z, r, gate[t], qa[t], qb[t])
    X, Z, R, _ = tb.canonicalize(x, z, r)
    for b in range(batch):
        sim = _stim_state(n, gate[:, b].tolist(), qa[:, b].tolist(), qb[:, b].tolist())
        sx, sz, sr = tb.from_stim_stabilizers(sim.canonical_stabilizers())
        SX, SZ, SR, _ = tb.canonicalize(sx, sz, sr)
        assert torch.equal(X[b], SX[0]) and torch.equal(Z[b], SZ[0]) and torch.equal(R[b], SR[0]), b


def test_uniform_fast_path_matches_batched():
    n, batch = 4, 16
    gate, qa, qb = _random_circuits(n, batch, 30, seed=7)
    for t in range(30):
        g, a, b2 = int(gate[t, 0]), int(qa[t, 0]), int(qb[t, 0])
        x1, z1, r1 = tb.zero_state(batch, n)
        tb.scramble(x1, z1, r1, torch.full((batch,), 5))
        x2, z2, r2 = x1.clone(), z1.clone(), r1.clone()
        tb.apply_gates(x1, z1, r1, torch.full((batch,), g), torch.full((batch,), a),
                       torch.full((batch,), b2))
        tb.apply_gate_uniform(x2, z2, r2, g, a, b2)
        assert torch.equal(x1, x2) and torch.equal(z1, z2) and torch.equal(r1, r2)


@pytest.mark.parametrize("n", [3, 5])
def test_cut_entropies_match_statevector(n):
    batch, length = 16, 60
    gate, qa, qb = _random_circuits(n, batch, length, seed=100 + n)
    x, z, r = tb.zero_state(batch, n)
    for t in range(length):
        tb.apply_gates(x, z, r, gate[t], qa[t], qb[t])
    _, _, _, pr = tb.canonicalize(x, z, r)
    ent = tb.cut_entropies(pr)
    for b in range(batch):
        sim = _stim_state(n, gate[:, b].tolist(), qa[:, b].tolist(), qb[:, b].tolist())
        ref = _entropies_from_statevector(sim.state_vector(endian="little"), n)
        assert np.allclose(ent[b].numpy(), ref, atol=1e-6), (b, ent[b], ref)


def _subset_entropy(psi, n, side):
    t = psi.reshape([2] * n).transpose(list(range(n - 1, -1, -1)))
    rest = [q for q in range(n) if q not in side]
    m = t.transpose(list(side) + rest).reshape(2 ** len(side), -1)
    p = np.linalg.svd(m, compute_uv=False) ** 2
    p = p[p > 1e-12]
    return float(-(p * np.log2(p)).sum())


@pytest.mark.parametrize("topology", ["t5", "h7", "ring6", "grid2x3"])
def test_tree_cut_and_single_qubit_entropies_match_statevector(topology):
    from src.stabilizer.env import SynthesisEnv
    env = SynthesisEnv(topology, num_envs=1, device="cpu")
    n = env.n
    batch, length = 12, 80
    gate, qa, qb = _random_circuits(n, batch, length, seed=7)
    x, z, r = tb.zero_state(batch, n)
    for t in range(length):
        tb.apply_gates(x, z, r, gate[t], qa[t], qb[t])
    _, _, _, cut, q_ent, _, _ = env._features(x, z, r)
    for b in range(batch):
        sim = _stim_state(n, gate[:, b].tolist(), qa[:, b].tolist(), qb[:, b].tolist())
        psi = sim.state_vector(endian="little")
        ref_cut = [_subset_entropy(psi, n, side) for side in env.cut_sides]
        ref_q = [_subset_entropy(psi, n, [q]) for q in range(n)]
        assert np.allclose(cut[b].numpy(), ref_cut, atol=1e-6), (b, cut[b], ref_cut)
        assert np.allclose(q_ent[b].numpy(), ref_q, atol=1e-6), (b, q_ent[b], ref_q)


def test_canonical_form_is_generator_independent():
    n, batch = 5, 32
    x, z, r = tb.zero_state(batch, n)
    tb.scramble(x, z, r, torch.full((batch,), 80))
    X1, Z1, R1, _ = tb.canonicalize(x, z, r)
    # Multiply random generator pairs together: same group, different generators.
    g = torch.Generator().manual_seed(3)
    for _ in range(20):
        i, j = torch.randperm(n, generator=g)[:2].tolist()
        phase = tb._pauli_product_phase(x[:, j], z[:, j], x[:, i], z[:, i])
        r[:, i] = torch.remainder(2 * r[:, i].int() + 2 * r[:, j].int() + phase, 4) == 2
        x[:, i] ^= x[:, j]
        z[:, i] ^= z[:, j]
    perm = torch.randperm(n, generator=g)
    X2, Z2, R2, _ = tb.canonicalize(x[:, perm], z[:, perm], r[:, perm])
    assert torch.equal(X1, X2) and torch.equal(Z1, Z2) and torch.equal(R1, R2)
    assert torch.equal(tb.hash_keys(X1, Z1, R1), tb.hash_keys(X2, Z2, R2))


def test_zero_state_detection_and_keys():
    n = 4
    x, z, r = tb.zero_state(3, n)
    assert tb.is_zero_state(x, r).all()
    tb.apply_gates(x, z, r, torch.tensor([tb.X, tb.H, tb.Z]), torch.tensor([0, 1, 2]),
                   torch.tensor([0, 1, 2]))
    # X flips |0> -> |1> (not zero), H makes |+> (not zero), Z on |0> is a no-op.
    assert tb.is_zero_state(x, r).tolist() == [False, False, True]
    X, Z, R, _ = tb.canonicalize(x, z, r)
    keys = tb.exact_keys(X, Z, R)
    assert keys[0] != keys[1] and keys[1] != keys[2]
    X0, Z0, R0, _ = tb.canonicalize(*tb.zero_state(1, n))
    assert keys[2] == tb.exact_keys(X0, Z0, R0)[0]


def test_noiseless_circuit_has_unit_fidelity():
    from src.stabilizer.noise import fidelity
    circ = [(tb.H, 0, 0), (tb.CX, 0, 1), (tb.CX, 1, 2)]
    F, esp = fidelity(circ, 3, [0, 0, 0], [0, 0], [(0, 1), (1, 2)])
    assert abs(F - 1.0) < 1e-12 and abs(esp - 1.0) < 1e-12


def test_esp_is_a_lower_bound_on_fidelity():
    from src.stabilizer.noise import fidelity
    circ = [(tb.H, 0, 0), (tb.S, 1, 1), (tb.CX, 0, 1), (tb.CX, 1, 2), (tb.X, 2, 2)]
    e1, e2 = [0.01, 0.02, 0.005], [0.04, 0.03]
    F, esp = fidelity(circ, 3, e1, e2, [(0, 1), (1, 2)])
    assert 0.0 < esp <= F <= 1.0


def test_fidelity_single_cx_depolarizing_closed_form():
    """H0·CX01 prepares |Φ+⟩; only the CX is noisy. 3 of 15 two-qubit Paulis
    (XX, YY, ZZ) stabilize |Φ+⟩, so F = (1-e) + e*3/15 = 1 - 0.8e."""
    from src.stabilizer.noise import fidelity
    e = 0.05
    F, esp = fidelity([(tb.H, 0, 0), (tb.CX, 0, 1)], 2, [0.0, 0.0], [e], [(0, 1)])
    assert abs(esp - (1 - e)) < 1e-12
    assert abs(F - (1.0 - 0.8 * e)) < 1e-9
