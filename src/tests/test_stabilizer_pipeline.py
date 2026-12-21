"""Oracle, environment, evaluation and baseline plumbing for the v2 stabilizer work."""
import numpy as np
import pytest
import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.env import SynthesisEnv
from src.stabilizer.evaluate import prep_circuit, random_clifford_states, verify_prep
from src.stabilizer.oracle import build_table, lookup

qiskit = pytest.importorskip("qiskit")


def _state(stabs):
    """Canonical tableau of one state from '+XXI'-style generators (qubit 0 first)."""
    n = len(stabs)
    x = torch.zeros(1, n, n, dtype=torch.bool)
    z = torch.zeros(1, n, n, dtype=torch.bool)
    r = torch.zeros(1, n, dtype=torch.bool)
    for i, s in enumerate(stabs):
        r[0, i] = s[0] == "-"
        for q, p in enumerate(s[1:]):
            x[0, i, q] = p in "XY"
            z[0, i, q] = p in "ZY"
    X, Z, R, _ = tb.canonicalize(x, z, r)
    return X, Z, R


def _optimum(table, stabs):
    keys, costs = table
    return int(lookup(keys, costs, tb.exact_keys(*_state(stabs)))[0])


@pytest.fixture(scope="module")
def line3_table():
    n, edges = topo.get("line3")
    return build_table(n, edges, device="cpu", verbose=False)


def test_qiskit_random_clifford_rows_stabilize_the_state():
    from qiskit.quantum_info import Pauli, Statevector, random_clifford
    n = 3
    rng = np.random.default_rng(0)
    bx, bz, br = random_clifford_states(n, 12, rng)
    rng = np.random.default_rng(0)
    for i in range(12):
        cliff = random_clifford(n, seed=int(rng.integers(2 ** 62)))
        sv = Statevector.from_instruction(cliff.to_circuit())
        for s in tb.to_pauli_strings(bx, bz, br, b=i):
            label = s[1:][::-1]
            ev = sv.expectation_value(Pauli(label))
            sign = -1.0 if s[0] == "-" else 1.0
            assert np.isclose(ev, sign), (i, s, ev)


def test_oracle_counts_and_known_values(line3_table):
    keys, costs = build_table(2, [(0, 1)], device="cpu", verbose=False)
    assert keys.numel() == 60
    assert torch.bincount(costs.long()).tolist() == [36, 24]
    assert keys.numel() == topo.num_stabilizer_states(2)

    keys3, costs3 = line3_table
    assert keys3.numel() == 1080
    assert torch.bincount(costs3.long()).tolist()[0] == 6 ** 3
    assert _optimum(line3_table, ["+ZII", "+IZI", "+IIZ"]) == 0
    assert _optimum(line3_table, ["+XXI", "+ZZI", "+IIZ"]) == 1        # Bell on an edge
    assert _optimum(line3_table, ["+XXX", "+ZZI", "+IZZ"]) == 2        # GHZ_3
    assert _optimum(line3_table, ["+XIX", "+ZIZ", "+IZI"]) == 3        # Bell across the bridge
    full = build_table(3, topo.full(3), device="cpu", verbose=False)
    assert _optimum(full, ["+XIX", "+ZIZ", "+IZI"]) == 1


@pytest.mark.parametrize("topology", ["line3", "full3"])
def test_potential_is_an_admissible_cx_lower_bound(topology, line3_table):
    """h(s) <= exact min-CX for every 3-qubit stabilizer state."""
    from src.stabilizer.oracle import decode_keys
    n, edges = topo.get(topology)
    keys, costs = line3_table if topology == "line3" else build_table(n, edges, device="cpu",
                                                                       verbose=False)
    env = SynthesisEnv(topology, num_envs=1, device="cpu", shaping=1.0, local_weight=0.0)
    X, Z, R = decode_keys(keys, n)
    h = -env._features(X, Z, R)[-1]
    assert (h <= costs.float() + 1e-6).all()
    assert (h[costs == 0] == 0).all()


def test_prep_circuit_inverts_the_episode():
    env = SynthesisEnv("line4", num_envs=32, device="cpu", seed=1)
    x0, z0, r0 = env.sample_targets(32)
    env.load(x0, z0, r0)
    g = torch.Generator().manual_seed(5)
    acts = []
    for _ in range(25):
        a = torch.randint(0, env.num_actions, (32,), generator=g)
        acts.append(a)
        env.step(a)
    acts = torch.stack(acts, 1)
    X0, Z0, R0, _ = tb.canonicalize(x0, z0, r0)
    for b in range(32):
        circ = prep_circuit(acts[b], env)
        # prep circuit applied to the episode's final state recovers the target
        x, z, r = env.x[b:b + 1].clone(), env.z[b:b + 1].clone(), env.r[b:b + 1].clone()
        for gate, qa, qb in circ:
            tb.apply_gate_uniform(x, z, r, gate, qa, qb)
        X, Z, R, _ = tb.canonicalize(x, z, r)
        assert torch.equal(X[0], X0[b]) and torch.equal(Z[0], Z0[b]) and torch.equal(R[0], R0[b])


def test_env_reward_telescopes_and_obs_shape():
    env = SynthesisEnv("t5", num_envs=64, device="cpu", seed=2, noise_aware=True,
                       scramble_max=30, pool_size=512)
    obs = env.reset()
    assert obs.shape == (64, env.obs_dim)
    assert env.action_mask().all()
    assert (env.cost_table > 0).all()
    phi0 = env.phi.clone()
    assert (phi0 <= 0).all() and (phi0 < 0).any()
    g = torch.Generator().manual_seed(9)
    total, cost = torch.zeros(64), torch.zeros(64)
    alive = torch.ones(64, dtype=torch.bool)
    for _ in range(12):
        mask = env.action_mask()
        a = torch.multinomial(mask.float(), 1, generator=g).squeeze(1)
        c = env.cost_table.gather(1, a[:, None]).squeeze(1)
        _, rew, done, _ = env.step(a)
        cost += c
        total += rew
        alive &= ~done
    # With shaping_gamma = 1 the shaping telescopes: sum r = -sum cost + Phi_T - Phi_0.
    expect = -cost + env.phi - phi0
    assert alive.any()
    assert torch.allclose(total[alive], expect[alive], atol=1e-4)
    n, E = env.n, len(env.edges)
    extra = n + E
    assert env.obs_dim == 2 * n * n + n + len(env.cut_sides) + n + n + 1 + extra
    from src.stabilizer.policy import ActorCritic
    net = ActorCritic(env.obs_dim, env.num_actions, hidden=32, layers=2)
    logits, v = net(obs, env.action_mask())
    assert logits.shape == (64, env.num_actions) and v.shape == (64,)
    logits_unmasked, _ = net(obs)
    assert logits_unmasked.shape == (64, env.num_actions)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("noise_aware", [False, True])
def test_cuda_graph_step_matches_eager(noise_aware):
    kw = dict(topology="t5", num_envs=256, device="cuda", seed=4, noise_aware=noise_aware,
              scramble_max=40, pool_size=2048, refresh_interval=7, pool_refresh=300)
    envs = [SynthesisEnv(**kw, cuda_graph=True), SynthesisEnv(**kw, cuda_graph=False)]
    outs = [e.reset().clone() for e in envs]
    assert torch.equal(outs[0], outs[1])
    g = torch.Generator(device="cuda").manual_seed(0)
    for step in range(120):
        a = torch.multinomial(envs[1].action_mask().float(), 1, generator=g).squeeze(1)
        res = [e.step(a) for e in envs]
        (o0, r0, d0, i0), (o1, r1, d1, i1) = res
        assert torch.equal(o0, o1) and torch.equal(r0, r1) and torch.equal(d0, d1), step
        assert torch.equal(i0["cx"], i1["cx"]) and torch.equal(envs[0].o_mask, envs[1].o_mask)
    # eval mode (no auto-reset) uses a second graph
    x, z, r = SynthesisEnv(**{**kw, "seed": 99}).sample_targets(256)
    outs = [e.load(x, z, r) for e in envs]
    for step in range(30):
        a = torch.multinomial(envs[1].action_mask().float(), 1, generator=g).squeeze(1)
        (o0, r0, d0, i0), (o1, r1, d1, i1) = [e.step(a) for e in envs]
        assert torch.equal(o0, o1) and torch.equal(r0, r1)
        assert torch.equal(i0["finished"], i1["finished"])


def test_beam_search_solves_and_respects_oracle(line3_table):
    from src.stabilizer.baselines import beam_search
    from src.stabilizer.evaluate import uniform_states
    X, Z, R = uniform_states(3, 40, seed=3)
    res = beam_search({"topology": "line3"}, X, Z, R, width=32, device="cpu")
    assert res["success"].all()
    opt = lookup(*line3_table, tb.exact_keys(X, Z, R))
    assert (res["cx"] >= opt.long()).all()


def test_qiskit_baseline_is_verified_and_bounded(line3_table):
    from src.stabilizer.baselines import qiskit_baseline
    from src.stabilizer.evaluate import uniform_states
    n, edges = topo.get("line3")
    X, Z, R = uniform_states(n, 10, seed=4)
    res = qiskit_baseline(X, Z, R, n, edges, seeds=(0,))
    opt = lookup(*line3_table, tb.exact_keys(X, Z, R)).long()
    assert (res["cx_exact"] >= opt).all()
    assert (res["cx_exact"] >= res["cx_free_perm"]).all()


def test_merge_single_qubit_preserves_the_state():
    from src.stabilizer.circuits import MINIMAL_WORD, counts, merge_single_qubit
    assert max(len(w) for w in MINIMAL_WORD.values()) <= 3
    n = 4
    g = torch.Generator().manual_seed(11)
    for trial in range(20):
        circ = []
        for _ in range(60):
            if torch.rand(1, generator=g) < 0.2:
                a, b = torch.randperm(n, generator=g)[:2].tolist()
                circ.append((tb.CX, a, b))
            else:
                q = int(torch.randint(0, n, (1,), generator=g))
                circ.append((int(torch.randint(0, 5, (1,), generator=g)), q, q))
        merged = merge_single_qubit(circ)
        x, z, r = tb.zero_state(1, n)
        for gate, a, b in circ:
            tb.apply_gate_uniform(x, z, r, gate, a, b)
        assert verify_prep(merged, n, *(t[0] for t in tb.canonicalize(x, z, r)[:3]))
        assert counts(merged)["cx"] == counts(circ)["cx"]
        assert counts(merged)["oneq"] <= 3 * (2 * counts(circ)["cx"] + n)


def test_verify_prep_on_ghz():
    circ = [(tb.H, 0, 0), (tb.CX, 0, 1), (tb.CX, 1, 2)]
    assert verify_prep(circ, 3, *(t[0] for t in _state(["+XXX", "+ZZI", "+IZZ"])))
    assert not verify_prep(circ[:2], 3, *(t[0] for t in _state(["+XXX", "+ZZI", "+IZZ"])))


def test_heldout_partition_is_disjoint():
    from src.stabilizer.evaluate import uniform_states
    ho = uniform_states(3, 50, seed=1, heldout=True)
    tr = uniform_states(3, 50, seed=1, heldout=False)
    assert tb.heldout_mask(*ho).all()
    assert (~tb.heldout_mask(*tr)).all()
    assert set(tb.exact_keys(*ho).tolist()).isdisjoint(set(tb.exact_keys(*tr).tolist()))


def test_named_targets_match_known_min_cx():
    from src.stabilizer.oracle import load_or_build
    from src.stabilizer.targets import catalog, ghz
    n, edges = topo.get("line3")
    table = load_or_build("line3", device="cpu", verbose=False)
    X, Z, R = ghz(3)
    assert lookup(*table, tb.exact_keys(X, Z, R)).tolist() == [2]
    names = {name: lookup(*table, tb.exact_keys(*tab))[0].item()
             for name, tab in catalog(3, edges)}
    assert names["ghz"] == 2
    assert names["device_graph"] == 2
    assert names["star"] >= 2
    assert names["ring"] >= names["device_graph"]


def test_named_targets_on_line4_are_distinct():
    """GHZ, two disjoint Bells, and [[4,2,2]] |10>_L are different states;
    none of them is a 4-circuit lookup table disguised as a catalog."""
    from src.stabilizer.oracle import load_or_build
    from src.stabilizer.targets import catalog
    n, edges = topo.get("line4")
    items = catalog(n, edges)
    keys = {name: int(tb.exact_keys(*tab)[0]) for name, tab in items}
    assert len(keys) == len(set(keys.values())), keys
    assert keys["ghz"] != keys["product_bells"]
    assert keys["ghz"] != keys["code_422_10"]
    table = load_or_build("line4", device="cpu", verbose=False)
    opt = {name: int(lookup(*table, tb.exact_keys(*tab))[0]) for name, tab in items}
    assert opt["ghz"] == 3
    assert opt["product_bells"] == 2
    assert opt["ring"] == 4


def test_noise_aware_beam_detours_a_hot_coupler():
    """Min-CX is a 1-CX Bell on the direct edge. With that coupler 200× hotter
    than the others, the same search under -log(1-e) costs takes the 3-CX
    mediator path, and the exact Pauli-twirl fidelity agrees."""
    from src.stabilizer.baselines import beam_search
    from src.stabilizer.env import SynthesisEnv
    from src.stabilizer.noise import fidelity
    from src.stabilizer.targets import from_generators
    X, Z, R = from_generators(["+XXI", "+ZZI", "+IIZ"])
    res_cx = beam_search({"topology": "full3"}, X, Z, R, width=32, device="cpu")
    assert res_cx["success"][0] and int(res_cx["cx"][0]) == 1

    edges = topo.full(3)  # (0,1), (0,2), (1,2)
    env = SynthesisEnv("full3", num_envs=1, device="cpu", noise_aware=True)
    e1 = torch.full((1, 3), 1e-9)
    e2 = torch.tensor([[0.20, 0.001, 0.001]])
    env.set_calibration(torch.tensor([0]), e1, e2)
    res_n = beam_search({"topology": "full3"}, X, Z, R, width=32, device="cpu",
                        costs=env.cost_table[0])
    assert res_n["success"][0]
    assert int(res_n["cx"][0]) == 3
    hot = (env.act_is_cx & (env.act_edge == 0)).nonzero(as_tuple=True)[0]
    assert float(res_n["cost"][0]) < float(env.cost_table[0, hot[0]])

    e1_list, e2_list = [0.0, 0.0, 0.0], [0.20, 0.001, 0.001]
    F_direct, _ = fidelity([(tb.H, 0, 0), (tb.CX, 0, 1)], 3, e1_list, e2_list, edges)
    F_detour, _ = fidelity(
        [(tb.H, 0, 0), (tb.CX, 0, 2), (tb.CX, 2, 1), (tb.CX, 0, 2)],
        3, e1_list, e2_list, edges)
    assert F_detour > F_direct
    assert abs(F_direct - (1.0 - 0.8 * 0.20)) < 1e-6


def test_weighted_oracle_compiles_a_hot_coupler_detour():
    """Exact min-infidelity on the oracle graph (not beam) takes 3 CX and
    higher Pauli-twirl F than the 1-CX circuit on a 20% coupler."""
    from src.stabilizer.noise_compile import compile_under
    from src.stabilizer.targets import from_generators
    X, Z, R = from_generators(["+XXI", "+ZZI", "+IIZ"])
    e1, e2 = [1e-9, 1e-9, 1e-9], [0.20, 0.001, 0.001]
    rep = compile_under("full3", X, Z, R, e1, e2, device="cpu")
    assert rep["opt_cx"] == 1 and rep["min_cx"]["cx"] == 1 and rep["min_cx"]["ok"]
    assert rep["min_infidelity"]["cx"] == 3 and rep["min_infidelity"]["ok"]
    assert rep["min_infidelity"]["F"] > rep["min_cx"]["F"]


def test_five_qubit_code_is_a_stabilizer_state():
    from src.stabilizer.targets import five_qubit_logical_zero
    X, Z, R = five_qubit_logical_zero()
    assert X.shape == (1, 5, 5)
    # RREF has full rank (5 independent generators).
    assert tb.exact_keys(X, Z, R).numel() == 1
