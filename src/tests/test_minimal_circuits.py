"""
Golden-value tests for the brute-force minimal-circuit search.

Pins the depths noise_analysis reports and the docs cite: textbook Bell
depths 2/3/3/4 across the four targets, IBM-native |Phi+> at 3 actions
(2 physical pulses).
"""
from src.environment.quantum_env import QuantumPrepEnv
from src.tools.noise_analysis import find_minimal_circuits


def test_textbook_bell_depth():
    env = QuantumPrepEnv(completion_threshold=1.0)
    depth, circuits = find_minimal_circuits(env, max_depth=3)
    assert depth == 2 and circuits
    env.close()


def test_textbook_multi_bell_depths():
    expected = {0: 2, 1: 3, 2: 3, 3: 4}
    for idx, want in expected.items():
        env = QuantumPrepEnv(multi_target=True, fixed_target_index=idx,
                             completion_threshold=1.0)
        env.reset()
        depth, circuits = find_minimal_circuits(env, max_depth=want)
        assert depth == want, f"target {idx}: expected depth {want}, got {depth}"
        assert circuits
        env.close()


def test_ibm_bell_depth():
    env = QuantumPrepEnv(gate_set="ibm", completion_threshold=1.0)
    depth, circuits = find_minimal_circuits(env, max_depth=3)
    assert depth == 3 and circuits
    env.close()
