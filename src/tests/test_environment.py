"""
Sanity checks for QuantumPrepEnv.

Runs deterministic gate sequences and verifies observations, rewards,
termination, action masking, noise behavior, multi-target mode, and the IBM
native gate set. Runnable two ways:

    pytest src/tests/test_environment.py
    python -m src.tests.test_environment
"""
from src.environment.quantum_env import QuantumPrepEnv
import numpy as np


def run_path(env, name, actions, expect_fidelity_min=None, expect_terminated=None):
    obs, info = env.reset()
    cumulative_reward = 0.0
    terminated = False

    print(f"\n--- {name} ---")
    print(f"  Initial fidelity:  {info['fidelity']:.4f}")

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        cumulative_reward += reward
        gate = env._gate_name_map[action]
        print(f"  Step {i+1}: {gate:15s}  fid={info['fidelity']:.4f}  "
              f"rew={reward:+.4f}  term={terminated}")

        if terminated or truncated:
            break

    print(f"  Cumulative reward: {cumulative_reward:+.4f}")
    print(f"  Final fidelity:    {info['fidelity']:.4f}")

    if expect_fidelity_min is not None:
        assert info['fidelity'] >= expect_fidelity_min, (
            f"Expected fidelity >= {expect_fidelity_min}, got {info['fidelity']:.4f}")
    if expect_terminated is not None:
        assert terminated == expect_terminated, (
            f"Expected terminated={expect_terminated}, got {terminated}")

    return info, cumulative_reward


def test_optimal_bell_terminates():
    """H(Q0) + CNOT(0->1) reaches F~1.0 and terminates."""
    env = QuantumPrepEnv()
    run_path(env, "Optimal Bell (H0 + CNOT01)", actions=[0, 6],
             expect_fidelity_min=0.95, expect_terminated=True)
    env.close()


def test_identity_makes_no_progress():
    env = QuantumPrepEnv()
    info, _ = run_path(env, "Identity x5 (no progress)",
                       actions=[8, 8, 8, 8, 8], expect_terminated=False)
    assert abs(info["fidelity"] - 0.5) < 1e-9
    env.close()


def test_masked_repeat_is_a_wasted_step():
    """A self-inverse gate repeat is blocked: the state does not move back."""
    env = QuantumPrepEnv()
    info, _ = run_path(env, "X0 + X0 (second is masked)", actions=[2, 2],
                       expect_terminated=False)
    # X0 put us in |10> (F=0); the masked repeat must NOT undo it.
    assert info["fidelity"] < 0.01
    assert info["steps"] == 2
    env.close()


def test_observation_structure():
    env = QuantumPrepEnv()
    obs, _ = env.reset()
    assert obs.shape == (17,), f"Obs shape should be (17,), got {obs.shape}"
    zz_idx = 6 + 8  # ZZ is the last correlator (index 14 in obs)
    # For |00>: <Z0>=<Z1>=<ZZ>=+1, <XX>=0, fidelity 0.5, step 0
    assert abs(obs[2] - 1.0) < 1e-6
    assert abs(obs[5] - 1.0) < 1e-6
    assert abs(obs[zz_idx] - 1.0) < 1e-6
    assert abs(obs[6]) < 1e-6
    assert abs(obs[15] - 0.5) < 1e-6
    assert obs[16] == 0.0

    # After H0 + CNOT -> Bell state: <XX>=+1, <YY>=-1, <ZZ>=+1, locals ~0
    obs, _, _, _, _ = env.step(0)
    obs, _, _, _, _ = env.step(6)
    xy_idx, yy_idx = 6 + 1, 6 + 4
    assert abs(obs[0]) < 1e-6 and abs(obs[2]) < 1e-6
    assert abs(obs[6] - 1.0) < 1e-6
    assert abs(obs[xy_idx]) < 1e-6
    assert abs(obs[yy_idx] + 1.0) < 1e-6
    assert abs(obs[zz_idx] - 1.0) < 1e-6
    assert obs[15] > 0.999
    env.close()


def test_reward_and_info_for_optimal_path():
    env = QuantumPrepEnv()
    info, cum_reward = run_path(env, "Reward check (optimal path)", actions=[0, 6])
    assert cum_reward > 4.0, f"Expected cumulative reward > 4.0, got {cum_reward:.4f}"
    assert "max_fidelity" in info
    assert "completed" in info
    assert "episode_return" in info
    assert info["completed"] == 1.0
    assert info["final_fidelity"] > 0.999
    assert info["episode_length"] == 2.0
    env.close()


def test_completion_threshold_override():
    env_strict = QuantumPrepEnv(completion_threshold=0.999)
    env_strict.reset()
    env_strict.step(0)
    _, _, terminated, _, _ = env_strict.step(6)
    assert terminated, "Expected termination at threshold=0.999 for perfect Bell state"
    env_strict.close()

    env_low = QuantumPrepEnv(completion_threshold=0.40)
    env_low.reset()
    # Initial F=0.5 > 0.40; identity keeps F at 0.5, checked after the step.
    _, _, terminated, _, _ = env_low.step(8)
    assert terminated, "Expected termination at threshold=0.40 when F=0.5"
    env_low.close()


def test_noisy_environment_degrades_fidelity():
    noisy_env = QuantumPrepEnv(
        amplitude_damping_rate=0.05,
        dephasing_rate=0.02,
        depolarizing_rate=0.01,
        gate_time=0.1,
        completion_threshold=1.0,  # prevent early termination
    )
    _, info = noisy_env.reset()
    assert abs(info["fidelity"] - 0.5) < 1e-9, "No noise acts at reset"

    noisy_env.step(0)
    _, _, _, _, info = noisy_env.step(6)
    fid_after_cnot = info["fidelity"]
    assert fid_after_cnot < 1.0, "Expected fidelity < 1.0 under noise"
    assert fid_after_cnot > 0.5, "Noise shouldn't destroy the circuit"

    # Fidelity decays further while idling under noise
    _, _, _, _, info_idle = noisy_env.step(8)
    assert info_idle["fidelity"] <= fid_after_cnot + 1e-6
    noisy_env.close()


def test_multi_target_spaces_and_sampling():
    env_single = QuantumPrepEnv()
    obs, _ = env_single.reset()
    assert obs.shape == (17,), "Default env obs must stay (17,)"
    env_single.close()

    mt_env = QuantumPrepEnv(multi_target=True, seed=0)
    assert mt_env.observation_space.shape == (32,)
    obs, info = mt_env.reset()
    assert obs.shape == (32,)
    np.testing.assert_allclose(
        obs[17:32], mt_env._target_paulis[mt_env.target_index], atol=1e-6,
        err_msg="Target block of obs must match the sampled target's Paulis")
    name = mt_env.target_names[mt_env.target_index]
    assert info[f"target_{name}"] == 1.0, "Per-step target one-hot flag missing/wrong"

    seen = set()
    for _ in range(64):
        mt_env.reset()
        seen.add(mt_env.target_index)
    assert seen == {0, 1, 2, 3}, f"Expected all 4 targets across resets, saw {seen}"
    mt_env.close()


def test_multi_target_initial_fidelities():
    # Initial fidelity from |00>: phi+/- = 0.5, psi+/- = 0.0
    for idx, expect_f0 in [(0, 0.5), (1, 0.5), (2, 0.0), (3, 0.0)]:
        e = QuantumPrepEnv(multi_target=True, fixed_target_index=idx)
        _, info = e.reset()
        assert abs(info["fidelity"] - expect_f0) < 1e-6, (
            f"{e.target_names[idx]}: expected F_init={expect_f0}, got {info['fidelity']:.4f}")
        e.close()


# Scripted optimal circuits (depths 2/3/3/4) for the textbook gate set.
OPTIMAL_CIRCUITS = {
    0: [0, 6],         # phi_plus:  H0 -> CNOT01
    1: [0, 4, 6],      # phi_minus: H0 -> Z0 -> CNOT01
    2: [0, 3, 6],      # psi_plus:  H0 -> X1 -> CNOT01
    3: [0, 3, 4, 6],   # psi_minus: H0 -> X1 -> Z0 -> CNOT01
}


def test_multi_target_optimal_circuits():
    for idx, actions in OPTIMAL_CIRCUITS.items():
        e = QuantumPrepEnv(multi_target=True, fixed_target_index=idx)
        e.reset()
        name = e.target_names[idx]
        terminated = False
        for action in actions:
            _, _, terminated, _, info = e.step(action)
        assert terminated, f"{name}: optimal circuit should terminate the episode"
        assert info["fidelity"] > 0.999, (
            f"{name}: expected F~1.0, got {info['fidelity']:.4f}")
        assert f"final_fidelity_{name}" in info, (
            f"Missing per-target end-of-episode key for {name}")
        circuit = " -> ".join(e._gate_name_map[a] for a in actions)
        print(f"  {name:9s} ({len(actions)} gates): F={info['fidelity']:.4f}  {circuit}")
        e.close()


def test_multi_target_meta_noise_sampling():
    combo = QuantumPrepEnv(multi_target=True, meta_noise=True,
                           completion_threshold=0.80, seed=0)
    obs, _ = combo.reset()
    assert obs.shape == (32,)

    rate_keys = ("amplitude_damping_rate", "dephasing_rate", "depolarizing_rate",
                 "bit_flip_rate", "thermal_occupation")
    rates_seen = {k: set() for k in rate_keys}
    targets_seen = set()
    for _ in range(32):
        combo.reset()
        targets_seen.add(combo.target_index)
        for k in rate_keys:
            rates_seen[k].add(round(getattr(combo, k), 6))
    assert targets_seen == {0, 1, 2, 3}
    for k in rate_keys:
        assert len(rates_seen[k]) > 1, f"meta_noise should resample {k} per episode"
    assert max(rates_seen["amplitude_damping_rate"]) <= 0.2 + 1e-9
    combo.close()


def test_multi_target_meta_noise_completions():
    # Scripted optimal circuits still complete at threshold 0.80 under sampled
    # meta-noise. Worst-case ceilings sit above 0.80 for every target, but the
    # margin shrinks with depth -- allow a few near-worst-case draws to miss.
    for idx, actions in OPTIMAL_CIRCUITS.items():
        e = QuantumPrepEnv(multi_target=True, meta_noise=True,
                           fixed_target_index=idx, completion_threshold=0.80,
                           seed=1000 + idx)
        completions, fids = 0, []
        for _ in range(20):
            e.reset()
            terminated = False
            for action in actions:
                _, _, terminated, _, info = e.step(action)
                if terminated:
                    break
            completions += int(terminated)
            fids.append(info["fidelity"])
        name = e.target_names[idx]
        print(f"  {name:9s}: {completions}/20 complete @0.80 under meta-noise, "
              f"mean F_end={np.mean(fids):.4f}")
        assert completions >= 15, (
            f"{name}: expected >=15/20 completions at 0.80 under meta-noise, "
            f"got {completions}")
        e.close()


def test_ibm_gate_set_masking():
    env_tb = QuantumPrepEnv()
    assert env_tb._inverse_action == {i: i for i in range(9)}, (
        "Textbook gates must all be detected as self-inverse")
    env_tb.close()

    ibm = QuantumPrepEnv(gate_set="ibm")
    assert ibm.action_space.n == 19
    obs, info = ibm.reset()
    assert obs.shape == (17,)
    name_to_action = {v: k for k, v in ibm._gate_name_map.items()}
    sx0 = name_to_action["SX Q0"]
    rz_p2_q0 = name_to_action["Rz(pi/2) Q0"]
    rz_m2_q0 = name_to_action["Rz(-pi/2) Q0"]

    # SX is NOT self-inverse: repeating it must stay unmasked, and SX,SX = X
    # (|00> -> |10>, so <Z0> flips from +1 to -1).
    _, _, _, _, info = ibm.step(sx0)
    assert info["action_mask"][sx0], "SX repeat must not be masked (not self-inverse)"
    obs, _, _, _, _ = ibm.step(sx0)
    assert obs[2] < -0.999, f"SX,SX should equal X (expect <Z0>=-1), got {obs[2]:.3f}"

    # Inverse-aware masking: after Rz(pi/2), the masked action is Rz(-pi/2)
    # on the same qubit -- not the previous action itself.
    ibm.reset()
    _, _, _, _, info = ibm.step(rz_p2_q0)
    assert not info["action_mask"][rz_m2_q0], "Rz(-pi/2) must be masked after Rz(pi/2)"
    assert info["action_mask"][rz_p2_q0], "Rz(pi/2) repeat must NOT be masked"
    ibm.close()


def test_ibm_native_bell_circuit():
    # Minimal native Bell circuit (3 actions, only 2 physical pulses):
    # SX(Q0) -> CX(0->1) -> Rz(pi/2)(Q1) prepares |Phi+> exactly. (SX|0> has
    # relative phase -i, so the correcting rotation is +pi/2.)
    ibm = QuantumPrepEnv(gate_set="ibm")
    ibm.reset()
    name_to_action = {v: k for k, v in ibm._gate_name_map.items()}
    terminated = False
    for action in (name_to_action["SX Q0"], name_to_action["CX (0->1)"],
                   name_to_action["Rz(pi/2) Q1"]):
        _, _, terminated, _, info = ibm.step(action)
    assert terminated, "Native Bell circuit should terminate the episode"
    assert info["fidelity"] > 0.999
    print(f"  SX(Q0) -> CX(0->1) -> Rz(pi/2)(Q1): F={info['fidelity']:.4f}")
    ibm.close()


def test_ibm_virtual_rz_skips_noise():
    # Virtual Rz: zero-duration frame change, so no noise acts on Rz steps.
    # |00> is an Rz eigenstate, so under depolarizing noise fidelity must stay
    # exactly 0.5 after an Rz step but decay after a physical Identity step.
    ibm_noisy = QuantumPrepEnv(gate_set="ibm", depolarizing_rate=0.05,
                               completion_threshold=1.0)
    _, info = ibm_noisy.reset()
    name_to_action = {v: k for k, v in ibm_noisy._gate_name_map.items()}
    f0 = info["fidelity"]
    _, _, _, _, info = ibm_noisy.step(name_to_action["Rz(pi/2) Q0"])
    assert abs(info["fidelity"] - f0) < 1e-9, (
        f"Virtual Rz must not decohere: F {f0:.6f} -> {info['fidelity']:.6f}")
    _, _, _, _, info = ibm_noisy.step(name_to_action["Identity"])
    assert info["fidelity"] < f0 - 1e-6, "Physical idle step must decohere"
    ibm_noisy.close()


ALL_CHECKS = [
    test_optimal_bell_terminates,
    test_identity_makes_no_progress,
    test_masked_repeat_is_a_wasted_step,
    test_observation_structure,
    test_reward_and_info_for_optimal_path,
    test_completion_threshold_override,
    test_noisy_environment_degrades_fidelity,
    test_multi_target_spaces_and_sampling,
    test_multi_target_initial_fidelities,
    test_multi_target_optimal_circuits,
    test_multi_target_meta_noise_sampling,
    test_multi_target_meta_noise_completions,
    test_ibm_gate_set_masking,
    test_ibm_native_bell_circuit,
    test_ibm_virtual_rz_skips_noise,
]


def main():
    print("=== QuantumPrepEnv Sanity Checks ===")
    for check in ALL_CHECKS:
        print(f"\n[{check.__name__}]")
        check()
    print("\n=== ALL SANITY CHECKS PASSED ===")


if __name__ == "__main__":
    main()
