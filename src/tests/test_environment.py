"""
Sanity-check script for QuantumPrepEnv.

Runs deterministic gate sequences and verifies that the environment
produces the expected fidelity and reward values. This validates that
the observation space, reward function, and termination logic work
correctly before any training is attempted.
"""
from src.environment.quantum_env import QuantumPrepEnv
import numpy as np


def run_path(env, name, actions, expect_fidelity_min=None, expect_terminated=None):
    obs, info = env.reset()
    cumulative_reward = 0.0
    terminated = False

    print(f"\n--- {name} ---")
    print(f"  Initial obs shape: {obs.shape}  (expect 17)")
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
    print(f"  Final entanglement:{info['entanglement']:.4f}")

    if expect_fidelity_min is not None:
        assert info['fidelity'] >= expect_fidelity_min, (
            f"Expected fidelity >= {expect_fidelity_min}, got {info['fidelity']:.4f}")
    if expect_terminated is not None:
        assert terminated == expect_terminated, (
            f"Expected terminated={expect_terminated}, got {terminated}")

    return info, cumulative_reward


def main():
    env = QuantumPrepEnv()

    print("=== QuantumPrepEnv Sanity Check ===")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    print(f"Max steps:         {env.max_steps}")

    # 1. Optimal Bell state: H(Q0) + CNOT(0->1) -> fidelity ~1.0, should terminate
    run_path(env, "Optimal Bell (H0 + CNOT01)",
             actions=[0, 6],
             expect_fidelity_min=0.95,
             expect_terminated=True)

    # 2. No-ops only -- should NOT terminate, low fidelity
    run_path(env, "Identity x5 (no progress)",
             actions=[8, 8, 8, 8, 8],
             expect_terminated=False)

    # 3. Cancelling moves: X0 then X0 again (back to start)
    run_path(env, "X0 + X0 (cancel out)",
             actions=[2, 2],
             expect_terminated=False)

    # 4. Verify observation contains two-qubit correlators
    obs, _ = env.reset()
    assert obs.shape == (17,), f"Obs shape should be (17,), got {obs.shape}"
    # For |00>: <ZZ> should be +1, <XX>=<YY>=0
    zz_idx = 6 + 8  # ZZ is the last correlator (index 14 in obs)
    print(f"\n--- Observation structure check (|00> state) ---")
    print(f"  <Z0>={obs[2]:.3f} (expect +1)")
    print(f"  <Z1>={obs[5]:.3f} (expect +1)")
    print(f"  <ZZ>={obs[zz_idx]:.3f} (expect +1)")
    print(f"  <XX>={obs[6]:.3f} (expect 0)")
    print(f"  Fidelity in obs={obs[15]:.3f}")
    print(f"  Step/max in obs={obs[16]:.3f} (expect 0)")

    # After H0 + CNOT -> Bell state: <XX>=+1, <YY>=-1, <ZZ>=+1
    obs, _ = env.reset()
    obs, _, _, _, info = env.step(0)  # H0
    obs, _, _, _, info = env.step(6)  # CNOT01
    print(f"\n--- Observation structure check (Bell state) ---")
    print(f"  <X0>={obs[0]:.3f} (expect 0)")
    print(f"  <Z0>={obs[2]:.3f} (expect 0)")
    print(f"  <XX>={obs[6]:.3f} (expect +1)")
    xy_idx = 6 + 1  # XY
    yy_idx = 6 + 4  # YY
    print(f"  <XY>={obs[xy_idx]:.3f} (expect 0)")
    print(f"  <YY>={obs[yy_idx]:.3f} (expect -1)")
    print(f"  <ZZ>={obs[zz_idx]:.3f} (expect +1)")
    print(f"  Fidelity in obs={obs[15]:.3f} (expect ~1)")

    # 5. Verify cumulative reward is positive for optimal path
    info, cum_reward = run_path(env, "Reward check: optimal path should be highly positive",
                                 actions=[0, 6])
    assert cum_reward > 4.0, f"Expected cumulative reward > 4.0 for optimal path, got {cum_reward:.4f}"

    # 6. Verify new info fields exist
    assert "max_fidelity" in info, "Missing 'max_fidelity' in info"
    assert "completed" in info, "Missing 'completed' in info"
    assert "episode_return" in info, "Missing 'episode_return' in info"
    assert info["completed"] == 1.0, f"Expected completed=1.0 for optimal path, got {info['completed']}"
    print(f"\n--- New info fields check ---")
    print(f"  max_fidelity:  {info['max_fidelity']:.4f}")
    print(f"  completed:     {info['completed']}")
    print(f"  episode_return:{info['episode_return']:+.4f}")

    # 7. Configurable completion_threshold
    env_strict = QuantumPrepEnv(completion_threshold=0.999)
    obs, _ = env_strict.reset()
    obs, _, terminated, _, _ = env_strict.step(0)  # H0
    obs, _, terminated, _, info = env_strict.step(6)  # CNOT01 -> F~1.0
    assert terminated, "Expected termination at threshold=0.999 for perfect Bell state"
    env_strict.close()

    env_low = QuantumPrepEnv(completion_threshold=0.40)
    obs, _ = env_low.reset()
    # Initial F=0.5 > 0.40, so first action that doesn't lower fidelity should terminate
    # Actually, completion is checked after step, and initial F=0.5 > 0.40.
    # The identity gate keeps F at 0.5, which is > 0.40, so it should terminate.
    obs, _, terminated, _, _ = env_low.step(8)  # Identity -> F stays at 0.5
    assert terminated, "Expected termination at threshold=0.40 when F=0.5"
    env_low.close()
    print(f"  completion_threshold override: OK")

    env.close()

    # 8. Noisy environment: noise degrades fidelity below 1.0
    print(f"\n--- Noisy environment check ---")
    noisy_env = QuantumPrepEnv(
        amplitude_damping_rate=0.05,
        dephasing_rate=0.02,
        depolarizing_rate=0.01,
        gate_time=0.1,
        completion_threshold=1.0,  # prevent early termination
    )
    obs, info = noisy_env.reset()
    print(f"  Initial fidelity (noisy): {info['fidelity']:.4f} (expect 0.5, no noise at reset)")

    obs, _, _, _, info = noisy_env.step(0)  # H0
    fid_after_h = info['fidelity']
    print(f"  After H(Q0): fid={fid_after_h:.4f}")

    obs, _, _, _, info = noisy_env.step(6)  # CNOT01
    fid_after_cnot = info['fidelity']
    print(f"  After CNOT:  fid={fid_after_cnot:.4f}")

    assert fid_after_cnot < 1.0, (
        f"Expected fidelity < 1.0 under noise, got {fid_after_cnot:.4f}")
    assert fid_after_cnot > 0.5, (
        f"Expected fidelity > 0.5 (noise shouldn't destroy the circuit), got {fid_after_cnot:.4f}")
    print(f"  Noise degradation: {1.0 - fid_after_cnot:.4f} (fidelity loss from ideal)")

    # Verify fidelity decays further with idle steps under noise
    obs, _, _, _, info_idle = noisy_env.step(8)  # Identity (idle under noise)
    fid_idle = info_idle['fidelity']
    print(f"  After idle:  fid={fid_idle:.4f} (expect further decay)")
    assert fid_idle <= fid_after_cnot + 1e-6, (
        f"Fidelity should not increase under noise with identity gate")

    noisy_env.close()
    print(f"  Noisy environment: OK")

    # 9. Multi-target mode: 4 Bell states, 32-dim obs, per-target metrics
    print(f"\n--- Multi-target (4 Bell states) checks ---")
    env_single = QuantumPrepEnv()
    obs, _ = env_single.reset()
    assert obs.shape == (17,), f"Default env obs must stay (17,), got {obs.shape}"
    env_single.close()

    mt_env = QuantumPrepEnv(multi_target=True)
    assert mt_env.observation_space.shape == (32,), (
        f"Multi-target obs space should be (32,), got {mt_env.observation_space.shape}")
    obs, info = mt_env.reset()
    assert obs.shape == (32,), f"Multi-target obs should be (32,), got {obs.shape}"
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
    print(f"  Obs space (32,), target block consistent, all 4 targets sampled: OK")

    # Initial fidelity from |00>: phi+/- = 0.5, psi+/- = 0.0
    for idx, expect_f0 in [(0, 0.5), (1, 0.5), (2, 0.0), (3, 0.0)]:
        e = QuantumPrepEnv(multi_target=True, fixed_target_index=idx)
        _, info = e.reset()
        assert abs(info["fidelity"] - expect_f0) < 1e-6, (
            f"{e.target_names[idx]}: expected F_init={expect_f0}, got {info['fidelity']:.4f}")
        e.close()
    print(f"  Initial fidelities (0.5 / 0.5 / 0.0 / 0.0): OK")

    # Scripted optimal circuits (depths 2/3/3/4) reach F~1.0 and terminate
    optimal_circuits = {
        0: [0, 6],         # phi_plus:  H0 -> CNOT01
        1: [0, 4, 6],      # phi_minus: H0 -> Z0 -> CNOT01
        2: [0, 3, 6],      # psi_plus:  H0 -> X1 -> CNOT01
        3: [0, 3, 4, 6],   # psi_minus: H0 -> X1 -> Z0 -> CNOT01
    }
    for idx, actions in optimal_circuits.items():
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

    # 10. Combined multi-target + meta-noise (Experiment 7 preconditions)
    print(f"\n--- Multi-target + meta-noise combined checks ---")
    np.random.seed(0)
    combo = QuantumPrepEnv(multi_target=True, meta_noise=True,
                           completion_threshold=0.80)
    obs, info = combo.reset()
    assert obs.shape == (32,), f"Combined env obs should be (32,), got {obs.shape}"

    rate_keys = ("amplitude_damping_rate", "dephasing_rate", "depolarizing_rate",
                 "bit_flip_rate", "thermal_occupation")
    rates_seen = {k: set() for k in rate_keys}
    targets_seen = set()
    for _ in range(32):
        combo.reset()
        targets_seen.add(combo.target_index)
        for k in rate_keys:
            rates_seen[k].add(round(getattr(combo, k), 6))
    assert targets_seen == {0, 1, 2, 3}, (
        f"Expected all 4 targets under meta-noise, saw {targets_seen}")
    for k in rate_keys:
        assert len(rates_seen[k]) > 1, f"meta_noise should resample {k} per episode"
    assert max(rates_seen["amplitude_damping_rate"]) <= 0.2 + 1e-9, (
        "amplitude_damping_rate sampled outside U(0, 0.2)")
    combo.close()
    print(f"  32-dim obs, all 4 targets sampled, noise rates resampled per episode: OK")

    # Scripted optimal circuits still complete at threshold 0.80 under sampled
    # meta-noise. Worst-case ceilings (noise_analysis --multi_bell) sit above
    # 0.80 for every target, but the margin shrinks with depth -- allow a few
    # near-worst-case noise draws to miss.
    np.random.seed(1)
    for idx, actions in optimal_circuits.items():
        e = QuantumPrepEnv(multi_target=True, meta_noise=True,
                           fixed_target_index=idx, completion_threshold=0.80)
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
    print(f"  Multi-target + meta-noise: OK")

    # 11. IBM native gate set (Experiment 8): {SX, Rz(k*pi/4), CX}
    print(f"\n--- IBM native gate set checks ---")
    env_tb = QuantumPrepEnv()
    assert env_tb._inverse_action == {i: i for i in range(9)}, (
        "Textbook gates must all be detected as self-inverse")
    env_tb.close()

    ibm = QuantumPrepEnv(gate_set="ibm")
    assert ibm.action_space.n == 19, (
        f"IBM set should have 19 actions, got {ibm.action_space.n}")
    obs, info = ibm.reset()
    assert obs.shape == (17,), f"IBM env obs must stay (17,), got {obs.shape}"
    name_to_action = {v: k for k, v in ibm._gate_name_map.items()}
    sx0 = name_to_action["SX Q0"]
    rz_p2_q0 = name_to_action["Rz(pi/2) Q0"]
    rz_m2_q0 = name_to_action["Rz(-pi/2) Q0"]
    rz_p2_q1 = name_to_action["Rz(pi/2) Q1"]
    cx01 = name_to_action["CX (0->1)"]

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
    print(f"  19 actions, SX repeat allowed, Rz(theta) masks Rz(-theta): OK")

    # Minimal native Bell circuit (3 actions, only 2 physical pulses):
    # SX(Q0) -> CX(0->1) -> Rz(pi/2)(Q1) prepares |Phi+> exactly. (SX|0> has
    # relative phase -i, so the correcting rotation is +pi/2; Rz(-pi/2) at the
    # same spot lands on |Phi-> instead -- same depth for both Phi targets.)
    ibm.reset()
    terminated = False
    for action in (sx0, cx01, rz_p2_q1):
        _, _, terminated, _, info = ibm.step(action)
    assert terminated, "Native Bell circuit should terminate the episode"
    assert info["fidelity"] > 0.999, (
        f"Native Bell circuit: expected F~1.0, got {info['fidelity']:.4f}")
    print(f"  SX(Q0) -> CX(0->1) -> Rz(pi/2)(Q1): F={info['fidelity']:.4f}")
    ibm.close()

    # Virtual Rz: zero-duration frame change, so no noise acts on Rz steps.
    # |00> is an Rz eigenstate, so under depolarizing noise fidelity must stay
    # exactly 0.5 after an Rz step but decay after a physical Identity step.
    ibm_noisy = QuantumPrepEnv(gate_set="ibm", depolarizing_rate=0.05,
                               completion_threshold=1.0)
    _, info = ibm_noisy.reset()
    f0 = info["fidelity"]
    _, _, _, _, info = ibm_noisy.step(rz_p2_q0)
    assert abs(info["fidelity"] - f0) < 1e-9, (
        f"Virtual Rz must not decohere: F {f0:.6f} -> {info['fidelity']:.6f}")
    _, _, _, _, info = ibm_noisy.step(name_to_action["Identity"])
    assert info["fidelity"] < f0 - 1e-6, (
        f"Physical idle step must decohere: F stayed {info['fidelity']:.6f}")
    ibm_noisy.close()
    print(f"  Virtual Rz skips noise, physical idle decoheres: OK")

    print("\n=== ALL SANITY CHECKS PASSED ===")


if __name__ == "__main__":
    main()
