"""
Noise ceiling analysis for QuantumPrepEnv.

Brute-forces the minimal-depth circuit(s) that prepare the target state in
the configured gate set (noiseless search), then runs them under the
specified noise parameters and reports the achievable fidelity. Use this
before training to determine an appropriate completion_threshold.

Usage:
    python -m src.tools.noise_analysis
    python -m src.tools.noise_analysis --gate_set ibm
    python -m src.tools.noise_analysis --amplitude_damping_rate 0.1 --dephasing_rate 0.05
"""
import argparse
import numpy as np
from src.environment.quantum_env import QuantumPrepEnv


def find_minimal_circuits(env, fidelity_target=0.999, max_depth=6, max_circuits=256):
    """Iterative-deepening search for the shortest circuits reaching the target.

    Noiseless pure-state propagation with raw numpy matrices, so brute force
    is cheap even for the 19-action IBM set (19^4 ~ 130K sequences). Mirrors
    the env's dynamic masking: the in-set inverse of the previous gate is
    skipped, as are identity-equivalent gates (wasted moves).

    Returns (min_depth, circuits) where circuits is a list of action lists,
    or (None, []) if nothing reaches the target within max_depth.
    """
    mats = {a: g.full() for a, g in env._gate_map.items()}
    dim = next(iter(mats.values())).shape[0]
    eye = np.eye(dim)
    useful = [
        a for a, m in mats.items()
        if not (abs(abs(m[0, 0]) - 1.0) < 1e-9 and np.allclose(m, m[0, 0] * eye, atol=1e-9))
    ]
    rho_target = env.target_state.full()
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1.0  # initial state |0...0>

    solutions = []

    def dfs(psi, seq, remaining):
        if len(solutions) >= max_circuits:
            return
        if remaining == 0:
            if np.real(np.conj(psi) @ (rho_target @ psi)) > fidelity_target:
                solutions.append(list(seq))
            return
        blocked = env._inverse_action.get(seq[-1]) if seq else None
        for a in useful:
            if a == blocked:
                continue
            seq.append(a)
            dfs(mats[a] @ psi, seq, remaining - 1)
            seq.pop()

    for depth in range(1, max_depth + 1):
        dfs(psi0, [], depth)
        if solutions:
            return depth, solutions
    return None, []


def analyze_noise_ceiling(env_kwargs, gate_sequence, num_trials=100):
    """Run a fixed gate sequence under noise and report fidelity statistics.

    Because Lindblad evolution via mesolve is deterministic for a given state
    and collapse operators, a single trial suffices for fixed noise. Multiple
    trials are useful for meta_noise mode where rates are randomized.
    """
    fidelities = []
    for _ in range(num_trials):
        env = QuantumPrepEnv(**env_kwargs)
        obs, info = env.reset()
        for action in gate_sequence:
            obs, reward, terminated, truncated, info = env.step(action)
        fidelities.append(info['fidelity'])
        env.close()

    return np.array(fidelities)


def main():
    parser = argparse.ArgumentParser(description="Noise ceiling analysis")
    parser.add_argument("--gate_set", type=str, default="textbook",
                        choices=["textbook", "ibm"])
    parser.add_argument("--amplitude_damping_rate", type=float, default=0.05)
    parser.add_argument("--dephasing_rate", type=float, default=0.02)
    parser.add_argument("--depolarizing_rate", type=float, default=0.01)
    parser.add_argument("--bit_flip_rate", type=float, default=0.0)
    parser.add_argument("--thermal_occupation", type=float, default=0.0)
    parser.add_argument("--gate_time", type=float, default=0.1)
    parser.add_argument("--meta_noise", action="store_true")
    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--search_depth", type=int, default=6,
                        help="Max circuit depth for the minimal-circuit search")
    parser.add_argument("--max_depth", type=int, default=10,
                        help="Test circuits up to this many gates to check for compensating sequences")
    args = parser.parse_args()

    env_kwargs = {
        "gate_set": args.gate_set,
        "amplitude_damping_rate": args.amplitude_damping_rate,
        "dephasing_rate": args.dephasing_rate,
        "depolarizing_rate": args.depolarizing_rate,
        "bit_flip_rate": args.bit_flip_rate,
        "thermal_occupation": args.thermal_occupation,
        "gate_time": args.gate_time,
        "meta_noise": args.meta_noise,
        "completion_threshold": 1.0,  # never terminate early
    }
    noiseless_kwargs = {
        **env_kwargs, "meta_noise": False, "amplitude_damping_rate": 0.0,
        "dephasing_rate": 0.0, "depolarizing_rate": 0.0,
        "bit_flip_rate": 0.0, "thermal_occupation": 0.0,
    }

    print("=" * 60)
    print("NOISE CEILING ANALYSIS")
    print("=" * 60)
    print(f"\nGate set: {args.gate_set}")
    print(f"Noise parameters:")
    for k in ("amplitude_damping_rate", "dephasing_rate", "depolarizing_rate",
              "bit_flip_rate", "thermal_occupation", "gate_time"):
        print(f"  {k:30s} = {env_kwargs[k]}")
    print(f"  {'meta_noise':30s} = {args.meta_noise}")

    probe = QuantumPrepEnv(**noiseless_kwargs)
    names = probe._gate_name_map
    virtual_actions = probe._virtual_actions
    print(f"\nAction space: {probe.action_space.n} gates"
          + (f" ({len(virtual_actions)} virtual, noise-free)" if virtual_actions else ""))

    def fmt(seq):
        return " -> ".join(names[a] for a in seq)

    def physical_count(seq):
        return sum(1 for a in seq if a not in virtual_actions)

    # 1. Minimal circuits (noiseless brute force)
    print(f"\n--- Minimal circuits (noiseless search, depth <= {args.search_depth}) ---")
    min_depth, circuits = find_minimal_circuits(probe, max_depth=args.search_depth)
    probe.close()
    if min_depth is None:
        print(f"  NO circuit reaches the target within depth {args.search_depth}.")
        return
    print(f"  Minimal depth: {min_depth} actions "
          f"({physical_count(circuits[0])} physical pulses); "
          f"{len(circuits)} circuit(s) found")
    for seq in circuits[:8]:
        print(f"    {fmt(seq)}")
    if len(circuits) > 8:
        print(f"    ... and {len(circuits) - 8} more")

    # 2. Noise ceiling across all minimal circuits
    print(f"\n--- Noise ceiling over minimal circuits ({args.num_trials} trial(s) each) ---")
    best_fid, best_seq, worst_fid = 0.0, None, 1.0
    for seq in circuits[:32]:
        fids = analyze_noise_ceiling(env_kwargs, seq, args.num_trials)
        if fids.mean() > best_fid:
            best_fid, best_seq = fids.mean(), seq
        worst_fid = min(worst_fid, fids.mean())
    fids = analyze_noise_ceiling(env_kwargs, best_seq, args.num_trials)
    print(f"  Best minimal circuit: {fmt(best_seq)}")
    print(f"  Fidelity:  mean={fids.mean():.6f}  std={fids.std():.6f}  "
          f"min={fids.min():.6f}  max={fids.max():.6f}")
    if len(circuits) > 1:
        print(f"  Across {min(len(circuits), 32)} minimal variants: "
              f"best mean={best_fid:.6f}, worst mean={worst_fid:.6f}")
    optimal_ceiling = best_fid

    # 3. Noiseless baseline (for reference)
    print(f"\n--- Noiseless baseline ---")
    fids_clean = analyze_noise_ceiling(noiseless_kwargs, best_seq, 1)
    print(f"  Fidelity:  {fids_clean[0]:.6f}")

    # 4. Depth scan: does adding more gates help?
    print(f"\n--- Depth scan (single-gate padding after best minimal circuit) ---")
    all_actions = list(range(len(names)))
    for extra_depth in range(1, args.max_depth - min_depth + 1):
        best_pad_fid = 0.0
        best_pad_seq = None
        for action in all_actions:
            seq = list(best_seq) + [action] * extra_depth
            fids_d = analyze_noise_ceiling(env_kwargs, seq, 1)
            if fids_d[0] > best_pad_fid:
                best_pad_fid = fids_d[0]
                best_pad_seq = seq
        gate_str = fmt(best_pad_seq)
        marker = " <-- BETTER" if best_pad_fid > optimal_ceiling + 1e-6 else ""
        print(f"  Depth {len(best_pad_seq)}: best F={best_pad_fid:.6f}  ({gate_str}){marker}")

    # 5. Recommendation
    print(f"\n{'=' * 60}")
    print(f"RECOMMENDATION")
    print(f"{'=' * 60}")
    noise_ceiling = optimal_ceiling
    suggested_threshold = round(noise_ceiling - 0.05, 2)
    suggested_threshold = max(suggested_threshold, 0.5)  # floor
    print(f"  Noise ceiling ({min_depth}-action optimal): {noise_ceiling:.4f}")
    print(f"  Fidelity loss from noise:       {1.0 - noise_ceiling:.4f}")
    print(f"  Suggested completion_threshold:  {suggested_threshold:.2f}")
    if noise_ceiling < 0.95:
        print(f"  WARNING: Noise ceiling ({noise_ceiling:.4f}) is BELOW default "
              f"threshold (0.95).")
        print(f"  The agent will NEVER receive the +5.0 completion bonus with "
              f"the default threshold.")
        print(f"  You MUST lower completion_threshold for this noise regime.")
    else:
        print(f"  Default threshold (0.95) is reachable under this noise level.")


if __name__ == "__main__":
    main()
