"""
Noise ceiling analysis for QuantumPrepEnv.

Brute-forces the minimal-depth circuit(s) that prepare the target state in
the configured gate set (noiseless search), then runs them under the
specified noise parameters and reports the achievable fidelity. Use this
before training to determine an appropriate completion_threshold.

--multi_bell mode runs the per-target analysis across all 4 Bell states:
minimal circuits per target, ordering ranks under worst-case and mean
meta-noise rates, and a Monte Carlo completion estimate at the candidate
threshold. Works for any gate set.

Usage:
    python -m src.tools.noise_analysis
    python -m src.tools.noise_analysis --gate_set ibm
    python -m src.tools.noise_analysis --amplitude_damping_rate 0.1 --dephasing_rate 0.05
    python -m src.tools.noise_analysis --multi_bell
    python -m src.tools.noise_analysis --multi_bell --gate_set ibm --threshold 0.85
"""
import argparse
import numpy as np
from src.environment.quantum_env import QuantumPrepEnv


# Meta-noise sampling extremes -- must match the U(0, max) ranges in
# QuantumPrepEnv.reset(). "Mean" is the midpoint of each range.
META_NOISE_MAX = {
    "amplitude_damping_rate": 0.2,
    "dephasing_rate": 0.1,
    "depolarizing_rate": 0.05,
    "bit_flip_rate": 0.05,
    "thermal_occupation": 0.1,
}
META_NOISE_MEAN = {k: v / 2 for k, v in META_NOISE_MAX.items()}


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


def analyze_noise_ceiling(env_kwargs, gate_sequence, num_trials=100, seed=None):
    """Run a fixed gate sequence under noise and report fidelity statistics.

    Lindblad evolution is deterministic for a given state and collapse
    operators, so a single trial suffices for fixed noise. Multiple trials
    are useful for meta_noise mode where rates are randomized per episode;
    pass seed to make those draws reproducible (trial i uses seed + i).
    """
    fidelities = []
    for i in range(num_trials):
        env = QuantumPrepEnv(
            **env_kwargs, seed=None if seed is None else seed + i)
        obs, info = env.reset()
        for action in gate_sequence:
            obs, reward, terminated, truncated, info = env.step(action)
        fidelities.append(info['fidelity'])
        env.close()

    return np.array(fidelities)


def run_multi_bell_analysis(args):
    """Per-target ceiling and gate-ordering analysis across all 4 Bell states."""
    base = {
        "gate_set": args.gate_set,
        "gate_time": args.gate_time,
        "multi_target": True,
        "completion_threshold": 1.0,  # never terminate early
    }

    print("=" * 72)
    print("MULTI-BELL NOISE CEILING ANALYSIS")
    print("=" * 72)
    print(f"\nGate set: {args.gate_set}")
    print(f"Worst-case rates: {META_NOISE_MAX}")
    print(f"Mean meta rates:  {META_NOISE_MEAN}")
    print(f"gate_time={args.gate_time}  threshold={args.threshold}  "
          f"mc_trials={args.mc_trials}  seed={args.seed}")

    summary = []
    for idx, name in enumerate(QuantumPrepEnv.TARGET_NAMES):
        print(f"\n{'-' * 72}")
        print(f"Target {idx}: {name}")
        probe = QuantumPrepEnv(**base, fixed_target_index=idx)
        probe.reset()
        gate_names = probe._gate_name_map
        depth, circuits = find_minimal_circuits(probe, max_depth=args.search_depth)
        probe.close()
        if depth is None:
            print(f"  NO circuit reaches {name} within depth {args.search_depth}.")
            continue

        def fmt(seq):
            return " -> ".join(gate_names[a] for a in seq)

        ranked_pool = circuits[:64]
        capped = " (ranking first 64)" if len(circuits) > 64 else ""
        print(f"  Minimal depth: {depth} gates | noiseless-optimal orderings: "
              f"{len(circuits)}{capped}")

        def rank(rates):
            kwargs = {**base, "fixed_target_index": idx, **rates}
            scored = [(analyze_noise_ceiling(kwargs, seq, 1)[0], seq)
                      for seq in ranked_pool]
            scored.sort(key=lambda t: -t[0])
            return scored

        worst = rank(META_NOISE_MAX)
        mean = rank(META_NOISE_MEAN)
        wc_best_f, wc_best_seq = worst[0]
        wc_worst_f, wc_worst_seq = worst[-1]
        mn_best_f, _ = mean[0]
        mn_worst_f, _ = mean[-1]

        print(f"  Worst-case noise: best  F={wc_best_f:.4f}  {fmt(wc_best_seq)}")
        print(f"                    worst F={wc_worst_f:.4f}  {fmt(wc_worst_seq)}")
        print(f"                    ordering spread = {wc_best_f - wc_worst_f:.4f}")
        print(f"  Mean meta noise:  best  F={mn_best_f:.4f}  worst F={mn_worst_f:.4f}")

        # Monte Carlo under sampled meta-noise (best worst-case ordering)
        mc_kwargs = {**base, "fixed_target_index": idx, "meta_noise": True}
        f_ends = analyze_noise_ceiling(mc_kwargs, wc_best_seq, args.mc_trials,
                                       seed=args.seed)
        comp = float((f_ends > args.threshold).mean())
        print(f"  Meta-noise MC ({args.mc_trials} eps, worst-case-best ordering): "
              f"completion@{args.threshold:.2f} = {comp * 100:.1f}%  "
              f"F_end mean={f_ends.mean():.4f}  min={f_ends.min():.4f}")

        margin = wc_best_f - args.threshold
        verdict = "CLEARS" if margin > 0.02 else ("MARGINAL" if margin > 0 else "BELOW")
        print(f"  Threshold {args.threshold:.2f} vs worst-case ceiling {wc_best_f:.4f}: "
              f"{verdict} (margin {margin:+.4f})")

        summary.append((name, depth, len(circuits), wc_best_f, wc_worst_f,
                        mn_best_f, comp, margin))

    print(f"\n{'=' * 72}")
    print("SUMMARY")
    print(f"{'=' * 72}")
    print(f"  {'target':<10} {'depth':>5} {'#opt':>5} {'wc best':>8} {'wc worst':>9} "
          f"{'mean best':>10} {'MC comp':>8} {'margin':>8}")
    for name, depth, n, wcb, wcw, mnb, comp, margin in summary:
        print(f"  {name:<10} {depth:>5} {n:>5} {wcb:>8.4f} {wcw:>9.4f} "
              f"{mnb:>10.4f} {comp * 100:>7.1f}% {margin:>+8.4f}")

    floor = min(s[3] for s in summary)
    print(f"\n  Worst-case ceiling floor across targets: {floor:.4f}")
    if floor - args.threshold > 0.02:
        print(f"  Threshold {args.threshold:.2f} clears every target's worst-case "
              f"ceiling with margin. Proceed.")
    else:
        fallback = max(round(floor - 0.05, 2), 0.5)
        print(f"  WARNING: threshold {args.threshold:.2f} does NOT clear the "
              f"worst-case ceiling floor with margin.")
        print(f"  Suggested fallback completion_threshold: {fallback:.2f}")


def run_single_target_analysis(args):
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
    parser.add_argument("--multi_bell", action="store_true",
                        help="Per-target ceiling analysis across all 4 Bell states")
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="Completion threshold to validate (--multi_bell mode)")
    parser.add_argument("--mc_trials", type=int, default=200,
                        help="Meta-noise Monte Carlo episodes per target (--multi_bell mode)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for the meta-noise Monte Carlo (--multi_bell mode)")
    args = parser.parse_args()

    if args.multi_bell:
        run_multi_bell_analysis(args)
    else:
        run_single_target_analysis(args)


if __name__ == "__main__":
    main()
