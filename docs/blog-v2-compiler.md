# A compiler, not a lookup table

EntangleRL started as a 2-qubit Bell-state Gym environment. That is a solved problem: exhaustive search finds every textbook circuit in 32 milliseconds, and a 4-target policy can be a lookup table. The useful residue of that work is reward design — the lazy-agent trap, Moving-Goalpost Reward, and the completion threshold acting as a depth regularizer. Across four seeds, threshold 0.80 yields alphabet-minimal Ψ circuits (depths 2/3/5/6); 0.85 is mixed; **0.875 restores depth-minimal 2/3/3/4 on 4/4 seeds** (`results/seed_sweeps/`). The single-seed Run 7b claim that 0.85 was enough does not replicate.

The claim that needs a GPU is different: **prepare a held-out n-qubit stabilizer state on a real coupling map, and say exactly how many CNOTs you wasted.**

## Why stabilizer states

There are `|Stab_n| = 2^n ∏_k (2^k + 1)` of them: 60, 1,080, 36,720, 2,423,520 for n = 2…5. A 90/10 train/held-out split on n = 4 is 33,048 training states. Memorizing four Bell circuits cannot explain 1000/1000 CX-optimal rollouts on the held-out tenth.

The environment is an Aaronson–Gottesman tableau in PyTorch. An episode disentangles a random stabilizer state to |0…0⟩ using {H, S, S†, X, Z} and device-native CX. Reverse and invert the gates: that is a preparation circuit with the same CX count. The observation is the canonical RREF plus tree-cut and single-qubit entanglement entropies. The reward is gate cost plus potential-based shaping (Ng, Harada, Russell 1999) whose potential is an *admissible* CX lower bound, so shaping telescopes and does not pay the policy to idle.

Training, rollouts, and PPO updates stay on the GPU (CUDA graphs, 8192 parallel tableaux, ~1e5 steps/s on a 12 GB laptop GPU when it is not sharing the card).

## The line4 result

4-qubit line, 36,720 stabilizer states, policy `models/v2/l4_sg1_fp32/final.pt`, 1000 uniformly random held-out targets:

| Method | Success | Mean CX | Fraction CX-optimal |
|---|---|---|---|
| Exact min-CX oracle (BFS) | — | 3.20 | — |
| **RL greedy** | **100%** | **3.20** | **100%** |
| Beam-64, same heuristic, no learning | 100% | 3.29 | 91% |
| Qiskit synth+route, labels restored | 100% | 8.45 | 18% |

Every RL circuit re-simulates from |0⟩ onto its target. Qiskit is given several synthesis methods, SABRE vs identity layout, and several transpiler seeds; `cx_exact` adds an optimal SWAP sequence so the comparison is the same task (fixed qubit labels). The policy also beats its own unlearned search. That is PPO adding something the shaping potential does not already contain.

Named targets on the same weights — GHZ₄, path/star/ring graph states, two disjoint Bell pairs, and [[4,2,2]] |10⟩_L — are CX-optimal (3 / 3 / 3 / 4 / 2 / 3). A ring compiled onto a line costs 4 CX, matching the oracle. Logical |00⟩ of [[4,2,2]] with the usual Z_L *is* GHZ₄; the catalog uses |10⟩_L so the QEC row is a different state.

## n = 5, finished

n = 5 still has an exact oracle (2.4M states). All three 5-qubit topologies (`t5`, `full5`, `line5`) completed 150M steps and hit **100.0% held-out CX-optimality** on 1,024 held-out states (`max_gap_cx = 0`):

- IBM T (`t5_sg1_amp/final.pt`): **1024/1024 success, 1024/1024 CX-optimal** (mean 4.560 CX). On 32 held-out states vs Qiskit: RL 4.38 CX (32/32 oracle-optimal) vs 13.0 with labels restored (`results/v2/t5.md`).
- All-to-all (`full5/final.pt`): **1024/1024 success, 1024/1024 CX-optimal** (mean 3.539 CX).
- 5-qubit line (`line5/final.pt`): **1024/1024 success, 1024/1024 CX-optimal** (mean 5.249 CX).

## Noise-aware compilation, without waiting for a trained policy

Min-CX and min-infidelity are different objectives. On 3 qubits all-to-all, Φ⁺ on qubits 0–1 is 1 CX. Put 20% depolarizing on that coupler and 0.1% on the others, and the *exact* min-infidelity compiler on the oracle graph takes the 3-CX mediator path: F = 0.840 vs **0.997** (`results/v2/noise_compile.md`). Beam search under the same costs finds the same detour.

A policy that *sees* a sampled calibration (`--preset full5_noise` / `h7_noise`, not tree-shaped `t5_noise`) is the remaining GPU experiment.

## What this is not

It is not a general-circuit compiler, a pulse optimizer, or a demonstration that RL “beats IBM.” IBM’s H→CNOT is already 2 physical pulses once Rz is virtual; v1 ties that count and should not claim otherwise. It is a ground-truth CX table plus a GPU-trainable agent on a state space that cannot collapse to four memorized circuits.

Reproduce: `results/v2/line4.md`, `scripts/gpu_jobs.sh`, [EXPERIMENTS.md](../EXPERIMENTS.md) Phase 4.
