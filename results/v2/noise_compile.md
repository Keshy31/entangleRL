# Noise-aware compile (exact, n=3)

`python -m src.stabilizer.noise_compile --topology full3 --target bell01`

Φ⁺ on qubits 0–1, all-to-all coupling. Coupler (0,1) at 20% two-qubit depolarizing; the other two edges at 0.1%. Exact min-cost on the oracle graph; fidelity is the Pauli-twirl DP, not a sample.

| Objective | CX | F | ESP | Verified |
|---|---|---|---|---|
| Min-CX (oracle) | 1 | 0.8400 | 0.8000 | yes |
| Min-infidelity (−log(1−e)) | **3** | **0.9973** | 0.9970 | yes |

The 3-CX circuit is CNOT(0→1) via qubit 2. Min-CX and min-infidelity are different compilers. A trained policy that *reads* a sampled calibration is still a GPU job (`--preset full5_noise` / `h7_noise`; t5 is a tree and has no coupler detour). JSON: `results/v2/noise_compile_full3_bell01.json`.
