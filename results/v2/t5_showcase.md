# IBM T5 named-target showcase

Policy `models/v2/t5_sg1_amp/step_104857600.pt` (104M of 150M steps) on the IBM T coupling map `(0–1–2, 1–3–4)`. Exact min-CX from the n=5 oracle. Fidelity is the exact Pauli-twirl value under 1% CX / 0.1% 1q depolarizing.

| Target | Success | CX | Oracle | Gap | F (1% CX) |
|---|---|---|---|---|---|
| GHZ₅ | yes | 4 | 4 | 0 | 0.9639 |
| Device graph (T cluster) | yes | 4 | 4 | 0 | 0.9600 |
| Star graph | yes | 4 | 4 | 0 | 0.9600 |
| Ring compiled onto a T | yes | 5 | 5 | 0 | 0.9498 |
| Path cluster | yes | 4 | 4 | 0 | 0.9600 |
| 5-qubit code \|0⟩_L | yes | 5 | 5 | 0 | 0.9470 |

The five-qubit code is a different state from GHZ₅ (different generators, one extra CX). JSON: `results/v2/t5_sg1_amp_showcase.json`.
