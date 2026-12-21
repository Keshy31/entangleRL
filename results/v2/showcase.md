# line4 named-target showcase

Policy `models/v2/l4_sg1_fp32/final.pt` on a 4-qubit line. Exact min-CX from the oracle. Fidelity is the exact Pauli-twirl value under 1% CX / 0.1% 1q depolarizing (`src/stabilizer/noise.py`).

| Target | Success | CX | Oracle | Gap | F (1% CX) |
|---|---|---|---|---|---|
| GHZ₄ | yes | 3 | 3 | 0 | 0.9729 |
| Device graph (path cluster) | yes | 3 | 3 | 0 | 0.9700 |
| Star graph | yes | 3 | 3 | 0 | 0.9700 |
| Ring graph (compiled onto a line) | yes | 4 | 4 | 0 | 0.9604 |
| Two disjoint Φ⁺ (`product_bells`) | yes | 2 | 2 | 0 | 0.9828 |
| [[4,2,2]] \|10⟩_L (`code_422_10`) | yes | 3 | 3 | 0 | 0.9723 |

`code_422_10` is X₀X₁|GHZ⟩ (sign flips on two Z-checks). Logical |00⟩ of [[4,2,2]] with the usual Z_L *is* GHZ₄, so it is not listed twice.

Every circuit re-simulated from |0⟩ onto the named target. JSON: `results/v2/l4_sg1_fp32_showcase.json`.
