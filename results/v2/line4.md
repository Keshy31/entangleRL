# line4 held-out bake-off

Generated from `results/v2/l4_sg1_fp32_benchmark.json`
(`python -m src.stabilizer.benchmark --checkpoint models/v2/l4_sg1_fp32/final.pt`).

4-qubit line, 1000 uniformly random held-out stabilizer states (modulus-10 partition). Exact min-CX oracle available for every state. Qiskit comparison on the first 300: best of `synth_stabilizer_layers`, `synth_clifford_greedy`, `synth_clifford_ag` (plus LNN depth synth on lines), identity and SABRE layouts, several transpiler seeds. `cx_exact` restores qubit labels with an optimal SWAP sequence so the task matches the RL agent.

| Method | n | Success | Mean CX | vs oracle | Notes |
|---|---|---|---|---|---|
| Exact min-CX | 1000 | — | 3.201 | — | max 5 CX |
| RL greedy | 1000 | 100% | 3.201 | 100% optimal, gap 0 | 2.1 ms/target; 0 verify failures |
| RL best-of-16 | 1000 | 100% | 3.201 | 100% optimal | |
| Beam width 64 | 1000 | 100% | 3.292 | 90.9% optimal, mean gap 0.09 | same potential as the reward, no learning |
| Qiskit, labels restored | 300 | 100% | 8.447 | 17.7% optimal, mean gap 5.23 | ~1.4 s/target CPU |
| Qiskit, permutation allowed | 300 | 100% | 4.787 | — | strictly easier than the agent |

RL greedy vs Qiskit exact labels on those 300: fewer CX on 82.3%, equal on 17.7%, more on 0%. vs permutation-allowed Qiskit: fewer on 55.0%, equal 28.7%, more 16.3% (mean −1.57 CX).
