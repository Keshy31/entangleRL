# EntangleRL: Reinforcement Learning for Quantum Circuit Synthesis

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/Keshy31/entangleRL/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshy31/entangleRL/actions/workflows/ci.yml)

Two tracks, one repo — plus a plain-English learning companion:

- **Learn & Explore:** plain-English guides ([What We Built](docs/learn/01-glossary-what-we-built.md), [Next Directions](docs/learn/02-future-directions-explained.md)) and an offline interactive **Glass-Box Playground** (`docs/playground.html`, rebuilt via `python -m src.stabilizer.inspector`) where you can step through the AI's gate probabilities and Critic predictions, disentangle quantum states by hand, and drag a live coupler-noise slider.
- **v2 (the compiler):** a GPU-batched PPO agent that prepares *held-out* n-qubit stabilizer states on a real coupling map. Across `line4`, `full5`, `t5`, and `line5`, greedy rollouts match the exact min-CX oracle on **100%** of held-out test states (`max_gap_cx = 0`) and use far fewer CXs than Qiskit's Clifford synthesis + routing.
- **v1 (the testbed):** a 2-qubit Bell-state Gymnasium env used to isolate reward-design failure modes (lazy-agent trap, threshold-as-depth-regularizer, MGR-blind gate splitting). Every v1 target is brute-forced in milliseconds (`results/bell_baselines.md`); those runs measure the *optimizer*, not compiler quality.

## v2 results (held-out, greedy RL vs exact min-CX oracle)

Every policy is trained on a 90% hash partition of state space and evaluated on uniformly random states from the held-out 10%. Exact min-CX is known for every state up to n=5 (`src/stabilizer/oracle.py`).

| Topology | State space | Held-out n | Success | Mean CX (RL) | Exact oracle | Fraction CX-optimal |
|---|---:|---:|---:|---:|---:|---:|
| `line4` (`l4_sg1_fp32/final.pt`) | 36,720 | 1,000 | **100%** | **3.201** | 3.201 | **100.0%** |
| `full5` (`full5/final.pt`) | 2,423,520 | 1,024 | **100%** | **3.539** | 3.539 | **100.0%** |
| `t5` (`t5_sg1_amp/final.pt`) | 2,423,520 | 1,024 | **100%** | **4.560** | 4.560 | **100.0%** |
| `line5` (`line5/final.pt`) | 2,423,520 | 1,024 | **100%** | **5.249** | 5.249 | **100.0%** |

### line4 bake-off vs Qiskit & unlearned search (1,000 held-out)

| Method | Success | Mean CX | Fraction CX-optimal | Notes |
|---|---|---|---|---|
| Exact min-CX oracle | — | 3.20 | — | Exhaustive BFS, 0-cost single-qubit Cliffords |
| **RL greedy** | **100%** | **3.20** | **100%** | ~2 ms/target; every circuit re-simulated onto its target |
| Beam-64 (same heuristic, no learning) | 100% | 3.29 | 91% | Isolates what PPO adds beyond the shaping potential |
| Qiskit synth + opt=3, qubit labels restored | 100% | 8.45 | 18% | Best of several methods × layouts × seeds |
| Qiskit, output permutation allowed | 100% | 4.79 | — | Easier task than the agent's; RL still fewer CX on 55% of states |

Checkpoint: `models/v2/l4_sg1_fp32/final.pt`. Full JSON: `results/v2/l4_sg1_fp32_benchmark.json`. Named targets on `line4` and `t5` (GHZ, path/star/ring graph states, two disjoint Bells, `[[4,2,2]] |10⟩_L`, and the 5-qubit code `|0⟩_L`) are all CX-optimal (`results/v2/showcase.md`, `results/v2/t5_showcase.md`).

## Quick start (v2)

v2 does **not** use PufferLib (numpy 2 + Qiskit 2). Use a separate venv:

```bash
git clone https://github.com/Keshy31/entangleRL.git
cd entangleRL
python3 -m venv .venv-v2 && source .venv-v2/bin/activate
pip install -r requirements-v2.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .

python -m pytest src/tests/test_stabilizer.py src/tests/test_stabilizer_pipeline.py src/tests/test_inspector.py -q

# Rebuild the offline interactive Glass-Box Playground (docs/playground.html)
python -m src.stabilizer.inspector --out docs/playground.html --device cpu

# CPU smoke (CI does this). Real training wants CUDA.
python -m src.stabilizer.train --preset line4 --name smoke --device cpu \
    --total_steps 65536 --num_envs 256 --horizon 16 --pool_size 4096

# Evaluate / compare a trained checkpoint
python -m src.stabilizer.evaluate --checkpoint models/v2/l4_sg1_fp32/final.pt --device cpu
python -m src.stabilizer.benchmark --checkpoint models/v2/l4_sg1_fp32/final.pt --device cpu
```

On a rented GPU, run `scripts/gpu_jobs.sh` (throughput bench → oracles → line5/t5/full5 → Qiskit bake-off). Do not spend rental time on v1 Bell retrains.

## Quick start (v1 testbed)

PufferLib 3.0 needs numpy 1.x. Use a **different** venv (`requirements.txt`). Training's default vectorized backend uses `fork()`, so on Windows use WSL, or `--backend Serial --device cpu`.

```bash
python3 -m venv .entangleRL-env && source .entangleRL-env/bin/activate
pip install -r requirements.txt && pip install -e .

pytest src/tests/test_environment.py src/tests/test_noise_channel.py \
       src/tests/test_seeding.py src/tests/test_minimal_circuits.py

python -m src.training.train --experiment noiseless_mgr
python -m src.tools.noise_analysis
python -m src.tools.bell_baselines
python -m src.tools.evaluate --checkpoint models/ibm_native/final.pt
```

Full v1 flags, WSL notes, and the Moving-Goalpost Reward write-up are in [EXPERIMENTS.md](EXPERIMENTS.md) and below.

## What v2 is doing

Stabilizer states are the states a Clifford circuit can reach from |0…0>. There are 60 of them on 2 qubits, 1,080 on 3, 36,720 on 4, 2.4 million on 5. The agent sees the canonical tableau of the current state (plus entanglement-cut features, and optionally a device calibration) and applies native Clifford generators under the device's coupling map. An episode succeeds when the state is |0…0>; reversing and inverting the gates is a preparation circuit with the same CX count.

The reward is gate cost plus *potential-based shaping* (Ng et al. 1999) whose potential is an admissible lower bound on remaining CX count, from tree-cut and single-qubit entanglement entropies. Unlike v1's Moving-Goalpost Reward, this shaping does not leave improving-but-wasteful gates unpriced.

Training, environment, and PPO updates all stay on the GPU (CUDA graphs, thousands of parallel tableaux). A 3.6K-parameter v1 MLP cannot saturate a GPU; this one can.

## Project structure

```
entangleRL/
├── src/stabilizer/          # v2: GPU tableau env, PPO, oracle, Qiskit/beam baselines
├── src/environment/         # v1: QuTiP Gymnasium Bell env
├── src/training/            # v1: PufferLib PPO presets
├── src/tools/               # v1 evaluate / noise_analysis / seed_sweep / bell_baselines
├── src/tests/
├── scripts/gpu_jobs.sh      # ordered jobs for a rented GPU
├── results/                 # committed numbers (Bell baselines, v2 bake-off, seed sweeps)
├── models/                  # final.pt + config.json for documented runs
├── docs/blog-v2-compiler.md # what is (and isn't) the quantum claim
├── requirements-v2.txt
├── requirements.txt         # v1 (PufferLib / numpy 1.x)
└── README.md
```

## Renting a GPU

The line4 result was trained at ~1e5 steps/s on a 12 GB laptop GPU (WSL; native Windows Python has no CUDA). Three concurrent n=5 jobs already fill that card. **Rent when you want sequential leftover jobs or n=6–7, not a fourth process on 12 GB.** Order:

1. Finish local `t5` / `line5` / `full5` (do not overlap them on 12 GB)
2. `python -m src.stabilizer.benchmark --checkpoint models/v2/<run>/final.pt`
3. `--preset full5_noise` / `h7_noise` -- calibration in the observation (not `t5_noise`: a tree has no coupler detour). Ground truth: `results/v2/noise_compile.md`
4. Only if n=5 is near-optimal: `h7` / `line6` (Qiskit is then the baseline; no exact table)

See `scripts/gpu_jobs.sh`. A 24 GB card is plenty; n=8 with 16k envs is the first setting that might want more. Do not spend rental time on v1 Bell retrains.

## Related work

- **Clifford / stabilizer synthesis.** Aaronson & Gottesman 2004 (tableau). Bravyi–Maslov and Qiskit's `synth_clifford_greedy` / `synth_clifford_ag` / `synth_stabilizer_layers` / `synth_stabilizer_depth_lnn` are the production baselines we compare against, after routing onto a coupling map.
- **RL for compiling.** Moro, Cirillo & Prati, *Quantum compiling by deep reinforcement learning* (NJP 2021); Fösel, Niu, Marquardt & Li, *Quantum circuit optimization with deep reinforcement learning* (2021). IBM has shipped RL-based synthesis/transpiling in the Qiskit AI stack (2024). Those systems target general circuits or pulse-level control. This repo's bet is narrower: *exact* stabilizer preparation on a device graph, with a ground-truth CX table for n≤5, so "did we beat the compiler?" is a number rather than a vibe.
- **v1's contribution** is not a new compiler. It is a small, fully-solved environment in which reward bugs are measurable (see EXPERIMENTS.md Runs 2, 7, 8).

## v1 testbed (Bell states)

Honest scope: the 4 Bell states on 2 qubits are a lookup table. Exhaustive search finds the textbook circuits in 32 ms and the IBM-native ones in ~1 s. RL matches those pulse counts; it does not beat a transpiler. What v1 *did* produce:

| Run | Result |
|---|---|
| 1 | Muon on a 3.6K-param net: zero learning |
| 2 | Absolute fidelity reward: Identity 99.5% (lazy-agent trap; F=0.5 plateau) |
| 3 | Moving-Goalpost + inverse masking: H→CNOT in 2 gates, F=1 |
| 4–5 | Same circuit under fixed and domain-randomized noise, on the analytic ceiling |
| 6 | One policy, all 4 Bell states, minimal depths 2/3/3/4 |
| 7 vs 7b | Threshold 0.80 → alphabet-minimal Ψ (2/3/5/6 on 4/4 seeds); **0.875** (not 0.85) restores 2/3/3/4 on 4/4 |
| 8–8d | IBM {SX, virtual Rz, CX}: 2 physical pulses for Φ± (ties, does not beat, a transpiled H→CNOT) |

10-seed sweep of the noiseless MGR config: 10/10 converge to depth 2, median 18k steps (`results/seed_sweeps/noiseless_mgr.md`). Threshold 0.80 → depths 2/3/5/6 on 4/4 seeds; 0.85 is mixed; **0.875 → 2/3/3/4 on 4/4** (`results/seed_sweeps/`).

### v1 environment

| Property | Value |
|---|---|
| Observation | 17 floats (Paulis + correlators + F + step); 32 with target Paulis |
| Actions | textbook 9 or IBM 19 (Rz virtual: skip noise) |
| Reward | MGR: new fidelity records only, −0.01 otherwise, +5.0 at threshold |
| Masking | Inverse of the previous gate (SX has no in-set inverse, repeats legal) |

Why MGR: |00⟩ has F=0.5 with \|Φ+⟩, and the optimal first gate *drops* F to 0.25. An absolute reward makes doing nothing the optimum. Details in [EXPERIMENTS.md](EXPERIMENTS.md) and the [guidebook](docs/Guidebook%20for%20Reinforcement%20Learning%20in%20Quantum%20State%20Preparation.md).

```bash
python -m src.training.train --experiment noiseless_mgr
python -m src.training.train --experiment ibm_multi_bell_meta_noise
python -m src.tools.seed_sweep --experiment noiseless_mgr --num_seeds 10
```

## Research roadmap

**Phase 1–3** (complete): v1 architecture, multi-Bell, IBM native 2-qubit track.

**Phase 4** (in progress): v2 stabilizer compiler. line4 exact-optimal (done). n=5 training locally. Noise-aware *search* detours a hot coupler (unit-tested); a trained calibration-conditioned policy is the next GPU job. Plan: [EXPERIMENTS.md](EXPERIMENTS.md) Phase 4. Note: [docs/blog-v2-compiler.md](docs/blog-v2-compiler.md).

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgments

QuTiP, PufferLib, Stim, Qiskit, and the Aaronson–Gottesman tableau.
