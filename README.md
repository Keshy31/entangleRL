# EntangleRL: Reinforcement Learning for Quantum State Preparation

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/Keshy31/entangleRL/actions/workflows/ci.yml/badge.svg)](https://github.com/Keshy31/entangleRL/actions/workflows/ci.yml)

An RL agent discovers optimal quantum circuits from scratch -- no hardcoded solutions, no domain-specific heuristics. Starting from random exploration, PPO + a custom Moving-Goalpost Reward learns the **optimal 2-gate Bell state circuit** (H then CNOT) in under 40K timesteps, robust across noiseless, fixed-noise, and domain-randomized noise conditions. The same architecture, with unchanged hyperparameters, scales to a **conditional compiler for all 4 Bell states** and to **IBM's native hardware gate set** {SX, Rz(θ), CX} -- where it compiles minimal-physical-depth, noise-ceiling-saturating circuits and even discovers decompositions cheaper than the textbook ones.

## Project Overview

This project uses PPO (Proximal Policy Optimization) via PufferLib 3.0 to train an agent that prepares quantum states by applying sequences of quantum gates. Starting from |00>, the agent learns to reach the Bell state with high fidelity.

### Key Features

- **No Quantum Hardware Required** -- pure software simulation using QuTiP
- **GPU Accelerated** -- vectorized training with PufferLib on CUDA
- **Rich Observations** -- 17-dim observation (single-qubit Paulis, two-qubit correlators, fidelity, step progress); 32-dim in multi-target mode (adds the target state's Paulis)
- **Moving-Goalpost Reward** -- rewards only new fidelity records per episode, preventing lazy-agent traps in non-monotonic quantum landscapes
- **Inverse-Aware Action Masking** -- masks exactly the action that would undo the previous gate (auto-detected up to global phase), forcing exploration without forbidding useful repeats like SX·SX = X
- **Hardware-Native Gate Sets** -- textbook {H, X, Z, CNOT} or IBM Eagle/Heron {SX, Rz(kπ/4), CX} with zero-cost virtual Rz (frame changes skip noise, as on real devices)
- **Multi-Target Conditional Policies** -- a single policy prepares any of the 4 Bell states, conditioned on the target encoded in the observation
- **Modular Design** -- extend with more qubits, gates, or noise models

## Prerequisites

### Why Linux / WSL?

PufferLib's default vectorized training backend uses Python's `multiprocessing` with the `fork` start method, which is only available on Linux and macOS. **Windows does not support `fork()`**, so the default backend fails on native Windows. Two options:

- **Recommended**: run everything inside WSL (Windows Subsystem for Linux) with the default `Multiprocessing` backend -- fastest.
- **Native Windows / CI**: pass `--backend Serial` (all envs in-process, no `fork()`); add `--device cpu` on machines without CUDA. Slower, but everything works.

### Windows Setup (WSL)

If you're on Windows, install WSL first -- this gives you a full Linux environment inside Windows:

```powershell
# Run in PowerShell (as Administrator)
wsl --install           # installs Ubuntu by default
# Restart your PC when prompted, then open the "Ubuntu" app to finish setup
```

Once inside WSL (the Ubuntu terminal), install Python and venv support:

```bash
sudo apt update && sudo apt install -y python3 python3-pip python3-venv git
```

> **Tip**: Your Windows files are accessible at `/mnt/c/Users/<YourName>/` inside WSL, but for best performance clone the repo into the native Linux filesystem (e.g. `~/projects/`).

### Linux / macOS

No extra setup needed -- just make sure you have Python 3.12+ and `pip` installed.

## Quick Start

All commands below should be run in a **Linux terminal** (native Linux, macOS, or WSL on Windows).

```bash
# Clone the repo
git clone https://github.com/yourusername/entangleRL.git
cd entangleRL

# Create and activate a virtual environment
python3 -m venv .entangleRL-env
source .entangleRL-env/bin/activate   # always activate before working on the project

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Run the test suite (or the same checks as a script: python -m src.tests.test_environment)
pytest src/tests/test_environment.py src/tests/test_noise_channel.py \
       src/tests/test_seeding.py src/tests/test_minimal_circuits.py

# Train the agent (default: noiseless MGR)
python -m src.training.train --experiment noiseless_mgr

# Or run a specific experiment preset
python -m src.training.train --experiment fixed_noise             # NISQ noise
python -m src.training.train --experiment meta_noise              # domain randomization
python -m src.training.train --experiment multi_bell              # all 4 Bell states
python -m src.training.train --experiment multi_bell_meta_noise   # both at once
python -m src.training.train --experiment ibm_native              # IBM gate set
python -m src.training.train --experiment ibm_multi_bell_meta_noise  # IBM capstone

# Analyze the noise ceiling before a noisy experiment
python -m src.tools.noise_analysis
python -m src.tools.noise_analysis --gate_set ibm   # brute-forces minimal native circuits
python -m src.tools.noise_analysis --multi_bell --threshold 0.85   # per-target ceilings + threshold check

# Roll out a trained checkpoint (greedy circuit, per-step stats, optional JSON dump)
python -m src.tools.evaluate --checkpoint models/ibm_native/final.pt

# Train an experiment across N seeds and aggregate statistics (results/seed_sweeps/)
python -m src.tools.seed_sweep --experiment noiseless_mgr --num_seeds 10

# Rank all checkpoints of a run and write best.pt (worst-target-first ranking)
python -m src.tools.select_checkpoint --model_dir models/multi_bell_meta_noise

# Visualize a trained policy (requires a display -- see note below)
python -m src.visualization.engine
```

> **Virtual environment reminder**: Every time you open a new terminal, re-activate the venv before running any project commands:
> ```bash
> cd entangleRL
> source .entangleRL-env/bin/activate
> ```

> **WSL display note**: The Pygame visualization requires a graphical display. If you're in WSL, you need either WSLg (Windows 11, enabled by default) or an X server like VcXsrv on Windows 10. TensorBoard and headless training work without any display.

## Project Structure

```
entangleRL/
├── docs/                           # Whitepaper and guidebook
├── src/
│   ├── environment/
│   │   └── quantum_env.py          # QuantumPrepEnv (Gymnasium)
│   ├── training/
│   │   └── train.py                # Configurable experiment runner (PPO via PufferLib)
│   ├── tools/
│   │   ├── noise_analysis.py       # Minimal-circuit search + noise ceiling analysis
│   │   ├── evaluate.py             # Checkpoint rollouts (circuits, stats, JSON dumps)
│   │   ├── seed_sweep.py           # Multi-seed training + aggregated statistics
│   │   ├── select_checkpoint.py    # Rank checkpoints, write best.pt
│   │   └── policy_eval.py          # Shared greedy-eval helpers
│   ├── visualization/
│   │   └── engine.py               # Pygame inference + Bloch sphere rendering
│   └── tests/
│       ├── test_environment.py     # Environment checks (pytest or script mode)
│       ├── test_noise_channel.py   # Propagator==mesolve + 0.9834 ceiling regression
│       ├── test_seeding.py         # Per-env RNG determinism/isolation
│       ├── test_minimal_circuits.py# Golden minimal-depth values (2/3/3/4, IBM 3)
│       ├── test_emulation.py       # PufferLib emulation smoke test
│       ├── test_vectorization.py   # Vector env backend tests
│       └── test_pufferl.py         # PufferLib API demos
├── models/                         # Checkpoints (final/best + config committed)
├── results/                        # Committed sweep + checkpoint-selection summaries
├── logs/                           # TensorBoard training logs (local only)
├── .github/workflows/ci.yml       # CI: env tests + CPU Serial smoke train
├── video/                          # Manim explainer scenes (in progress)
├── EXPERIMENTS.md                  # Detailed experiment log and roadmap
├── requirements.txt
├── setup.py
└── README.md
```

## How It Works

1. **Quantum Simulation**: QuTiP simulates 2-qubit density matrices and gate operations; per-step noise is a precomputed Lindblad channel `exp(L*t)` applied as one matrix product (exact, ~9x faster than the per-step ODE integration it replaced)
2. **RL Environment**: `QuantumPrepEnv` wraps QuTiP in a Gymnasium interface with a 17-dim observation (6 single-qubit Paulis + 9 two-qubit correlators + fidelity + step progress; 32-dim with target Paulis in multi-target mode) and a discrete gate action per member of the configured gate set (9 textbook / 19 IBM)
3. **PPO Training**: PufferLib vectorizes 32 parallel environments and trains with PPO (MLP policy, `hidden_size=128`)
4. **Visualization**: Pygame renders Bloch spheres, gate probability bars, and a fidelity meter

## Environment Details

| Property | Value |
|---|---|
| Observation | 17 floats: `<X0>,<Y0>,<Z0>,<X1>,<Y1>,<Z1>`, `<XX>,...,<ZZ>`, fidelity, step/max (+15 target Paulis in multi-target mode) |
| Actions (`gate_set="textbook"`) | 9 discrete: H, X, Z per qubit, CNOT both directions, Identity |
| Actions (`gate_set="ibm"`) | 19 discrete: SX per qubit, Rz(kπ/4) x7 angles per qubit (virtual: zero duration, no noise), CX both directions, Identity |
| Reward | Moving-Goalpost: `max(0, F_t - F_max)` for new records, `-0.01` otherwise, +5.0 bonus at F > threshold |
| Action Masking | The in-set inverse of the previous gate is blocked (auto-detected up to global phase; the previous action itself for self-inverse gates) |
| Termination | Fidelity > `completion_threshold` (default 0.95) or 50 steps reached |
| Target state | Bell state \|Φ+⟩ by default; any of the 4 Bell states per episode with `multi_target=True` |

## Training Configuration

| Hyperparameter | Value | Rationale |
|---|---|---|
| Optimizer | Adam | PufferLib 3.0 defaults to Muon, which fails on tiny (3.6K param) networks |
| Learning rate | 3e-4 | Standard for Adam PPO |
| Entropy coefficient | 0.05 (constant) | High floor prevents premature collapse in deceptive landscapes |
| Discount (gamma) | 0.95 | Short horizon suits the max-50-step episodes |
| Update epochs | 8 | Deeper optimization per batch to exploit rare high-reward discoveries |
| LR annealing | Disabled | Short runs don't benefit from cosine decay |

## Reward Design: Why Moving-Goalpost?

The initial state |00> has intrinsic fidelity 0.5 with the Bell state target. A naive absolute reward (`F^2 - penalty`) creates a **lazy-agent trap**: the agent learns that doing nothing yields reward 0.24/step, while the optimal first gate (Hadamard) *drops* fidelity to 0.25 before the entangling CNOT gate raises it to 1.0.

The Moving-Goalpost Reward (MGR) solves this by only rewarding new fidelity records within each episode. The fidelity dip to 0.25 yields zero reward (not positive or deeply negative), while the jump from 0.5 to 1.0 produces a large positive signal. Combined with dynamic action masking (preventing gate self-cancellation), this drives the agent to discover the non-obvious H→CNOT sequence.

See the [research analysis](docs/Guidebook%20for%20Reinforcement%20Learning%20in%20Quantum%20State%20Preparation.md) for the full mathematical treatment.

## Training Results

### Phase 1: Architecture Validation (complete)

| Run | Key Change | Fidelity | Outcome |
|-----|-----------|----------|---------|
| 1. Muon baseline | Default optimizer | 0.267 | No learning (Muon fails on 3.6K params) |
| 2. Adam + absolute reward | Fixed optimizer | 0.500 | Lazy agent (Identity 99.5%) |
| **3. MGR + masking** | **Moving-Goalpost reward** | **1.000** | **Optimal circuit in 2 steps** |
| 4. Fixed noise | NISQ-realistic noise | 0.983 | Same circuit, matches noise ceiling |
| 5. Meta-noise | Domain randomization | 0.918-1.0* | Robust across all noise regimes |

\*Range reflects noise variation across episodes. The agent discovers the same H→CNOT circuit regardless of noise.

### Phase 2: Multi-Target Generalization (complete)

| Run | Setup | Outcome |
|-----|-------|---------|
| 6. Multi-Bell | 4 Bell targets, noiseless | One compositional policy, all 4 circuits at minimal depth (2/3/3/4), F=1.000 |
| 7. Multi-Bell + meta-noise | 4 targets x randomized noise, threshold 0.80 | 100% completion under any noise draw, zero-shot to noiseless -- but PPO drifted to *alphabet-minimal* (3-gate vocabulary) rather than depth-minimal Ψ circuits |
| 7b. Threshold 0.85 | Single-variable fix | Depth-minimal restored (2/3/3/4), noise-optimal gate ordering where ordering matters: **the completion threshold is the reward's de facto depth regularizer** |

### Phase 3: Hardware-Native Gate Sets -- IBM track (complete)

| Run | Setup | Outcome |
|-----|-------|---------|
| 8. IBM native | {SX, Rz, CX}, noiseless | Bell prep in **2 physical pulses** (beats the 3-pulse textbook decomposition); splits Rz(π/2) into two free virtual π/4s |
| 8b. IBM + fixed noise | threshold 0.93 | Greedy sits on the brute-forced 0.9834 noise ceiling exactly |
| 8c. IBM multi-Bell | 4 targets, native gates | Minimal physical depth on all targets (2/2/4/4 pulses); Φ- is a free Rz sign flip |
| 8d. IBM capstone | 4 targets x randomized noise | 100% completion; the policy composes *different* angle pairs per target -- it learned phase arithmetic, not gate strings |

### Key Insight: Non-Monotonic Fidelity Landscapes

The initial state |00⟩ has intrinsic fidelity 0.5 with the Bell target. The optimal path requires *reducing* fidelity to 0.25 (via Hadamard) before the entangling CNOT raises it to 1.0. Absolute rewards trap the agent at the 0.5 plateau. MGR solves this by only rewarding new fidelity records, making the dip cost-neutral. Two corollaries discovered later: the completion threshold doubles as a depth regularizer (Runs 7/7b), and MGR is blind to monotonically-improving gate splitting -- harmless when the split gates are free virtual rotations (Run 8).

### Reproducibility

The deployable artifacts behind every documented run are committed: `models/<run>/final.pt` + `config.json` for all ten runs, the three Phase 1 baselines (`models/mlp_100k_*.pth`), and Run 7's `checkpoint_159744.pt` -- the documented case where an intermediate checkpoint strictly dominates `final.pt`. Load any of them directly, no retraining:

```bash
python -m src.tools.evaluate --checkpoint models/ibm_multi_bell_meta_noise/final.pt --episodes 20
```

Single-seed results become distributions with the sweep tool (aggregates are committed under `results/seed_sweeps/`):

```bash
python -m src.tools.seed_sweep --experiment noiseless_mgr --num_seeds 10
```

Two honesty notes. Per-step noise is now an exact channel where it used to be ODE-integrated, so fidelities can differ from historical TensorBoard logs at the ~1e-6 level. And the env's RNG moved from global numpy state to per-env seeding (see the Phase 0 hardening entry in [EXPERIMENTS.md](EXPERIMENTS.md)), so historical seed-42 meta-noise draw sequences are not bit-reproducible -- documented results are anchored by regression tests and seed sweeps instead.

### Next: 3-Qubit GHZ Scaling

The n-qubit refactor (observations, gate maps, entanglement metric) and the GHZ state (|000⟩ + |111⟩)/√2 as the first 3-qubit target. IonQ and Google native gate sets resume afterward. See [EXPERIMENTS.md](EXPERIMENTS.md) for the full log and roadmap.

TensorBoard logs for all runs are under `logs/tensorboard/`. Launch with:
```bash
tensorboard --logdir=logs/tensorboard
```

## Learn More

- [Project Whitepaper](docs/Reinforcement%20Learning%20for%20Quantum%20State%20Preparation.md)
- [Comprehensive Guidebook](docs/Guidebook%20for%20Reinforcement%20Learning%20in%20Quantum%20State%20Preparation.md)

## Research Roadmap

**Phase 1** (complete): Architecture validation -- MGR + masking solves deceptive landscapes, robust under noise

**Phase 2** (complete): Multi-target generalization -- single conditional policy across all 4 Bell states, under fixed and randomized noise

**Phase 3** (in progress): Hardware relevance -- IBM native gate set complete (noiseless, noisy, multi-target, capstone); next up 3-qubit GHZ scaling, then IonQ/Google gate sets and transpiler benchmarking

## Research Context

This project explores the intersection of quantum computing and reinforcement learning:
- Reward shaping for non-monotonic optimization landscapes (Moving-Goalpost Reward)
- Noise-robust circuit discovery via domain randomization
- RL as a general-purpose quantum circuit compiler
- Adaptive quantum control systems

## License

This project is licensed under the MIT License.

## Acknowledgments

- QuTiP team for quantum simulation tools
- PufferLib for high-performance RL training
- OpenAI for PPO algorithm development
