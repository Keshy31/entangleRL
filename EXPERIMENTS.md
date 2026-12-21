# EntangleRL Experiment Log

Tracking all training runs, findings, and planned experiments.

---

## Completed Experiments

### Run 1: `mlp_100k_baseline` (Muon Optimizer)

**Date**: 2026-04-13
**Goal**: Baseline 100K-step training with PufferLib 3.0 defaults.

| Parameter | Value |
|---|---|
| Reward | Absolute: `F² - 0.01`, +5.0 bonus at F > 0.95 |
| Optimizer | Muon (PufferLib 3.0 default) |
| Policy | MLP, hidden_size=128 (3.6K params) |
| ent_coef | 0.01, linearly decaying to 0.005 |
| gamma | 0.99 |
| update_epochs | 4 |
| Noise | None (`meta_noise=False`) |
| Envs | 32, 4 workers, Multiprocessing |

**Result**: Complete failure -- no learning.

| Metric | Value |
|---|---|
| Final Fidelity | 0.267 (random baseline) |
| Entropy | 2.197 (maximum, ln(9)) |
| approx_kl | 0.000 |
| importance | 1.000 |
| explained_variance | -0.010 |

**Root cause**: The Muon optimizer (ForeachMuon from heavyball) uses momentum orthogonalization designed for large networks. On a 3.6K-param MLP, it produces zero effective weight updates. The `importance` ratio of exactly 1.000 and `approx_kl` of 0.000 confirm the policy was literally unchanged across all 49 training epochs.

**Model**: `models/mlp_100k_baseline.pth`
**TensorBoard**: `logs/tensorboard/mlp_100k_baseline/`

---

### Run 2: `mlp_100k_adam_baseline` (Adam + Absolute Reward)

**Date**: 2026-04-13
**Goal**: Fix the optimizer, re-test with Adam.

| Parameter | Value |
|---|---|
| Reward | Absolute: `F² - 0.01`, +5.0 bonus at F > 0.95 |
| Optimizer | **Adam** (override PufferLib default) |
| ent_coef | 0.01, linearly decaying to 0.005 |
| gamma | 0.99 |
| update_epochs | 4 |
| anneal_lr | False |
| Noise | None |

**Result**: Learning occurs, but converges to a **lazy-agent local optimum**.

| Metric | Start (2K) | End (100K) |
|---|---|---|
| Fidelity | 0.266 | 0.500 |
| Entropy | 2.197 | 0.025 |
| Identity % | 11.1% | 99.5% |
| explained_variance | -0.017 | -1.190 |

**Root cause**: |00> has intrinsic fidelity 0.5 with the Bell state. The absolute reward `F² - 0.01 = 0.24/step` for doing nothing is higher than the immediate reward for taking the optimal first step (H gate drops F to 0.25, yielding reward 0.0525). The policy entropy collapsed from 2.197 to 0.025 within ~30K steps, permanently locking the agent into Identity-only behavior.

**Key insight**: The fidelity landscape for Bell state preparation is **non-monotonic**. The optimal 2-gate path (H → CNOT) requires passing through F=0.25 to reach F=1.0. Any reward function that penalizes this intermediate dip will create a lazy-agent trap.

**Model**: `models/mlp_100k_adam_baseline.pth`
**TensorBoard**: `logs/tensorboard/mlp_100k_adam_baseline/`

---

### Run 3: `mlp_100k_mgr_masking` (MGR + Action Masking + Tuned Hyperparams)

**Date**: 2026-04-13
**Goal**: Solve the lazy-agent trap with a combined architecture.

| Parameter | Value | Change from Run 2 |
|---|---|---|
| Reward | **Moving-Goalpost (MGR)** | Was absolute F² |
| Action masking | **Self-inverse repeat blocked** | New |
| Optimizer | Adam | Same |
| ent_coef | **0.05 (constant)** | Was 0.01 decaying |
| gamma | **0.95** | Was 0.99 |
| update_epochs | **8** | Was 4 |
| anneal_lr | False | Same |
| Noise | None | Same |

#### MGR Reward Logic
```
At episode start: F_max = F_initial (0.5 for |00> → Bell)

Each step:
  if F_t > F_max:  reward = F_t - F_max;  F_max = F_t
  else:            reward = -0.01
  if F_t > 0.95:   reward += 5.0 (completion bonus, episode terminates)
```

#### Dynamic Action Masking
All 9 gates in the action set are self-inverse (H²=X²=Z²=CNOT²=I²=I). The environment blocks the agent from repeating its immediately previous action. Since PufferLib 3.0 doesn't natively consume `action_mask` from info dicts, this is enforced directly in `step()`: if the agent repeats its last action, the gate application is skipped (equivalent to a wasted no-op step).

**Result**: **Full success** -- agent discovers the optimal Bell state circuit.

| Metric | Start (2K) | Mid (40K) | End (100K) |
|---|---|---|---|
| Fidelity | 0.299 | 0.584 | 0.583 |
| Entropy | 2.157 | 0.802 | 0.944 |
| Episode Length | 17.2 | 1.0 | 1.0 |
| explained_variance | 0.101 | 0.994 | 0.999 |
| value_loss | 0.036 | 0.000 | 0.000 |
| Identity % | 9.0% | 0.0% | 0.1% |

The reported fidelity of ~0.583 is the **average across all timesteps including resets**, not the episode-end fidelity. The agent achieves F=1.0 every episode in 2 steps:
- After reset: info reports F=0.5, step=0
- After H(Q0): info reports F=0.25, step=1
- After CNOT(0→1): info reports F=1.0, step=2 → terminated with +5.0 bonus
- Mean([0.5, 0.25, 1.0]) = 0.583, Mean([0, 1, 2]) = 1.0

Action distribution at convergence: H(Q0)=27.5%, H(Q1)=22.4%, CNOT(0→1)=27.4%, CNOT(1→0)=22.6%. The agent learned **both** valid Bell state circuits (Q0- and Q1-first variants), with a slight preference for the Q0 path.

**Model**: `models/mlp_100k_mgr_masking.pth`
**TensorBoard**: `logs/tensorboard/mlp_100k_mgr_masking/`

---

### Run 4: `fixed_noise` (NISQ-Realistic)

**Date**: 2026-04-13
**Goal**: Test whether the MGR architecture generalizes to noisy quantum simulation.

#### Pre-Experiment Noise Analysis

Ran `python -m src.tools.noise_analysis` with the proposed noise rates. Key findings:

| Metric | Value |
|---|---|
| Noise ceiling (2-gate optimal H→CNOT) | **0.9834** |
| Fidelity loss from noise | 0.0166 |
| Alternative path (H(Q1)→CNOT(1→0)) | 0.9834 (identical by symmetry) |
| Noiseless baseline | 1.0000 |

Depth scan: every additional gate beyond the optimal 2 only decreases fidelity (no compensating sequences exist at these noise levels). Fidelity decays ~0.008 per additional gate step.

| Parameter | Value | Change from Run 3 |
|---|---|---|
| Reward | MGR (same as Run 3) | Same |
| amplitude_damping_rate | 0.05 | Was 0.0 |
| dephasing_rate | 0.02 | Was 0.0 |
| depolarizing_rate | 0.01 | Was 0.0 |
| bit_flip_rate | 0.0 | Same |
| thermal_occupation | 0.0 | Same |
| meta_noise | False | Same |
| gate_time | 0.1 | New |
| completion_threshold | **0.93** | Was 0.95 |
| total_timesteps | **200K** | Was 100K |

**Result**: **Full success** -- agent discovers the same optimal circuit under noise.

| Metric | Start (2K) | Mid (37K) | End (200K) |
|---|---|---|---|
| Fidelity | 0.268 | 0.544 | 0.579 |
| Max Fidelity | 0.602 | 0.668 | 0.662 |
| Entropy | 2.197 | 0.959 | 0.726 |
| Episode Length | 21.0 | 3.5 | 1.0 |
| Completion Rate | 0.0% | 29% | 33% |
| Episode Return | -0.08 | +1.59 | +1.83 |
| explained_variance | 0.018 | -- | 1.000 |

Action distribution at convergence: H(Q0)=49.8%, CNOT(0→1)=50.2%, all others=0.0%. The agent converged to a single Bell circuit variant (Q0-first only), unlike the noiseless run which learned both Q0 and Q1 variants. The entropy of 0.726 (close to ln(2)=0.693) reflects the 2-action alternation.

The reported fidelity of ~0.579 is the time-averaged value across all timesteps including resets: mean(0.5, 0.249, 0.983) ≈ 0.577. The agent achieves F≈0.983 every episode in 2 steps (matching the noise ceiling exactly).

**Key findings**:
- MGR + action masking works identically under fixed noise
- Noise does not introduce any new local optima or deceptive landscapes
- The agent does NOT attempt longer compensating sequences (every extra gate only adds decoherence)
- Convergence speed is comparable to noiseless (~37K steps to reach stable policy vs ~40K noiseless)
- Value function reaches explained_variance=1.000, indicating noise at these levels is deterministic enough for perfect value prediction

**Model**: `models/fixed_noise/final.pt` (+ 7 checkpoints)
**Config**: `models/fixed_noise/config.json`
**TensorBoard**: `logs/tensorboard/fixed_noise/`

---

### Run 5: `meta_noise` (Domain Randomization)

**Date**: 2026-04-13
**Goal**: Train a single robust policy that generalizes across varying noise conditions.

#### Pre-Experiment Analysis

Worst-case noise ceiling (all channels maxed): F=0.918 for optimal 2-gate path. Completion threshold of 0.80 is reachable even in the noisiest episodes.

| Parameter | Value | Change from Run 4 |
|---|---|---|
| Reward | MGR | Same |
| meta_noise | **True** | Was False |
| amplitude_damping_rate | **U(0.0, 0.2)** per episode | Was fixed 0.05 |
| dephasing_rate | **U(0.0, 0.1)** per episode | Was fixed 0.02 |
| depolarizing_rate | **U(0.0, 0.05)** per episode | Was fixed 0.01 |
| bit_flip_rate | **U(0.0, 0.05)** per episode | Was 0.0 |
| thermal_occupation | **U(0.0, 0.1)** per episode | Was 0.0 |
| completion_threshold | **0.80** | Was 0.93 |
| total_timesteps | 200K | Same |
| Noise obs in observation? | **No** (17-dim unchanged) | N/A |

**Result**: **Full success** -- agent discovers optimal circuit despite per-episode noise randomization.

| Metric | Start (2K) | Mid (43K) | End (200K) |
|---|---|---|---|
| Fidelity | 0.261 | 0.562 | 0.568 |
| Max Fidelity | 0.541 | 0.649 | 0.652 |
| Entropy | 2.197 | 0.859 | 0.716 |
| Episode Length | 20.3 | 1.1 | 1.0 |
| Completion Rate | 0.9% | 32% | 33% |
| Episode Return | -0.12 | +1.76 | +1.81 |
| explained_variance | -0.117 | -- | 0.921 |

Action distribution at convergence: H(Q0)=50.2%, CNOT(0→1)=49.8%, all others=0.0%. Same single-variant Bell circuit as Run 4.

**Key findings**:
- The agent does NOT need noise parameters in the observation space. The 17-dim state (Pauli expectations + fidelity + step) is sufficient to learn the optimal policy across the entire noise distribution.
- The policy converges to the same H(Q0)→CNOT(0→1) sequence regardless of noise regime. No episode-specific adaptation occurs -- the optimal circuit is universal.
- explained_variance=0.921 (vs 1.000 in fixed noise). The remaining 8% unexplained variance comes from noise stochasticity across episodes: the value function cannot perfectly predict returns when noise rates vary per episode and are not observed.
- Convergence speed is nearly identical: stable by ~43K steps (vs 37K fixed, 40K noiseless). Domain randomization did not slow learning.
- This validates the "zero-shot transfer" hypothesis: a single policy works across all noise conditions without calibration awareness.

**Open question answered**: Noise parameters in the observation space are NOT needed for this task. The optimal 2-gate circuit is the same regardless of noise severity. However, this may change for harder targets (e.g., 3-qubit GHZ) where different noise regimes might favor different circuit topologies.

**Model**: `models/meta_noise/final.pt` (+ checkpoints)
**Config**: `models/meta_noise/config.json`
**TensorBoard**: `logs/tensorboard/meta_noise/`

---

### Run 3b: `noiseless_mgr` (Re-run with Dense Checkpoints)

**Date**: 2026-06-09
**Goal**: Reproduce Run 3 with `checkpoint_interval=5000` to capture mid-training policy snapshots for the demo video. Also the first run with end-of-episode metrics.

Config identical to Run 3 (MGR + masking, noiseless, 100K steps, seed 42). Training took ~5 minutes; 16 checkpoints saved at ~6K-step intervals under `models/noiseless_mgr/`.

#### End-of-episode metrics (new)

The env now emits `final_fidelity`, `final_max_fidelity`, `episode_completed`, `episode_length`, and `final_return` once per episode (on termination/truncation only). The old per-step keys are time-averaged over every frame including resets, which diluted a perfect 2-step Bell episode to "fidelity 0.583, completed 0.33". The new keys give true per-episode statistics:

| Metric | 2K | 12K | 22.5K | 32.8K | 43K | 100K |
|---|---|---|---|---|---|---|
| F_end | 0.813 | 0.880 | 0.996 | 1.000 | 1.000 | 1.000 |
| Completion | 77% | 84% | 99% | 100% | 100% | 100% |
| Episode length | 26.4 | 25.3 | 6.8 | 2.5 | 2.1 | 2.0 |
| Episode return | +3.97 | +4.38 | +5.40 | +5.49 | +5.49 | +5.49 |

**Key reframing**: even the initial random policy eventually completes 77% of episodes (masking-forced exploration stumbles into the Bell state within ~26 gates). Learning is therefore best described as *circuit compression* -- from ~26 gates to the optimal 2 -- not as "learning to succeed at all". The old time-averaged metrics completely hid this.

#### Checkpoint rollouts (`python -m src.tools.evaluate`)

| Checkpoint | Policy | Behavior |
|---|---|---|
| 6K | sampled | Meandering 7-47 gate episodes, reaches F=1.0 by exploration |
| 24.5K | greedy | Optimal 2-gate circuit already the argmax |
| final | greedy | `H(Q1) -> CNOT(1->0)`, F=1.0000, 100% completion |

Note: this run's greedy policy converged to the **Q1-first** Bell circuit, the mirror of Run 3's Q0-first preference. Both are optimal by symmetry; which variant wins the argmax is seed/run dependent.

**Model**: `models/noiseless_mgr/final.pt` (+ 16 checkpoints)
**Config**: `models/noiseless_mgr/config.json`
**TensorBoard**: `logs/tensorboard/noiseless_mgr/`

---

### Run 6: `multi_bell` (Multi-Bell Conditional Policy)

**Date**: 2026-06-09
**Goal**: Train a single policy that prepares any of the 4 Bell states, conditioning its gate sequence on the target encoded in the observation. First Phase-2 (generalization) run.

#### Environment changes (new, backward-compatible)

- `multi_target=True`: target sampled uniformly from {|Φ+⟩, |Φ-⟩, |Ψ+⟩, |Ψ-⟩} at every `reset()` (`fixed_target_index` pins it for evaluation)
- Observation 17 → 32 dims: `[17:32]` = the target state's 15 Pauli expectations (6 single-qubit + 9 correlators), precomputed once at init
- New metrics: per-step `target_{name}` sampling flags, plus per-target end-of-episode keys `final_fidelity_{name}`, `episode_completed_{name}`, `episode_length_{name}`
- Default single-target mode is unchanged (17-dim obs) -- all earlier checkpoints still load

#### Pre-experiment analysis

Brute-forced minimal circuits over the 8 non-identity gates (sanity-checked in `test_environment.py`):

| Target | F_init from \|00⟩ | Min depth | # optimal circuits |
|---|---|---|---|
| \|Φ+⟩ | 0.5 | 2 | 2 |
| \|Φ-⟩ | 0.5 | 3 | 8 |
| \|Ψ+⟩ | 0.0 | 3 | 8 |
| \|Ψ-⟩ | 0.0 | 4 | 48 |

Two structural notes: (1) the lazy-agent trap only exists for the Φ targets (F_init=0.5); for Ψ targets F_max starts at 0 and any improvement is rewarded. (2) MGR headroom differs per target (0.5 total improvement for Φ, 1.0 for Ψ), so episode returns are target-dependent (+5.49 vs +5.99) and the value function must read the target block of the observation to predict them.

| Parameter | Value | Change from Run 3 |
|---|---|---|
| multi_target | **True** | New |
| Observation | **32-dim** (17 + 15 target Paulis) | Was 17-dim |
| Reward | MGR + action masking | Same |
| completion_threshold | 0.95 | Same |
| total_timesteps | **500K** | Was 100K |
| checkpoint_interval | **10K** | Was 25K |
| Noise | None | Same |
| PPO hyperparams | Adam 3e-4, gamma 0.95, ent_coef 0.05, 8 epochs, hidden 128, seed 42 | Same |

**Result**: **Full success** -- one policy, four distinct minimal-depth circuits. Training took ~5.5 minutes (502K steps).

Per-target episode length / completion over training (end-of-episode metrics):

| Step | Entropy | \|Φ+⟩ | \|Φ-⟩ | \|Ψ+⟩ | \|Ψ-⟩ |
|---|---|---|---|---|---|
| 2K | 2.197 | 32.3 / 68% | 26.0 / 71% | 24.9 / 100% | 24.2 / 92% |
| 51K | 2.084 | 15.1 / 96% | 22.9 / 84% | 18.8 / 89% | 28.3 / 81% |
| 78K | 1.817 | 3.4 / 100% | 13.0 / 98% | 9.8 / 98% | 19.2 / 96% |
| 102K | 0.906 | 2.7 / 100% | 4.0 / 100% | 3.4 / 100% | 5.9 / 100% |
| 131K | 0.590 | 2.2 / 100% | 3.7 / 100% | 3.3 / 100% | 4.4 / 100% |
| 262K | 0.429 | 2.0 / 100% | 3.1 / 100% | 3.0 / 100% | 4.1 / 100% |
| 502K | 0.461 | 2.4 / 99% | 3.0 / 100% | 3.0 / 100% | 4.0 / 100% |

Convergence order followed circuit depth exactly (Φ+ first, Ψ- last). All four targets hit 100% completion by ~102K steps; lengths compress to the optimal 2/3/3/4 by ~260K, giving the optimal mean episode length of 3.0.

#### Greedy rollouts (`evaluate.py --target ...`)

| Target | Discovered circuit | Depth | F_end | Return |
|---|---|---|---|---|
| \|Φ+⟩ | H(Q1) → CNOT(1→0) | 2 (optimal) | 1.0000 | +5.49 |
| \|Φ-⟩ | H(Q1) → CNOT(1→0) → Z(Q1) | 3 (optimal) | 1.0000 | +5.48 |
| \|Ψ+⟩ | X(Q0) → H(Q1) → CNOT(1→0) | 3 (optimal) | 1.0000 | +5.99 |
| \|Ψ-⟩ | X(Q0) → H(Q1) → CNOT(1→0) → Z(Q1) | 4 (optimal) | 1.0000 | +5.98 |

Mixed-target eval (20 episodes, random targets): 100% completion, F_end = 1.0000 ± 0.0000, every episode at minimal depth.

**Key finding -- the policy is compositional, not a 4-entry lookup table.** All four circuits share the Q1-first Bell core H(Q1) → CNOT(1→0); the agent prepends X(Q0) iff the target is a Ψ state (bit flip) and appends Z(Q1) iff it is a minus state (phase flip). The converged action distribution matches this family exactly: H_Q1 33.3%, CNOT_10 33.2%, X_Q0 16.6%, Z_Q1 16.3%, all other gates < 0.3% (per 4 episodes = 12 gates: H1 and CN10 appear 4x each, X0 and Z1 2x each).

**Other findings**:
- Convergence is ~3x slower than single-target (stable by ~130K steps vs ~40K) for 4x the strategy space -- consistent with the hypothesis of slower but tractable learning
- Entropy plateaus at ~0.45 instead of collapsing toward 0: the conditional policy keeps four target-dependent action distributions alive
- explained_variance plateaus at ~0.67 (vs 0.999 single-target), even though the target is observable -- value prediction is harder when returns depend on target identity and position within the circuit

**Open questions answered**:
- 32-dim Pauli encoding of the target is sufficient -- no one-hot needed. The agent conditions on the physical description of the target state.
- The agent discovers the *shortest* circuit for every target (greedy argmax is minimal-depth in all 4 cases), not a longer universal sequence.
- Entropy with 4 strategies stays elevated (~0.45): per-state the policy is near-deterministic, but the marginal over targets keeps it high.

**Model**: `models/multi_bell/final.pt` (+ 49 checkpoints at ~10K intervals)
**Config**: `models/multi_bell/config.json`
**TensorBoard**: `logs/tensorboard/multi_bell/`

---

### Run 7: `multi_bell_meta_noise` (Multi-Bell + Meta-Noise — Phase 2 Capstone)

**Date**: 2026-06-10
**Goal**: One policy that prepares any of the 4 Bell states under domain-randomized noise. `multi_target` and `meta_noise` compose with no env changes; observation stays 32-dim and noise rates remain unobserved.

#### Pre-experiment analysis (`noise_analysis.py --multi_bell`, new mode)

For each target, brute-forced the minimal-depth noiseless-optimal circuits, then ranked every ordering under worst-case noise (all meta-noise rates maxed: ad=0.2, deph=0.1, depol=0.05, bf=0.05, th=0.1) and mean rates (half of max). 200-episode Monte Carlo under sampled meta-noise estimated the completion ceiling at threshold 0.80:

| Target | Depth | # opt | WC best | WC worst | Spread | Mean best | MC comp @0.80 |
|---|---|---|---|---|---|---|---|
| \|Φ+⟩ | 2 | 2 | 0.9181 | 0.9181 | 0.0000 | 0.9595 | 100% |
| \|Φ-⟩ | 3 | 8 | 0.8884 | 0.8785 | 0.0099 | 0.9445 | 100% |
| \|Ψ+⟩ | 3 | 8 | 0.9057 | 0.8779 | 0.0278 | 0.9538 | 100% |
| \|Ψ-⟩ | 4 | 48 | 0.8949 | 0.8400 | 0.0549 | 0.9485 | 100% |

**Gate ordering matters under noise**, and the spread grows with depth (5.5% for |Ψ-⟩). The noise-optimal rule is *stay classical as long as possible*: bit-flips (X) first in the computational basis, H next, the entangling CNOT last, no gates after entanglement (e.g. |Ψ-⟩ best: `X(Q0) → X(Q1) → H(Q0) → CNOT(0→1)`). Notably the |Φ-⟩ noise-best ordering creates the minus phase via `X(Q0) → H(Q0)` (|1⟩ → |−⟩) instead of appending Z after the CNOT — a compositionally different circuit from Run 6's.

Threshold 0.80 clears the worst-case ceiling floor (0.8884) with +0.088 margin → proceed, no contingency. One foreshadowing note: even the *worst* minimal-depth ordering (0.8400) clears 0.80, so the completion bonus cannot discriminate between orderings — only the small MGR fidelity-record differences (~0.01-0.05) push toward noise-optimal circuits.

| Parameter | Value | Change from Run 6 |
|---|---|---|
| multi_target | True | Same |
| meta_noise | **True** (5 channels, U(0, max) per episode) | Was False |
| completion_threshold | **0.80** | Was 0.95 |
| total_timesteps | **1M** | Was 500K |
| checkpoint_interval | 25K | Was 10K |
| Observation | 32-dim, noise rates NOT observed | Same |
| PPO hyperparams | Adam 3e-4, gamma 0.95, ent_coef 0.05, 8 epochs, hidden 128, seed 42 | Same |

Training ran at ~783 SPS (~21 min for 1,001,472 steps), 37 checkpoints.

**Result**: **Success on robustness and conditionality, with a genuine surprise on depth.** All 4 targets reach 100% training completion; but the converged policy is *alphabet-minimal, not depth-minimal*.

Per-target episode length / completion over training (end-of-episode metrics; entropy and explained variance alongside):

| Step | Entropy | expl_var | \|Φ+⟩ | \|Φ-⟩ | \|Ψ+⟩ | \|Ψ-⟩ |
|---|---|---|---|---|---|---|
| 4K | 2.197 | 0.05 | 11.2 / 100% | 43.7 / 14% | 38.7 / 29% | 44.2 / 15% |
| 49K | 2.146 | 0.19 | 26.8 / 56% | 35.1 / 38% | 29.9 / 50% | 36.9 / 33% |
| 100K | 1.696 | 0.57 | 2.0 / 100% | 8.6 / 89% | 11.0 / 84% | 19.9 / 67% |
| 150K | 0.697 | 0.70 | 2.0 / 100% | 3.4 / 99% | **3.1 / 100%** | **4.5 / 99%** |
| 250K | 0.487 | 0.74 | 2.0 / 100% | 3.0 / 100% | **5.0 / 100%** | **5.9 / 100%** |
| 500K | 0.443 | 0.70 | 2.0 / 100% | 3.4 / 99% | 5.0 / 100% | 7.0 / 98% |
| 1M | 0.472 | 0.73 | 2.0 / 100% | 3.0 / 100% | 5.0 / 100% | 6.0 / 100% |

Convergence order again follows circuit depth, and at ~150K **all four targets sat at minimal depth** (2/3/3/4, the Run 6 solution). Then between 150K and 250K the policy *drifted away*: Ψ episode lengths grew from 3.1/4.5 to 5.0/6.0 and stayed there for the remaining 750K steps, with F_end dropping ~0.04 (e.g. Ψ+ 0.941 → 0.898).

#### What the final policy learned: a 3-gate alphabet

Greedy rollouts (identical circuit every episode per target — no per-episode noise adaptation, consistent with Run 5):

| Target | Discovered circuit (final.pt) | Depth | Minimal |
|---|---|---|---|
| \|Φ+⟩ | H(Q1) → CNOT(1→0) | 2 | 2 ✓ |
| \|Φ-⟩ | H(Q1) → CNOT(1→0) → Z(Q1) | 3 | 3 ✓ |
| \|Ψ+⟩ | H(Q1) → CNOT(1→0) → **H(Q1) → CNOT(1→0) → H(Q1)** | 5 | 3 ✗ |
| \|Ψ-⟩ | H(Q1) → CNOT(1→0) → H(Q1) → CNOT(1→0) → H(Q1) → Z(Q0) | 6 | 4 ✗ |

The policy uses only **{H(Q1), CNOT(1→0), Z}** — it eliminated X from its vocabulary entirely. Instead of bit-flipping into the Ψ manifold, it reaches Ψ+ by applying a second `H(Q1) → CNOT(1→0) → H(Q1)` block to Φ+ (an in-place Bell-state rotation), and appends Z for minus phases. Every circuit is unitarily exact: noiseless eval gives **F_end = 1.0000 on all four targets** at depths 2/3/5/6 (zero-shot noise→noiseless transfer holds).

#### Final evals under config noise (greedy, 20 episodes/target)

| Target | Completion | F_end | Len | Mean-noise ceiling (best ordering) |
|---|---|---|---|---|
| \|Φ+⟩ | 100% | 0.9600 ± 0.0120 | 2.0 | 0.9595 (matched exactly) |
| \|Φ-⟩ | 100% | 0.9401 ± 0.0169 | 3.0 | 0.9445 (−0.004, trailing-Z ordering) |
| \|Ψ+⟩ | 100% | 0.9014 ± 0.0263 | 5.0 | 0.9538 (−0.052, two extra gates) |
| \|Ψ-⟩ | **95%** | 0.8526 ± 0.1541 | 8.2 | 0.9485 (−0.07; one bad-draw truncation) |

Mixed-target run (20 episodes, random targets): 100% completion, F_end = 0.9241 ± 0.0442, mean length 4.2. The single |Ψ-⟩ failure is a near-worst-case noise draw where the 6-gate circuit could not cross 0.80; the greedy policy then has no recovery strategy and the masked random-walk decays the state to F=0.19 over 50 steps (completed-episodes-only mean: 0.888).

#### The cost of the long circuits, quantified

Fixed-rate fidelities of the actual learned circuits vs alternatives (via the analysis tool):

| Circuit | Worst-case F | Mean-noise F |
|---|---|---|
| final-1M \|Ψ+⟩ depth 5 | 0.8048 | 0.8991 |
| checkpoint-159K \|Ψ+⟩ depth 3 (`H(Q1)→CNOT(1→0)→X(Q1)`) | 0.8780 | 0.9387 |
| noise-best \|Ψ+⟩ depth 3 | 0.9057 | 0.9538 |
| final-1M \|Ψ-⟩ depth 6 | **0.7712 (below threshold!)** | 0.8800 |
| checkpoint-159K \|Ψ-⟩ depth 4 (`H(Q1)→CNOT(1→0)→X(Q0)→Z(Q0)`) | 0.8400 | 0.9185 |
| noise-best \|Ψ-⟩ depth 4 | 0.8949 | 0.9485 |

The 159K checkpoint — captured during the transient minimal-depth phase — **strictly dominates the final policy on Ψ targets** under noise: Ψ+ 0.946/100% vs 0.901/100%, Ψ- 0.929/100% (depth 4) vs 0.853/95% (depth 6). Training 850K steps past 159K made the policy measurably worse on fidelity, depth, and completion robustness, while consolidating its gate alphabet.

**Key findings**:
- The capstone goal holds: one 5.5K-param policy prepares all 4 Bell states under any noise draw in the meta-noise range, with zero-shot transfer to noiseless. Φ+ tracks its analytic ceiling exactly.
- **Answer to the key question**: physically, the shortest circuit is always optimal and ordering within minimal depth matters (up to 5.5% worst-case). But the agent found *neither* the noise-optimal orderings nor (for Ψ) minimal depth. At threshold 0.80, every minimal ordering *and* the depth-5/6 family complete in ~all training episodes, so the +5.0 bonus provides no gradient between them; the residual ~0.04-0.07 MGR fidelity differences lost to whatever pressure favors reusing one shared action trunk across targets.
- Plausible drivers of the drift (open, not established): the Q1-handed trunk receives gradient from all 4 targets (4x traffic vs target-specific branches); a 3-gate alphabet is easier for the small MLP to represent under per-episode return variance; nothing in the objective penalizes depth once completion saturates (the -0.01 step penalty and γ=0.95 discounting of the bonus were evidently too weak: ~0.5 return difference between depth-3 and depth-5 paths, vs per-episode return noise of similar magnitude under meta-noise).
- explained_variance plateaus at ~0.70-0.74 — essentially Run 6's multi-target level (0.67); stacking unobserved noise on top did not degrade value prediction much further.
- Best artifact for deployment-style use is **not** `final.pt`: `checkpoint_159744.pt` is the better compiler (minimal-depth, X-using, higher noisy fidelity, 100% completion everywhere).

**Open follow-up — Experiment 7b (threshold as depth regularizer)**: raising `completion_threshold` to 0.85 should restore the depth gradient: the learned depth-5/6 circuits fail bad-noise episodes (worst-case 0.80/0.77 < 0.85) while every target's minimal-depth best ordering still clears it (floor 0.8884), and the Monte Carlo minimum F_end of the minimal circuits across sampled draws (0.899+) stays above 0.85. Prediction: same setup at threshold 0.85 converges to depth 2/3/3/4. **Confirmed — see Run 7b below.**

**Model**: `models/multi_bell_meta_noise/final.pt` (+ 37 checkpoints; see `checkpoint_159744.pt` note above)
**Config**: `models/multi_bell_meta_noise/config.json`
**TensorBoard**: `logs/tensorboard/multi_bell_meta_noise/`
**Eval trajectories**: `experiments/run7_eval/` (per-target noisy/noiseless JSON dumps, 159K-checkpoint probes)

---

### Run 7b: `multi_bell_meta_noise_t85` (Threshold as Depth Regularizer)

**Date**: 2026-06-10
**Goal**: Test Run 7's causal hypothesis with a single-variable change: `completion_threshold` 0.80 → **0.85**, everything else identical (same preset, same seed 42, 1M steps).

**Mechanism**: at 0.85, Run 7's learned depth-5/6 Ψ circuits fail bad-noise episodes (worst-case F 0.8048 / 0.7712 < 0.85) while every target's minimal-depth circuits still clear it in all sampled noise draws (worst-case floor 0.8884; MC minimum F_end 0.899). The +5.0 completion bonus therefore discriminates depth again.

**Result**: **Hypothesis confirmed on all three predictions.** Minimal depths restored, X back in the gate alphabet, and — where ordering matters — noise-optimal orderings discovered.

Training (end-of-episode metrics; compare Run 7's drift window):

| Step | Entropy | \|Φ+⟩ | \|Φ-⟩ | \|Ψ+⟩ | \|Ψ-⟩ |
|---|---|---|---|---|---|
| 4K | 2.197 | 28.2 / 50% | 50.0 / 0% | 43.9 / 13% | 50.0 / 0% |
| 100K | 1.836 | 2.1 / 100% | 22.3 / 59% | 15.6 / 74% | 32.5 / 45% |
| 150K | 0.994 | 2.5 / 99% | 5.4 / 95% | 5.2 / 96% | 7.0 / 95% |
| 250K | 0.401 | 2.0 / 100% | 3.0 / 100% | 3.0 / 100% | 4.1 / 100% |
| 500K | 0.432 | 2.0 / 100% | 3.0 / 100% | 3.0 / 100% | 4.0 / 100% |
| 1M | 0.523 | 2.0 / 100% | 3.4 / 99% | 3.0 / 100% | 4.0 / 100% |

Early learning is slower than Run 7 (a random policy crosses 0.85 less often than 0.80 — 0% initial completion on Φ-/Ψ- vs 14-15%), but convergence lands at minimal depth by ~250K and **stays pinned through 1M** — the 150K→250K drift to depth 5/6 never happens.

Greedy rollouts (final.pt, 20 noisy episodes/target, identical circuit every episode):

| Target | Circuit | Depth | F_end (7b) | F_end (Run 7) | Mean-noise ceiling |
|---|---|---|---|---|---|
| \|Φ+⟩ | H(Q0) → CNOT(0→1) | 2 ✓ | 0.9600 ± 0.0120 | 0.9600 | 0.9595 |
| \|Φ-⟩ | H(Q0) → CNOT(0→1) → Z(Q0) | 3 ✓ | 0.9401 ± 0.0169 | 0.9401 | 0.9445 |
| \|Ψ+⟩ | **X(Q1) → H(Q0) → CNOT(0→1)** | 3 ✓ | **0.9546 ± 0.0126** | 0.9014 (d5) | 0.9538 |
| \|Ψ-⟩ | **X(Q1) → CNOT(1→0) → H(Q1) → CNOT(1→0)** | 4 ✓ | **0.9496 ± 0.0131** | 0.8526 (d6, 95%) | 0.9485 |

100% completion on every target (Run 7's Ψ- worst-case failure mode is gone). Mixed 20-episode run: 100%, F_end = 0.9556 ± 0.0211, mean length 3.1. Noiseless eval: F = 1.0000 on all four targets at depths 2/3/3/4.

**Ordering analysis** (the bonus question):
- |Ψ+⟩: the agent's circuit is *exactly* the noise-optimal ordering from the pre-analysis (bit-flip first, entangler last; worst-case 0.9057).
- |Ψ-⟩: a different minimal circuit than the enumeration's top pick, but noise-equivalent — worst-case 0.8947 vs the best ordering's 0.8949 (−0.0002). It obeys the same physics: starts with X, ends on the entangler.
- |Φ-⟩: kept the trailing-Z ordering (worst-case 0.8785 vs best 0.8884). This is the one family where orderings are nearly tied (~1% spread), so the gradient was too weak to matter.
- Dose-response, in other words: the agent honors gate ordering exactly in proportion to how much fidelity it buys (5.5% and 2.8% spreads honored; 1% ignored). Handedness flipped globally vs Run 7 (Q0-core instead of Q1-core) — seed path-dependence between symmetric optima.

**Key findings**:
- One number — the completion threshold — flips the converged solution class from alphabet-minimal (Run 7) to depth-minimal + noise-ordered (Run 7b). The threshold is not just a success criterion; it is the *de facto* depth/fidelity regularizer of the whole reward.
- The MGR fidelity-record increments alone (~0.05) are too weak to shape depth against trunk-reuse pressure; the completion bonus must be placed where the depth difference changes completion probability.
- Practical recipe for future noisy experiments: set the threshold *between* the worst-case ceiling of the minimal circuit and that of the next-longer circuit family, using `noise_analysis --multi_bell` to locate both.
- Phase 2 closes with no caveats: a single 5.5K-param policy compiles all 4 Bell states at minimal depth, with noise-optimal gate ordering where it matters, robust across the full noise distribution, zero-shot to noiseless.

**Model**: `models/multi_bell_meta_noise_t85/final.pt` (+ 37 checkpoints)
**Config**: `models/multi_bell_meta_noise_t85/config.json`
**TensorBoard**: `logs/tensorboard/multi_bell_meta_noise_t85/`
**Eval trajectories**: `experiments/run7b_eval/`

---

### Run 8: `ibm_native` (First Hardware-Native Gate Set)

**Date**: 2026-06-10
**Goal**: First Phase-3 run -- discover Bell-state preparation from scratch in IBM's native basis {SX, Rz(kπ/4), CX}, noiseless. 19 actions, virtual Rz, inverse-aware masking (SX repeats legal).

| Parameter | Value | Change from Run 3 |
|---|---|---|
| gate_set | **ibm** (19 actions, 14 virtual) | Was textbook (9) |
| completion_threshold | 0.95 | Same |
| total_timesteps | **300K** | Was 100K |
| Noise | None | Same |
| PPO hyperparams | unchanged (Adam 3e-4, gamma 0.95, ent_coef 0.05, 8 epochs, hidden 128, seed 42) | Same |

**Result**: **Full success** -- 100% completion at F=1.000, converged by ~100K steps.

| Step | F_end | Completion | Episode length | Entropy | explained_var |
|---|---|---|---|---|---|
| 2K | 0.350 | 18% | 42.8 | 2.94 | 0.00 |
| 26K | 0.621 | 44% | 33.9 | 2.79 | 0.28 |
| 51K | 0.984 | 97% | 6.5 | 1.80 | 0.73 |
| 102K | 1.000 | 100% | 4.0 | 0.76 | 0.90 |
| 301K | 1.000 | 100% | 4.0 | 0.80 | 1.00 |

Convergence is ~2.5x slower than textbook Run 3 (~100K vs ~40K steps to stable) -- consistent with 19 vs 9 actions and a deeper minimal circuit. The agent learned without noise-analysis hints that SX-loops are wasted (no SX⁴ stalling in converged rollouts) despite masking no longer forbidding repeats.

#### Discovered circuit (greedy, F=1.0000 every episode)

```
SX(Q0) -> CX(0->1) -> Rz(pi/4)(Q1) -> Rz(pi/4)(Q1)
```

4 actions -- but only **2 physical pulses**, the provable minimum. Instead of the single Rz(π/2) phase correction (the 3-action optimum from `noise_analysis`), the agent **splits the rotation into two π/4 steps**. Sampled rollouts show it kept a whole equivalence family alive (12/12 at F=1.000, length 4): the two π/4 rotations land on either qubit in any order (Q1+Q1, Q1+Q0, Q0+Q1 all observed) -- only the total accumulated phase matters.

#### Key finding: MGR is blind to monotone gate-splitting

After SX→CX the fidelity is 0.5 with relative phase -i; each Rz(θ) moves F to (1+sin θ_total)/2, so *both* π/4 steps set new fidelity records (0.5 → 0.854 → 1.0). MGR's -0.01 step penalty only fires on non-improving steps, so the 4-action circuit collects exactly the same undiscounted return (+5.48) as the 3-action one. The only pressure toward 3 actions is the γ=0.95 discount on the completion bonus -- and the constant entropy bonus (ent_coef 0.05) pushes the other way, favoring the *larger* equivalence family of split-rotation circuits. Net: the agent is physically optimal (2 pulses) but spends one extra virtual action.

This is the noiseless twin of Run 7's threshold finding: **MGR optimizes fidelity records, not depth**. Where Run 7 showed threshold slack buys sloppy *physical* circuits, Run 8 shows that monotonically-improving *virtual* padding is entirely free. Since Rz really is free on IBM hardware (zero duration, zero error -- the noise ceiling of the 3- and 4-action circuits is identical), this is arguably correct behavior, not a failure. If strict action-count minimality ever matters, the fix is a penalty that also prices improving steps (or pricing only physical gates).

**Models**: `models/ibm_native/final.pt` (+ checkpoints at 10K intervals)
**Config**: `models/ibm_native/config.json`
**TensorBoard**: `logs/tensorboard/ibm_native/`

---

### Run 8b: `ibm_noisy` (IBM Native + Fixed Noise)

**Date**: 2026-06-10
**Goal**: The Run 4 noise regime on the IBM native basis. Threshold 0.93 per `noise_analysis --gate_set ibm` (measured ceiling 0.9834, identical to textbook since Rz is virtual).

| Parameter | Value | Change from Run 8 |
|---|---|---|
| amplitude_damping / dephasing / depolarizing | 0.05 / 0.02 / 0.01 (gate_time 0.1) | Was 0 |
| completion_threshold | **0.93** | Was 0.95 |
| total_timesteps | 300K | Same |

**Result**: **Full success** -- greedy policy sits on the noise ceiling exactly: F_end = 0.9834 +/- 0.0000, 100% completion, 4 actions / 2 physical pulses.

| Step | F_end | Completion | Episode length | Entropy | explained_var |
|---|---|---|---|---|---|
| 2K | 0.367 | 14% | 44.9 | 2.94 | -0.06 |
| 26K | 0.602 | 44% | 33.7 | 2.86 | 0.23 |
| 51K | 0.965 | 97% | 6.4 | 1.63 | 0.77 |
| 75K | 0.983 | 100% | 4.0 | 0.74 | 0.93 |
| 301K | 0.983 | 100% | 4.0 | 0.81 | 1.00 |

Greedy circuit: `SX(Q1) -> CX(1->0) -> Rz(pi/4)(Q0) -> Rz(pi/4)(Q0)` -- the mirror-symmetric variant of Run 8's Q0-first circuit (which variant wins the argmax is seed/run dependent, as in the textbook runs).

**Findings**:
- **Noise does not slow learning in the native basis**: 100% completion by 75K steps, essentially the same curve as noiseless Run 8 -- the textbook-set pattern (Run 4 vs Run 3) carries over.
- **Virtual Rz is empirically noise-free**: the sampled policy uses all four Rz placements (Q0Q0, Q1Q1, Q0Q1, Q1Q0) and every variant lands on 0.9834 exactly. Only the 2 physical pulses pay decoherence; the split-Rz habit from Run 8 persists at zero cost.
- The fidelity std of 0.0000 across episodes reflects deterministic Lindblad noise (fixed rates); explained_variance correspondingly reaches ~1.0.

**Models**: `models/ibm_noisy/final.pt` (+ checkpoints at 10K intervals)
**Config**: `models/ibm_noisy/config.json`
**TensorBoard**: `logs/tensorboard/ibm_noisy/`

---

### Run 8c: `ibm_multi_bell` (Conditional Compiler on Native Gates)

**Date**: 2026-06-10
**Goal**: Run 6's 4-target conditional policy, on the IBM native basis. Noiseless, threshold 0.95, 500K steps, 32-dim obs; same PPO hyperparams as every run since Run 3.

#### Pre-experiment analysis (brute force per target)

| Target | Min depth (actions) | Physical pulses | # minimal circuits |
|---|---|---|---|
| \|Φ+⟩ | 3 | 2 | 6 |
| \|Φ-⟩ | 3 | 2 | 6 |
| \|Ψ+⟩ | 5 | 4 | 92 |
| \|Ψ-⟩ | 5 | 4 | 66 |

Native-basis structure inverts the textbook cost model: the ± phase variants are *free* (the final Rz flips sign), while the Ψ bit-flip targets cost +2 physical pulses (X must be built as SX·SX).

**Result**: **Full success** -- 100% completion at F=1.0000 on all four targets, every greedy circuit at minimal *physical* depth (2/2/4/4 pulses).

Per-target episode length / completion over training:

| Step | Entropy | \|Φ+⟩ | \|Φ-⟩ | \|Ψ+⟩ | \|Ψ-⟩ |
|---|---|---|---|---|---|
| 2K | 2.94 | 32.1 / 64% | 49.7 / 17% | 50.0 / 0% | 50.0 / 0% |
| 63K | 2.71 | 30.7 / 60% | 36.9 / 35% | 43.7 / 25% | 40.0 / 33% |
| 126K | 2.41 | 4.8 / 100% | 13.6 / 88% | 39.6 / 29% | 34.4 / 45% |
| 251K | 0.37 | 4.0 / 100% | 4.1 / 100% | 6.1 / 100% | 6.2 / 100% |
| 501K | 0.54 | 4.0 / 100% | 4.0 / 100% | 6.1 / 100% | 6.5 / 99% |

Convergence is depth-ordered as always (Φ+ → Φ- → Ψ±) and ~2.5x slower than textbook Run 6 (all targets 100% by ~250K vs ~102K) -- the same native-basis slowdown factor as the single-target runs.

#### Greedy circuits (F=1.0000 every episode)

| Target | Circuit | Actions | Physical |
|---|---|---|---|
| \|Φ+⟩ | SX(Q1) → CX(1→0) → Rz(+π/4)(Q0) → Rz(+π/4)(Q0) | 4 | 2 (optimal) |
| \|Φ-⟩ | SX(Q1) → CX(1→0) → Rz(-π/4)(Q0) → Rz(-π/4)(Q0) | 4 | 2 (optimal) |
| \|Ψ+⟩ | SX(Q1) → CX(1→0) → SX(Q1) → SX(Q1) → Rz(-π/4)(Q1) → Rz(-π/4)(Q1) | 6 | 4 (optimal) |
| \|Ψ-⟩ | SX(Q1) → CX(1→0) → SX(Q1) → Rz(-π/4)(Q0) → SX(Q1) → Rz(-π/4)(Q0) | 6 | 4 (optimal) |

**Key findings**:
- **The policy learned the native cost model.** Φ+ and Φ- differ *only by the sign of the rotation angles* -- the agent flips Rz(+π/4)→Rz(-π/4) conditioned on the target's phase bit, exploiting the "minus states are free" structure that doesn't exist in the textbook basis. The bit-flip (Ψ) targets get the SX·SX = X insertion, paying exactly the 2 extra physical pulses the brute force says are unavoidable.
- **Compositional again, in native gates**: all four circuits share the SX(Q1) → CX(1→0) entangling core, mirroring Run 6's shared textbook core. Ψ- even interleaves its Rz(Q0) inside the SX(Q1) pair -- legal since gates on different qubits commute, and a reminder that the policy samples from a large equivalence family (92/66 minimal Ψ variants) rather than memorizing one string.
- **Split-Rz compounds compositionally**: every target spends exactly one extra *virtual* action (two π/4 rotations instead of one π/2), so action counts are 4/4/6/6 vs the 3/3/5/5 minimum while physical depth stays optimal -- Run 8's MGR-blindness finding, inherited by the conditional policy.
- Entropy plateaus ~0.45 (conditional-policy signature, as in Runs 6-7); explained_variance ~0.78, between Run 6's 0.67 and the single-target ~1.0.

**Models**: `models/ibm_multi_bell/final.pt` (+ checkpoints at 10K intervals)
**Config**: `models/ibm_multi_bell/config.json`
**TensorBoard**: `logs/tensorboard/ibm_multi_bell/`

---

### Run 8d: `ibm_multi_bell_meta_noise` (IBM Capstone)

**Date**: 2026-06-10
**Goal**: Run 7's capstone in the native basis -- one policy, any Bell state, any noise regime, IBM gates. This completes the IBM track of Experiment 8.

#### Pre-experiment analysis (minimal circuits under meta-noise extremes)

| Regime | Φ targets | Ψ targets |
|---|---|---|
| Worst case (all channels maxed) | 0.9159 | 0.8676 |
| Midpoint rates | 0.9583 | 0.9336 |

Threshold **0.85** is reachable on every target even in the worst draw, with a deliberately thin Ψ margin (0.018) -- per Run 7's lesson, no slack for sloppy circuits.

| Parameter | Value | Change from Run 8c |
|---|---|---|
| meta_noise | **True** (Run 5 U-ranges) | Was False |
| completion_threshold | **0.85** | Was 0.95 |
| total_timesteps | **600K** | Was 500K |
| num_workers | 8 (wall-clock only) | Was 4 |

**Result**: **Full success** -- 100% completion on all four targets under per-episode randomized noise, every greedy circuit at minimal physical depth (2/2/4/4 pulses). Mixed greedy eval: 100%, F_end = 0.943 +/- 0.030, mean length 5.1.

Per-target episode length / completion over training:

| Step | Entropy | \|Φ+⟩ | \|Φ-⟩ | \|Ψ+⟩ | \|Ψ-⟩ |
|---|---|---|---|---|---|
| 2K | 2.94 | 42.5 / 25% | 44.8 / 17% | 47.6 / 8% | 50.0 / 0% |
| 75K | 2.59 | 17.5 / 81% | 16.3 / 80% | 50.0 / **0%** | 44.6 / 20% |
| 151K | 2.11 | 8.2 / 97% | 10.0 / 91% | 17.3 / 83% | 25.8 / 65% |
| 200K | 0.60 | 4.2 / 100% | 4.4 / 100% | 7.4 / 98% | 8.2 / 97% |
| 301K | 0.23 | 4.0 / 100% | 4.0 / 100% | 6.1 / 100% | 6.3 / 100% |
| 600K | 0.24 | 4.0 / 100% | 4.0 / 100% | 6.0 / 100% | 6.6 / 99% |

Note the transient Ψ+ collapse at ~75K (0% completion) while the Φ policy dominated, before the conditional structure separated the targets -- the only non-monotonic stretch in the project's training curves.

#### Greedy circuits (meta-noise eval, 5 episodes per target)

| Target | Circuit | Physical | F at termination |
|---|---|---|---|
| \|Φ+⟩ | SX(Q1) → CX(1→0) → Rz(π/4)(Q0) → Rz(π/4)(Q1) | 2 (optimal) | 0.968 +/- 0.008 |
| \|Φ-⟩ | SX(Q1) → CX(1→0) → Rz(-3π/4)(Q1) → Rz(π/4)(Q0) | 2 (optimal) | 0.968 +/- 0.008 |
| \|Ψ+⟩ | SX(Q1) → CX(1→0) → SX(Q1)·SX(Q1) → Rz(-π/4)(Q1) ×2 | 4 (optimal) | 0.935 +/- 0.016 |
| \|Ψ-⟩ | SX(Q1) → CX(1→0) → SX(Q1)·SX(Q1) → Rz(3π/4)(Q1) → Rz(π/4)(Q0) | 4 (optimal) | 0.935 +/- 0.016 |

**Key findings**:
- **The policy learned phase arithmetic, not gate strings.** Each target's phase correction is a *different* two-angle composition -- π/4+π/4 split across both qubits (Φ+), -3π/4 + π/4 (Φ-), +3π/4 + π/4 (Ψ-) -- every pair summing to the required total relative phase (Rz contributions on either qubit add). Combined with Run 8c's sign-flip behavior, the agent demonstrably operates on the *sum* of rotation angles as the decision variable.
- **Termination fidelities sit on the predicted ceilings**: Φ 0.96 / Ψ 0.91-0.94 vs the midpoint-rate ceilings 0.958 / 0.934 from the pre-analysis.
- **No native-basis penalty on the capstone task**: 100% on all targets by ~200-300K steps, essentially Run 7b's wall (minimal depth by ~250K) despite 19 actions and deeper Ψ circuits.
- The tight threshold did its job: none of Run 7's alphabet-minimal drift (the failure mode Run 7b fixed); physical depth is minimal everywhere, with the usual one extra virtual action (split rotations are free).
- Entropy plateau ~0.22 (sharper than Run 7's ~0.45); explained_variance 0.83.

**Phase 3, IBM track: complete.** One small MLP, identical hyperparameters since Run 3, now compiles minimal-physical-depth, noise-ceiling-saturating, target-conditional circuits in a real device's native basis under randomized noise.

**Models**: `models/ibm_multi_bell_meta_noise/final.pt` (+ checkpoints at 10K intervals)
**Config**: `models/ibm_multi_bell_meta_noise/config.json`
**TensorBoard**: `logs/tensorboard/ibm_multi_bell_meta_noise/`

---

## Infrastructure: Phase 0 hardening (2026-07-23)

Not a run -- a rigor pass before Experiment 9. Motivation: every Run 1-8d
result was a single seed (42) evaluated on 5-20 greedy episodes, none of the
checkpoints backing the tables were committed, and noisy training paid a
per-step ODE-solve tax that made multi-seed sweeps expensive. Changes:

**Noise channel rewritten (9.4x faster, exact).** The collapse operators are
fixed within an episode and per-step evolution has no Hamiltonian, so the
Lindblad integration `mesolve` ran every step is one constant linear map.
`QuantumPrepEnv` now precomputes `exp(L*gate_time)` once per noise draw (16x16
superoperator) and applies it as a single matrix product per physical step.
Benchmarks (single env, WSL): fixed-noise 590 -> 5,576 steps/s (9.4x), IBM
noisy 1,403 -> 6,650 (4.7x), noiseless 4,911 -> 7,198 (dropped per-step
collapse-op rebuilding). Verified against `mesolve` to max deviation 6.9e-8
over mixed 5-step trajectories; the Run 4 ceiling regression (F=0.9834 for
H0->CNOT01) is pinned by a test. Note: the channel is *exact* where mesolve
was solver-tolerance-limited, so fidelities can differ from historical logs
at the ~1e-6 level.

**RNG hygiene.** The env previously seeded *global* numpy state and drew
meta-noise rates / targets from it -- vectorized workers could correlate, and
any library touching `np.random` perturbed the draw sequence. All draws now
come from gymnasium's per-env `self.np_random` (ctor seed applies at first
reset; unseeded envs decorrelate via OS entropy). `evaluate --seed` and the
`noise_analysis` Monte Carlo now plumb seeds into the env (trial i uses
seed+i). Consequence, stated plainly: bit-exact reproduction of the
historical seed-42 meta-noise draw sequences is no longer expected; the
documented results were re-anchored by regression tests and fresh sweeps
instead.

**Trainer portability.** `--device auto|cuda|cpu` replaces the unconditional
`.cuda()`; `--backend Multiprocessing|Serial` exposes PufferLib's in-process
backend, so training now runs on native Windows and CI machines (slower --
WSL + Multiprocessing remains the recommended path).

**Tests + CI.** The sanity script is now a pytest suite (27 tests, still
runnable as `python -m src.tests.test_environment`), extended with regression
anchors: propagator==mesolve equivalence, the 0.9834 fixed-noise ceiling,
brute-force minimal depths (textbook 2/3/3/4, IBM Bell 3 actions), and
seeding determinism/isolation. GitHub Actions runs two jobs: fast env tests
(qutip-only deps) and a CPU Serial smoke train + evaluate roundtrip -- the
PR #3 merge that silently lost work is the class of accident this catches.

**Multi-seed + model-selection tooling.**
- `python -m src.tools.seed_sweep --experiment <preset> --num_seeds N` trains
  N seeds (subprocess each, resumable), parses TensorBoard for
  steps-to-solve (first step the *sampled* training policy holds >=95%
  completion -- with constant ent_coef 0.05 it never logs 1.0), greedy-evals
  each final policy per target, and writes per-seed + median/IQR aggregates
  to `results/seed_sweeps/` (committed).
- `python -m src.tools.select_checkpoint --model_dir models/<run>` rolls out
  every checkpoint and writes `best.pt` ranked by worst-target completion,
  then worst-target fidelity, then depth. This operationalizes the Run 7
  lesson: `final.pt` there is strictly dominated by `checkpoint_159744.pt`,
  so "deploy the last checkpoint" is not a safe default.

**Repo policy.** The deployable artifacts are now committed (~550 KB total):
`models/*/final.pt` + `config.json` for all ten runs, the Run 7
`checkpoint_159744.pt` exception, and the three flat Phase 1 baselines
(`mlp_100k_*.pth`). Bulk checkpoint series and TensorBoard logs stay local.
Every documented result is now loadable from a clone.

**First sweep result: Run 3 configuration x 10 seeds.** `seed_sweep
--experiment noiseless_mgr --num_seeds 10` (seeds 101-110, 200 greedy
episodes each): **10/10 seeds converge to the optimal depth-2 circuit at
F=1.0000** with 100% completion; steps-to-solve median 18,432
[IQR 16,384-18,432], zero unconverged -- the "solves in under 40K
timesteps" claim holds across seeds with ~2x margin. First-gate handedness
splits **7 Q1-first / 3 Q0-first**: the documented seed-dependence is now a
measured distribution instead of an anecdote. Table:
`results/seed_sweeps/noiseless_mgr.md`; per-seed finals committed under
`models/noiseless_mgr_s1xx/`.

---

## Phase 4 plan: a real compiler, not a 4-circuit lookup

v1 (Runs 1-8d) is a **reward-design testbed**. Every 2-qubit Bell target is solved by `noise_analysis` in milliseconds, and a 4-target policy can be a lookup table. The scientific value there is the failure modes (lazy agent, threshold-as-regularizer, MGR-blind splitting, final-checkpoint drift), not compiler performance. See `results/bell_baselines.md`: exhaustive search finds every textbook Bell circuit in 32 ms.

v2 (`src/stabilizer/`) is the project that can actually use a GPU and make a quantum claim: **device-constrained stabilizer-state synthesis**. For n qubits there are `|Stab_n| = 2^n ∏_k (2^k+1)` targets (60 / 1,080 / 36,720 / 2,423,520 for n=2..5). The policy is trained on a 90% partition of state space and evaluated on the held-out 10%, against an exact min-CX oracle (n≤5), Qiskit Clifford synthesis+routing, and GPU beam search with the same shaping potential. That cannot collapse to four memorized circuits.

```
Phase 1-3 (complete): 2-qubit Bell testbed (MGR, noise, IBM native)
Phase 4a (done):     hygiene -- LICENSE, honest IBM pulse count, Bell baselines
Phase 4b (done):     GPU tableau env, PPO, oracle, Qiskit/beam baselines
Phase 4c (done):     line4 held-out: 1000/1000 optimal CX, beats Qiskit
Phase 4d (done):     v1 threshold seed-sweep -- 0.80 alphabet-minimal; 0.875 depth-minimal
Phase 4e (in flight): sequential n=5 on the local 4080; rental for n=6–7 + noise policy
Phase 4f (in progress): README/whitepaper/results aligned with the above
```

### What v2 actually is

- **State**: batched stabilizer tableaux in PyTorch (Aaronson–Gottesman, no destabilizers). Canonical RREF is the observation; prefix-cut ranks are entanglement entropies (Fattal et al. 2004).
- **Task**: disentangle a random n-qubit stabilizer state to |0…0> on a coupling map. The preparation circuit is the reversed, gate-inverted episode (same CX count).
- **Actions**: {H, S, Sdg, X, Z} on every qubit, CX both ways on every device edge. Inverse of the previous gate is masked.
- **Reward**: −cost(gate) plus potential-based shaping (Ng et al. 1999) whose potential is an admissible CX lower bound from tree-cut + single-qubit entanglement. `shaping_gamma=1` so shaping telescopes and does not pay the policy to idle.
- **Noise-aware mode**: per-episode calibration (e1 per qubit, e2 per edge, log-uniform) in the observation; cost = −log(1−e) in units of a 1%-error CX. Exact output fidelity under that model is in `src/stabilizer/noise.py`.
- **Throughput** (consumer GPU, CUDA graphs): ~1e5 policy steps/s at 8192 envs on line4. This is the GPU-training story; v1's 3.6K-param PufferLib MLP is not.

GHZ is no longer a separate "Experiment 9": it is one state in Stab_3 (oracle: 2 CX on a line, 2 CX all-to-all). Scaling is "all stabilizer states on a device", not one named target.

### Phase 4c result: line4 (done)

Topology `line4` (4 qubits, 3 edges, 36,720 stabilizer states). Policy `models/v2/l4_sg1_fp32/final.pt` (60M steps, hidden 256, shaping_gamma=1, fp32). Held-out benchmark `results/v2/l4_sg1_fp32_benchmark.json`, 1000 uniform held-out states:

| Method | Success | Mean CX | vs exact oracle | vs Qiskit (exact labels) |
|---|---|---|---|---|
| Exact min-CX oracle | — | 3.20 | — | — |
| **RL greedy** | **100%** | **3.20** | **100% optimal, gap 0** | 82% fewer CX (mean −5.23) |
| RL best-of-16 | 100% | 3.20 | 100% optimal | same |
| Beam-64 (same heuristic, no learning) | 100% | 3.29 | 91% optimal | mean −5.12 |
| Qiskit synth+transpile opt=3, labels restored | 100% | 8.45 | 18% optimal | — |
| Qiskit, output permutation allowed | 100% | 4.79 | — | RL still 55% strictly fewer CX |

Every RL circuit re-simulates from |0> onto its target (`verify_failures: 0`). Qiskit is given several synthesis methods, SABRE vs identity layout, and several transpiler seeds; `cx_exact` adds an optimal SWAP sequence so the comparison is the same task (fixed qubit labels). The policy beats both its own unlearned search and the production Clifford stack on this device.

That is the claim v1 could not make.

Named targets on the same `l4_sg1_fp32` policy (`results/v2/showcase.md`): GHZ₄, path/star graph states, and a ring compiled onto a line are all CX-optimal (3, 3, 3, 4). `product_bells` (two disjoint Φ⁺) and `code_422_10` (= X₀X₁|GHZ⟩) are distinct 4-qubit states; logical |00⟩ of [[4,2,2]] with the usual Z_L is GHZ₄, so it is not a separate catalog entry.

### Phase 4d: v1 threshold as a distribution (5 seeds)

Run 7 vs 7b was a single seed. Five finished seeds (101–105), 100 greedy episodes/target:

| threshold | depth profile (5 seeds) | median worst-target comp | median mean F_end | notes |
|---|---|---|---|---|
| **0.80** (`mbmn_t80.md`) | **2/3/5/6 on 4/5 seeds** (1× 2/3/3/4) | 1.00 | 0.927 | alphabet-minimal Ψ dominates |
| 0.825 (`mbmn_t825.md`) | mixed (2× 2/3/3/4, 2× 2/3/5/6, 1× 2/3/3/6) | 0.93 | 0.920 | transition zone |
| 0.85 (`mbmn_t85.md`) | mixed (3× 2/3/3/4, 1× 2/3/5/6, 1× 2/3/5/4) | 0.99 | 0.937 | single-seed Run 7b does not reliably replicate |
| **0.875** (`mbmn_t875.md`) | **2/3/3/4 on 5/5 seeds** | **0.97** | **0.934** | depth-minimal sweet spot; Q0-first on 5/5 |
| 0.90 (`mbmn_t90.md`) | 2/3/3/4 on 5/5 seeds | 0.62 | 0.868 | threshold exceeds bad noise draws; completion collapses |

### Phase 4e: n=5 complete on the local 4080

All three n=5 topologies finished 150M steps (8192 envs, CUDA graphs) and hit **100.0% held-out CX-optimality** on the 1,024-target held-out eval set (`max_gap_cx = 0`):

| Run | Steps | Held-out success | Mean CX | Exact oracle | frac CX-optimal |
|---|---|---|---|---|---|
| `t5_sg1_amp` (IBM T, 5q) | 150M | **100%** (1024/1024) | 4.560 | 4.560 | **100.0%** (`max_gap = 0`) |
| `full5` (all-to-all, 5q) | 150M | **100%** (1024/1024) | 3.539 | 3.539 | **100.0%** (`max_gap = 0`) |
| `line5` (line, 5q) | 150M | **100%** (1024/1024) | 5.249 | 5.249 | **100.0%** (`max_gap = 0`) |

Nail, in order, once a slot frees:

1. Bake-off: `python -m src.stabilizer.benchmark --checkpoint models/v2/<run>/final.pt`
2. `full5_noise` / `h7_noise` -- calibration in the observation. Exact min-infidelity on the oracle graph already detours a 20% coupler (1 CX → F=0.84 vs 3 CX → F=0.997, `results/v2/noise_compile.md`). t5 is a tree, so it is the wrong topology for routing. A trained policy that *reads* the calibration is the remaining GPU job.
3. Only if n=5 bake-off is near-optimal: `--preset h7` / `line6` (Qiskit is then the baseline)

Commands: `scripts/gpu_jobs.sh`. A 24 GB card is plenty; n=8 with 16k envs is the first setting that might want more. **Run jobs sequentially on 12 GB.**

### Phase 4f: packaging

README leads with v2. Whitepaper roadmap matches Phases 1-4. Blog note: `docs/blog-v2-compiler.md`. Related work names the Clifford-synthesis and RL-compiling papers we are actually competing with. GitHub description is one sentence. The line4 benchmark JSON + `final.pt` are the deployable artifact.

---

## Planned Experiments (v1 leftover, deferred)

### Narrative Arc

Runs 1-8d remain the reward-design sequence. IonQ / Google native gate sets and a 2-qubit GHZ-in-density-matrix env are **not** the scaling path; v2 already covers n-qubit Clifford preparation on real coupling maps. Revisit vendor gate sets only after v2 noise-aware compilation works, and then as action-set plugins on the tableau env (Clifford generators of that ISA), not as a new QuTiP density-matrix rewrite.

```
Phase 1 (complete): Architecture validation
Phase 2 (complete): Multi-target Bell generalization
Phase 3 (complete): IBM native 2-qubit track (ties the transpiler on pulses)
Phase 4 (in progress): Stabilizer-state compiler -- see above
```

---

### Experiment 8: Hardware-Native Gate Sets

**Status**: IBM track COMPLETE 2026-06-10 -- noiseless (Run 8), fixed noise (Run 8b), 4-target conditional (Run 8c), multi-Bell + meta-noise capstone (Run 8d). IonQ/Google native sets deferred; n-qubit scaling is Phase 4 stabilizer synthesis, not a QuTiP GHZ env.
**Goal**: Replace the textbook gate set with hardware-specific native gates.

Real quantum processors don't run {H, X, Z, CNOT}. Each vendor has a native gate set:

| Vendor | Native gates | Notes |
|---|---|---|
| IBM (Eagle/Heron) | √X (SX), Rz(θ), CX | Rz is virtual (zero-cost); SX and CX are physical. **Implemented.** |
| Google (Sycamore) | √iSWAP, Phased-XZ, CZ | Phased-XZ has 3 continuous params -- messiest to discretize. Future. |
| IonQ (trapped ion) | Rxx(θ) (Molmer-Sorensen), Rz, Ry | Single-param Rxx, all-to-all connectivity. Future. |

#### What's in place (env + tooling, 2026-06-10)

- **`gate_set` env parameter** (`"textbook"` default, `"ibm"`): the IBM set is 19 actions -- SX on each qubit, Rz(kπ/4) for the 7 nonzero multiples of π/4 on each qubit, CX both directions, Identity.
- **Virtual Rz**: on IBM hardware Rz is a software frame change with zero duration and zero error. The env honors this: Rz actions skip the per-step noise evolution entirely. Physical gates (SX, CX, Identity-as-idle) decohere as before.
- **Generalized action masking**: the old rule (block the previous action; valid only because every textbook gate is self-inverse) is replaced by inverse-aware masking. The env auto-detects, up to global phase, which action undoes which (`U_b·U_a ∝ I`): textbook behavior is unchanged ({a: a}), Rz(θ) masks Rz(-θ), and SX masks *nothing* -- repeating it is legal and useful (SX² = X).
- **`noise_analysis` generalized**: brute-force minimal-circuit search (iterative deepening over the gate set, respecting masking) replaces the hardcoded H→CNOT path; works for any gate set. Textbook regression reproduces the Run 4 ceiling exactly (0.9834, both H→CNOT variants).
- **Presets in `train.py`** -- one per completed run, so every documented result is reproducible with a single flag: `ibm_native` (Run 8), `ibm_noisy` (Run 8b), `ibm_multi_bell` (Run 8c), `ibm_multi_bell_meta_noise` (Run 8d). E.g. `python -m src.training.train --experiment ibm_native`.
- **Fidelity hardened for native gates**: smoke-testing the IBM set crashed a vectorized worker with NaNs inside `qutip.fidelity` -- its matrix square root is numerically fragile on pure-state (singular) density matrices once the set's irrational phases (π/4 rotations, SX) accumulate float drift over long random episodes. The env now computes F² = Tr(ρσ) directly whenever the target is pure (always true for the built-in targets): exact, faster (no per-step eigendecompositions), and NaN-free. The textbook set's ±1/√2 entries never triggered this, which is why 3M+ steps of Phase 1-2 training ran clean.

#### Pre-experiment analysis (`noise_analysis --gate_set ibm`, Run 4 noise rates)

| Metric | Value |
|---|---|
| Minimal Bell circuit | **3 actions, only 2 physical pulses** (6 variants) |
| Example | SX(Q0) → CX(0→1) → Rz(π/2) (either qubit), or Rz(π/2) between SX and CX |
| Noise ceiling | **0.9834 -- identical to textbook** (virtual Rz costs nothing) |
| Suggested threshold | 0.95 noiseless / 0.93 under Run 4 noise |

Two structural notes vs the original plan: (1) the transpiled textbook circuit `Rz(π/2) → SX → Rz(π/2) → CX` is not minimal in *actions* -- the leading Rz only adds a global phase on |00⟩, so 3 actions suffice -- but it already uses the minimal **2 physical pulses** (Rz is virtual). *Correction (2026-10):* an earlier version of this entry called that decomposition "4-physical-gate" and the README claimed the agent "beats the 3-pulse textbook decomposition"; both miscounted virtual Rz as physical. The agent matches the transpiler on physical cost; it does not beat it. (2) |Φ-⟩ costs the same action depth as |Φ+⟩ in the IBM basis (the final Rz just flips sign: +π/2 → Φ+, -π/2 → Φ-), unlike textbook where Φ- needs an extra Z -- though that Z is itself a virtual Rz(π) once transpiled, so the physical cost is equal in both bases.

Both pre-run watch items resolved by Run 8: convergence took ~100K steps (~2.5x Run 3's ~40K, as expected for 19 actions and a deeper optimum), and the agent avoids SX-loops unprompted even though masking no longer forbids repeats.

**Superseded by Phase 4**: n-qubit scaling and device connectivity live in `src/stabilizer/` (tableau + coupling maps), not a QuTiP GHZ env. IonQ/Google gate sets become Clifford generators on that env if they earn a run after noise-aware IBM-topology compilation works.

---

## Planned Demo Video (Manim Explainer)

**Status**: Approach decided 2026-06-09, not started.
**Decision**: Manim-style animated explainer, chosen over (a) screen-recording the pygame demo, (b) a headless matplotlib montage MP4, (c) an interactive web demo.

Story beats:
1. The problem: prepare the Bell state from |00⟩; the fidelity landscape is non-monotonic (0.5 → 0.25 → 1.0 along the optimal path)
2. The trap: absolute reward → lazy agent (Run 2 final policy as villain footage: Identity 99.5%)
3. The fix: Moving-Goalpost Reward + action masking, animated on the reward landscape
4. The learning: policy rollouts at successive training checkpoints (source TBD, see below)
5. The payoff: H→CNOT in 2 steps, F=1.000; same circuit survives fixed noise (F=0.983 ceiling) and domain-randomized noise

Prerequisites:
- ~~A rollout-extraction script (`evaluate.py`)~~ **DONE (2026-06-09)**: `python -m src.tools.evaluate --checkpoint <path> --json out.json` dumps per-step actions, gate probabilities, value estimates, fidelities, entanglement, and density matrices. Handles wrapped `.pt` and flat `.pth` checkpoints, greedy or sampled rollouts, `--noiseless` override.
- Mid-training checkpoint source: **DECIDED (2026-06-09) — Option C, both**: re-run `noiseless_mgr` with dense checkpoints (~5K interval) for the main learning arc, plus the existing `fixed_noise`/`meta_noise` checkpoints (7 each, ~26.6K apart) for a noise-robustness act. Four-act structure: the trap (Run 2 cameo) → the learning (noiseless snapshots) → mastery (F=1.0) → robustness under noise (F=0.983 / randomized)
  - ~~Noiseless re-run~~ **DONE (2026-06-09)**: see Run 3b — 16 checkpoints under `models/noiseless_mgr/`, transition window ~12K-43K steps captured
- Run 1 (Muon, ≈random) and Run 2 (lazy agent) final policies as failure-mode cameos — no retraining needed
- TensorBoard curves (entropy, episode length, completion rate) for a synced training-progress scrubber
- New dependency: `manim` (Community Edition) — not yet in requirements.txt

---

## Historical Runs (Pre-Overhaul)

25 historical training runs exist under `logs/tensorboard/` from earlier iterations of the codebase (August 2025). These used RNN policies, different observation spaces, and various hyperparameter sweeps. All exhibited flat fidelity (~0.5) due to insufficient observations and reward structure issues. Listed for reference:

```
quantum_prep/
quantum_prep_rnn_100k_no_noise/
quantum_prep_rnn_100k_no_noise_2/
quantum_prep_rnn_1M/
quantum_prep_rnn_250k_no_noise/
quantum_prep_rnn_250k_no_noise_1e-3_8192_8_42/
quantum_prep_rnn_250k_no_noise_3e-4/
quantum_prep_rnn_250k_no_noise_5e-4/
quantum_prep_rnn_250k_no_noise_7e-4/
quantum_prep_rnn_250k_no_noise_7e-4_16384/
quantum_prep_rnn_250k_no_noise_7e-4_16384_12/
quantum_prep_rnn_250k_no_noise_7e-4_4096/
quantum_prep_rnn_250k_no_noise_9e-4_16384_12/
quantum_prep_rnn_250k_no_noise_9e-4_16384_16/
quantum_prep_rnn_250k_no_noise_9e-4_8192_8/
quantum_prep_rnn_250k_no_noise_9e-4_8192_8_42/
quantum_prep_rnn_300k_no_noise_1e-3_8192_8_42_0.995_a/
quantum_prep_rnn_300k_no_noise_1e-3_8192_8_42_0.995_b/
quantum_prep_rnn_500k/
quantum_prep_rnn_500k_2/
quantum_prep_rnn_500k_no_noise_1e-3_8192_8_42/
quantum_prep_rnn_500k_no_noise_1e-3_8192_8_42_0.995/
quantum_prep_rnn_500k_no_noise_1e-3_8192_8_42_0.995_a/
```
