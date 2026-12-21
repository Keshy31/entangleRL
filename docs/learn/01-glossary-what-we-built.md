# Plain-English Glossary: What Is Already in EntangleRL

This reference explains every quantum computing and reinforcement learning concept currently used in this repository—no math background assumed. Each entry gives:

1. **The everyday analogy**
2. **What it actually means**
3. **Where it shows up in this codebase**

---

## Part 1: Quantum Computing Concepts

### Qubit, Superposition, and Entanglement (v1)
- **Analogy:** A classical bit is a light switch (off `0` or on `1`). A **qubit** is like a spinning coin: until you catch it (measure it), it has probabilities of landing heads or tails *plus* a hidden direction/angle (called **phase**) that affects how coins interfere when combined. **Entanglement** is two rigged coins that always agree (or always disagree) when caught, even though each individual coin looks 50/50 random on its own.
- **In this repo:** `src/environment/quantum_env.py` prepares 2-qubit **Bell states** (`|Φ+⟩`, `|Φ-⟩`, `|Ψ+⟩`, `|Ψ-⟩`)—the four simplest maximally entangled pairs.

### Pauli Expectations & Correlators (v1)
- **Analogy:** Imagine trying to tell whether two coins are rigged together by only looking at one coin at a time. Each coin looks 50/50 random—indistinguishable from two totally broken, noisy coins! To tell them apart, you have to measure *both coins together* and check if they match.
- **What it means:** Single-qubit Pauli measurements (`<X>`, `<Y>`, `<Z>`) describe each qubit on its own (its position on the **Bloch sphere**). Two-qubit **correlators** (`<XX>`, `<YY>`, `<ZZ>`, etc.) measure how the two qubits move together. Without those 9 correlators, the RL agent literally cannot tell a perfect Bell state apart from pure random garbage.
- **In this repo:** The 17-number observation vector in `src/environment/quantum_env.py` (6 single-qubit values + 9 correlators + fidelity + step).

### Density Matrix, Fidelity, and Noise / Decoherence (v1)
- **Analogy:** A clean photograph vs. a blurry, smudged photocopy.
- **What it means:**
  - Real quantum hardware is noisy—qubits leak energy (**amplitude damping**), lose their timing/phase (**dephasing**), or get randomly scrambled (**depolarizing**).
  - A **density matrix** is the math object that can represent both clean ("pure") states and noisy ("mixed") states.
  - **Fidelity** is a 0-to-1 score measuring how close your noisy state is to the exact target state (`1.0` = identical, `0.0` = completely unrelated).
- **In this repo:** `src/environment/quantum_env.py` simulates these noise channels using a precomputed matrix propagator (`exp(L * dt)`), and `src/tools/noise_analysis.py` computes the highest fidelity physically possible under a given noise level (the **noise ceiling**).

### Hardware-Native Gates & Virtual `Rz` (v1)
- **Analogy:** Writing a recipe in English ("dice an onion") vs. the exact physical moves a robot arm can actually execute.
- **What it means:** Textbooks use convenient gates like Hadamard (`H`), `X`, `Z`, and `CNOT` (`CX`). Real IBM quantum chips don't physically run `H` or `Z` directly—they run `SX` ($\sqrt{X}$, a half bit-flip), `CX`, and **`Rz` (Z-axis rotations)**. Even cooler: on IBM chips, `Rz` is **virtual**—instead of sending a physical microwave pulse to the qubit, the control computer just shifts its clock reference in software. That means `Rz` takes zero time and adds **zero noise**.
- **In this repo:** `gate_set="ibm"` in `src/environment/quantum_env.py` (Runs 8–8d in `EXPERIMENTS.md`).

---

### Clifford Gates & Stabilizer States (v2)
This is the big conceptual leap between `v1` and `v2`.

- **Analogy:** Imagine describing a circle. You could list the $(x, y)$ coordinates of a million points on the circle (huge and slow)—or you could just write one equation: $x^2 + y^2 = 1$ (tiny and exact).
- **What it means:**
  - Normally, simulating $n$ qubits requires tracking $2^n$ complex numbers. At 50 qubits, that's more memory than all computers on Earth.
  - However, if you restrict yourself to a special family of gates called **Clifford gates** (`H`, `S`, `S†`, `X`, `Z`, and `CX`), every state you can build from $|0\dots 0\rangle$ belongs to a special family called **stabilizer states**.
  - Instead of tracking $2^n$ amplitudes, you can describe any $n$-qubit stabilizer state completely by listing just **$n$ "rules" (stabilizer generators)**—Pauli strings like `+XX` and `+ZZ` that leave the state unchanged when applied to it.
  - Because of this shortcut (the **Gottesman–Knill theorem**), you can simulate stabilizer circuits *blazingly fast* on a normal GPU using simple bit operations.
  - Even though there's a fast shortcut, the number of distinct stabilizer states explodes fast: **60** (2 qubits), **1,080** (3 qubits), **36,720** (4 qubits), **2,423,520** (5 qubits).
- **Why they matter in real QC:** Stabilizer states include Bell states, GHZ states, graph/cluster states, and almost all **quantum error-correcting code** states.
- **In this repo:** All of `src/stabilizer/`.

### Stabilizer Tableau & Canonical Form / RREF (v2)
- **Analogy:** Two people can describe the exact same set of math equations in different orders (`x + y = 3, y = 1` vs. `x = 2, y = 1`). Putting them into a standard simplified form guarantees that *the same state always looks identical*.
- **What it means:**
  - A **tableau** (Aaronson & Gottesman, 2004) stores the $n$ stabilizer rules as tiny grids of `0`s and `1`s (`x`, `z`, and sign `r`).
  - **Canonicalization (RREF over GF(2))** is just Gaussian elimination using XOR (binary addition mod 2). It converts any valid set of rules for a state into one **unique fingerprint**.
  - That unique fingerprint lets us: (1) feed a consistent observation to the neural network, (2) check if two circuits built the exact same state, and (3) hash states into train vs. held-out test splits.
- **In this repo:** `canonicalize()` in `src/stabilizer/tableau.py`.

### Coupling Map / Topology (v2)
- **Analogy:** Flight routes between cities. Even if you want to connect Boston to Miami, if there's no direct flight, you have to route through a hub city.
- **What it means:** On a real quantum chip, qubits sit on a 2D surface and you can only run two-qubit gates (`CX`) between **physically wired neighbors**. That wiring diagram is the **coupling map** (or **topology**):
  - `line5`: 5 qubits in a straight chain (`0—1—2—3—4`). Hardest to route across.
  - `t5`: IBM's real 5-qubit T-shaped chip (`0—1—2` with `1—3—4` branching off).
  - `full5`: every qubit connected to every other qubit (like trapped-ion hardware).
  - `h7`: a 7-qubit H-shaped slice of IBM's heavy-hex chip layout.
- **Why this makes compiling hard:** Two-qubit `CX` gates are roughly 10× noisier than single-qubit gates. A good compiler prepares the exact target state using the **minimum number of `CX` gates** allowed by the chip's wiring.
- **In this repo:** `src/stabilizer/topology.py`.

### Entanglement Cuts (v2)
- **Analogy:** Cut a tangled ball of yarn in half with scissors and count how many strands you sliced through. You need at least that many "untangling moves" across the cut to separate the two halves.
- **What it means:** If you divide the chip into two halves (say qubits `{0, 1}` vs. `{2, 3, 4}`), the **entanglement entropy across that cut** (measured in **ebits**) tells you how strongly the two halves are linked. A single `CX` gate crossing that cut can change the entanglement by at most `1` ebit. So adding up the cut entropies gives a **guaranteed minimum number of `CX` gates** still needed to disentangle the state!
- **In this repo:** `cut_entropies()` in `src/stabilizer/tableau.py` and `_features()` in `src/stabilizer/env.py`.

### Disentangling Backwards = Preparing Forwards (v2)
- **Analogy:** Solving a Rubik's cube from a scrambled state, then recording your moves in reverse to get instructions for *creating* that exact scramble from a solved cube.
- **What it means:** Instead of asking the RL agent to start from $|0\dots 0\rangle$ and aim for one of 2.4 million different targets, `v2` starts the agent at the target state and asks it to **disentangle it back to $|0\dots 0\rangle$**. Because every quantum gate is reversible, playing the agent's episode backwards (and swapping `S` with `S†`) gives a valid preparation circuit with the exact same `CX` count.
- **In this repo:** `prep_circuit()` and `verify_prep()` in `src/stabilizer/evaluate.py`.

### Pauli-Twirl Noise & ESP (v2)
- **Analogy:**
  - **ESP (Estimated Success Probability)** is like multiplying the chance each step of a relay race doesn't drop the baton: $(1 - e_1)(1 - e_2)\cdots$. It assumes *any* error ruins the result.
  - **Exact Pauli-twirl fidelity** also accounts for "lucky errors"—in quantum mechanics, sometimes an error happens to be one of the state's own symmetries (it commutes with the stabilizers), so it doesn't actually hurt the final state!
- **In this repo:** `src/stabilizer/noise.py` computes both exact fidelity and ESP without needing slow Monte Carlo sampling.

---

## Part 2: Reinforcement Learning Concepts

### Policy (Actor) and Value Function (Critic)
- **Analogy:** Imagine learning chess with a coach.
  - The **Actor (Policy)** is the player choosing the next move: given the current board, it outputs probabilities for each legal gate.
  - The **Critic (Value Function)** is the scorekeeper guessing *"from this board position, what total score do I expect to end up with?"*
- **In this repo:** `ActorCritic` in `src/stabilizer/policy.py` (and `pufferlib.models.Default` in `v1`).

### PPO (Proximal Policy Optimization)
- **Analogy:** Learning a sport by making small, steady tweaks to your swing instead of wildly reinventing your form after one lucky or unlucky shot.
- **What it means:** PPO is the workhorse RL algorithm used across both `v1` and `v2`. It collects batches of trial episodes, asks which actions turned out better than the Critic expected (called **advantage**), nudges the Actor toward those actions, and **clips** the update size so a single noisy batch can't wreck the network.
- **In this repo:** PufferLib's `PuffeRL` in `src/training/train.py` (`v1`), and our own clean ~100-line GPU PPO loop in `src/stabilizer/train.py` (`v2`).

### The Lazy-Agent Trap & Non-Monotonic Landscapes (v1)
- **Analogy:** You're standing on a small hill (height 50m) and want to reach a mountain peak (height 100m), but to get there you first have to walk down into a valley (height 25m). If someone pays you every minute based on your *current altitude*, you will just sit on the 50m hill forever.
- **What happened in Run 2:** Starting state $|00\rangle$ already has `0.5` fidelity with the Bell state $|\Phi^+\rangle$. Applying the optimal first gate (`H`) *drops* fidelity to `0.25` before `CNOT` jumps it to `1.0`. Under a naive fidelity reward, the agent learned to pick `Identity` (do nothing) 99.5% of the time.

### Moving-Goalpost Reward (MGR) & Action Masking (v1)
- **Analogy:** Only getting paid when you beat your *personal best* altitude, and having a rule that forbids stepping immediately back onto the stone you just left.
- **What it means:**
  - **MGR** tracks the highest fidelity achieved so far in the episode (`F_max`) and only pays when you set a new record; standing still gives `-0.01`.
  - **Action masking** blocks the exact inverse of the gate you just played (e.g., no `H` right after `H`, no `Rz(-π/4)` right after `Rz(+π/4)`).
- **Its hidden flaw (why `v2` replaced it):** MGR doesn't punish extra gates as long as each one slightly raises fidelity (so in Run 8 the agent split `Rz(π/2)` into two `Rz(π/4)` gates for free).

### Potential-Based Reward Shaping & Admissible Lower Bounds (v2)
- **Analogy:** Playing "Hot and Cold" while searching for treasure—except mathematically rigged so the hints can *never* trick you into walking in circles to farm hint points.
- **What it means:**
  - In `v2`, every `CX` gate costs `-1.0` and every 1-qubit gate costs `-0.01`. If you *only* gave that penalty, a random beginner agent would wander aimlessly and almost never reach $|0\dots 0\rangle$.
  - So we add a **potential function** $\Phi(s)$ that estimates how much work is left (using the entanglement cuts above). On each step, the agent gets rewarded for *reducing* the remaining work: $\Phi(s') - \Phi(s)$.
  - A famous RL theorem (Ng, Harada, & Russell, 1999) proves that this kind of difference-of-potentials reward **never changes which circuit is truly optimal**—because over a whole episode, all the intermediate $\Phi$ terms cancel out (telescope), leaving only the true total gate cost!
  - **Admissible lower bound** simply means our estimate never *overestimates* the true remaining `CX` count.
  - **Why `shaping_gamma=1` mattered:** Normally RL discounts future rewards by $\gamma = 0.99$. If you discount the shaping potential too, the math accidentally pays the agent a tiny amount just to *stall* with cheap 1-qubit gates instead of finishing! Setting `shaping_gamma=1` fixes that bug.
- **In this repo:** `src/stabilizer/env.py` lines 11–33 and line 386.

### Curriculum Learning (v2)
- **Analogy:** Giving a beginner 2-move Rubik's cube scrambles before handing them a fully scrambled cube.
- **What it means:** At the start of training, `v2` generates easy targets scrambled by only `4` random gates. Whenever the agent succeeds on $\ge 90\%$ of episodes, the trainer increases `scramble_max` until the agent is solving completely random 5-qubit states (`scramble_max = 250`).
- **In this repo:** `train()` in `src/stabilizer/train.py` lines 317–321.

### Held-Out Generalization, Exact Oracle, and Beam Search (v2)
- **Held-out split:** Like withholding 10% of exam questions from the study guide. `v2` hashes every state and permanently bans `10%` of the entire state space from training, then tests the trained agent *only* on states it has never seen.
- **Exact Oracle (0–1 BFS):** A brute-force map of *every* state up to 5 qubits (2.4M states) that records the exact mathematically lowest `CX` count possible. "0–1 BFS" just means breadth-first search where 1-qubit gates have cost `0` and `CX` gates have cost `1`. Found in `src/stabilizer/oracle.py`.
- **Beam Search:** A classical (non-learning) search algorithm that tries all possible next gates, scores them using the *exact same* entanglement heuristic we gave RL, and keeps the top 64 most promising states at each depth. Comparing RL against Beam-64 proves that PPO actually learned smarter strategy than the hand-written heuristic alone (`src/stabilizer/baselines.py`).

### CUDA Graphs (v2)
- **Analogy:** Instead of a manager walking over to the factory floor 200 times per second to hand out tiny one-line instructions, you record the whole checklist once and press "replay."
- **What it means:** Stepping 8,192 small quantum tableaux launches hundreds of tiny GPU operations per step. Normally Python spends more time *launching* GPU work than the GPU spends *doing* it. Capturing the step as a **CUDA graph** lets the GPU replay the entire rollout loop at ~100,000 steps per second (`src/stabilizer/env.py` and `Rollout` in `src/stabilizer/train.py`).
