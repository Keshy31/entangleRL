# Plain-English Field Guide: Where EntangleRL Can Go Next

This guide explains—without assuming any background—every topic behind the four possible next directions for EntangleRL. Use it to decide what sounds genuinely interesting to learn next.

---

## Direction 1: Building a "Glass-Box" Visualizer for `v2`

**The problem right now:** `v1` had Bloch spheres and Manim animations, so you could *see* what the agent was doing. `v2` solves 2.4 million 5-qubit states optimally, but only prints numbers to a terminal.

### Key Concepts You Would Learn

- **Interpretability ("Black Box" vs. "Glass Box"):**
  - A **black box** gives you an answer (`3 CX gates`) without showing *why*.
  - A **glass box** lets you peek inside the agent's head at every step: Which gates did it seriously consider? How confident was it? What did its Critic predict the remaining cost would be?
- **Value Function Calibration ($V(s)$ vs. Truth):**
  - Because we have the exact oracle for $n \le 5$, we know the *true* minimum `CX` count from any state.
  - Comparing the Critic's guess $V(s)$ against the true oracle value shows you *what the neural network actually learned*—and reveals the exact tricky states where our hand-crafted entanglement heuristic was fooled, yet the neural net saw the shortcut.
- **Visualizing Multi-Qubit Stabilizer States:**
  - Bloch spheres only work well for 1 or 2 qubits. For 4–5 qubits, quantum physicists visualize states using **stabilizer generator tables**, **entanglement graphs** (drawing qubits as dots and entanglement as lines between them), and **circuit diagrams** showing how gates propagate across a physical chip map.

**Why this is cool & useful:** You immediately understand *your own* best result (`v2`), and you end up with an interactive visual demo anyone can understand in 30 seconds.

---

## Direction 2: Exploring New Quantum Computing Frontiers

Right now you've learned two slices of quantum computing: **2-qubit density matrices** (`v1`) and **Clifford / stabilizer circuits** (`v2`). Here are the two biggest real-world quantum topics sitting right next door.

### Path 2A: Fault-Tolerant Quantum Error Correction (QEC)

- **What is Quantum Error Correction?**
  - **Analogy:** Sending an important message over a staticky phone line by saying *"Yes, yes, yes"* instead of *"Yes."* Even if one word gets garbled, the listener recovers the right answer.
  - Real qubits are way too noisy to run long quantum algorithms directly. So instead of storing data in 1 physical qubit, we spread **1 "logical" qubit** across many physical qubits—for example:
    - The **`[[4,2,2]]` code**: encodes 2 logical qubits into 4 physical qubits (detects any single error).
    - The **5-qubit code (`[[5,1,3]]`)**: the smallest code that can *correct* any single-qubit error. (Your `v2` agent already compiles its $|0\rangle_L$ state in `results/v2/t5_showcase.md`!)
    - The **7-qubit Steane code (`[[7,1,3]]`)**: one of the most famous QEC codes, fitting naturally on IBM's 7-qubit `h7` layout.
- **What does "Fault-Tolerant State Preparation" mean?**
  - **Analogy:** Imagine building a fireproof house, except while you're hammering nails, a single dropped spark could blow up the whole frame before the fireproofing is finished.
  - An error-correcting code can fix *1* single-qubit error. If a single glitch happens *during* your preparation circuit, a `CX` gate can copy that glitch onto a second qubit—turning 1 fixable error into **2 unfixable errors**!
  - A circuit is **fault-tolerant** if no single mid-circuit glitch can spread into a fatal multi-qubit error.
- **What is a Flag Qubit?**
  - **Analogy:** A smoke detector. It doesn't put out the fire itself, but if a bad glitch occurs mid-circuit and starts spreading, the flag qubit flips from `0` to `1` so you know *"throw this attempt away and restart!"*
  - Adding 1 extra "flag" qubit lets you build tiny, fault-tolerant state-preparation circuits that would otherwise need way more qubits.

**Why this is cool & useful:** Fault-tolerant QEC state preparation is one of the hottest active research topics in quantum computing right now—and it reuses your exact `src/stabilizer/` engine because QEC codes *are* stabilizer states!

### Path 2B: Leaving the Clifford World (`Clifford + T` Synthesis)

- **Why aren't Clifford gates enough for a real quantum computer?**
  - **Analogy:** Clifford gates are like a calculator that can only add, subtract, and negate. Super fast and structured, but you can't do everything with them.
  - Because stabilizer circuits can be simulated fast on a classical laptop (remember `tableau.py`!), a quantum computer using *only* Clifford gates can **never** beat a classical computer.
- **What is the `T` Gate ("Magic")?**
  - Adding just **one** non-Clifford gate—the **$T$ gate** (a $45^\circ$ Z-rotation, $\pi/4$)—unlocks **universal quantum computation**. With `{H, S, CX, T}`, you can approximate *any* quantum algorithm in existence.
  - In real fault-tolerant quantum computers, Clifford gates are cheap, while `$T$` gates are **enormously expensive** (often requiring special "magic state factories" taking up most of the chip).
- **What is T-Count Optimization?**
  - Given a target quantum operation or state, find a circuit that builds it using the **fewest possible `T` gates**.

**Why this is cool & useful:** You learn *why* quantum computers actually get their power (non-Clifford "magic"), how universal gate sets work, and why general quantum compilation is fundamentally harder than stabilizer synthesis.

---

## Direction 3: Exploring New Reinforcement Learning Paradigms

Right now, every single model in this repo uses **one RL algorithm: vanilla PPO with a standard MLP** (a flat feed-forward neural network). Because your `v2` environment is super fast and has an exact oracle for $n \le 5$, it is an ideal playground for learning the rest of modern RL.

### 3A: Planning Ahead — MCTS & AlphaZero
- **Analogy:** A chess grandmaster playing **bullet chess** (pure gut instinct = a Policy network) vs. **classical chess** (using gut instinct *plus* calculating variations 5 moves ahead = **MCTS**).
- **What it means:**
  - Right now, our PPO policy looks at a state and immediately picks one gate. It never "thinks ahead" to test whether a move leads to a dead end.
  - **MCTS (Monte Carlo Tree Search)** builds a small lookahead tree of future gate sequences, guided by the Actor (which moves look promising) and the Critic (how good the resulting board looks).
  - **AlphaZero / Expert Iteration** closes the loop: you use MCTS to find *better* circuits than the raw neural net could find alone, then train the neural net to imitate MCTS's improved choices!
- **Why it matters here:** This is how you scale cleanly to larger chips ($n = 7\text{--}12$ qubits) without needing giant GPU clusters—and you learn the landmark algorithm behind AlphaGo, AlphaZero, and AlphaTensor.

### 3B: Graph Neural Networks (GNNs) — One Brain for Any Chip
- **Analogy:** Memorizing driving directions as a rigid list of street numbers for *one* city (an **MLP**) vs. knowing how to read *any* city's road map (a **GNN**).
- **What it means:**
  - Right now, `line5`, `t5`, and `full5` each need a completely separate trained network because the MLP expects a fixed-size flat vector welded to one specific chip layout.
  - A **Graph Neural Network (GNN)** treats qubits as **nodes** and physical couplers as **edges**, passing messages along the edges of whatever chip graph you hand it.
- **Why it matters here:** You can train *one* policy and test whether it works **zero-shot** on a brand-new chip layout (or even a different number of qubits!) it never trained on.

### 3C: Comparing RL Algorithm Families (DQN, SAC, GFlowNets)
If you want to understand the broader RL landscape beyond PPO, you can drop other algorithms onto the exact same `line4` environment and compare them side-by-side:
- **DQN (Deep Q-Network):** Instead of learning action probabilities directly (like PPO), it learns a score $Q(s, a)$ for every `(state, gate)` pair and picks the highest-scoring gate. Also learns **off-policy** (reuses old experiences from a replay buffer instead of throwing them away after each update like PPO does).
- **SAC (Soft Actor-Critic):** Like PPO + DQN's lovechild—off-policy and sample-efficient, with an automatic curiosity/entropy bonus so it doesn't collapse too early.
- **GFlowNets (Generative Flow Networks):** Normal RL tries to find *one* best circuit and collapses to it. A GFlowNet is trained to sample **many different** high-reward circuits in proportion to how good they are—super useful in quantum compiling when there are dozens of equally short circuits and you want to see the whole family of solutions!

---

## Direction 4: Interactive Noise-Aware Routing ("Contextual RL")

- **Analogy:** A GPS navigation app with live traffic. Normally the direct highway (`1 CX`) is fastest. But if there's a massive pileup on that road (`20%` gate error), taking a 3-road detour around it (`3 CX` on `0.1%`-error couplers) gets you there safely.
- **What is Contextual RL?**
  - Instead of training a policy for one fixed environment, you feed the **current environment conditions** (the chip's daily calibration: error rate of every qubit and every coupler) into the agent's observation.
  - The agent has to learn a *conditional* strategy: *"If coupler (0,1) is healthy, use it directly. If it's noisy today, route entanglement around it through qubit 2."*
- **What is already built:** `src/stabilizer/env.py` already supports `noise_aware=True` (passing calibration into the observation and pricing gates by `-log(1 - e)`), and `src/stabilizer/noise_compile.py` already proves the exact detour exists on `full3` (`F=0.840` direct vs. `F=0.997` detour). What's missing is training the policy on a cyclic chip (`full5_noise` / `ring5_noise`) and building a slider UI where you drag a coupler's error rate up and watch the agent reroute in real time.

---

## Quick Decision Guide: What Do You Want to Learn Next?

| If you want to learn... | Best Direction | Why |
|---|---|---|
| **How `v2` actually works** (stabilizers, critics, why RL beats search) | **1. Glass-Box Visualizer** | Turns what you already built into an interactive learning tool |
| **More Quantum Computing** (error correction, fault tolerance, magic/T-gates) | **2. QEC or Clifford+T** | Moves you beyond textbook Bell/stabilizer circuits into real QC research |
| **More Reinforcement Learning** (planning, GNNs, off-policy RL, GFlowNets) | **3. New RL Paradigms** | Uses your fast `v2` env as a clean lab to learn algorithms beyond PPO |
| **Real NISQ Hardware Tradeoffs** (calibration, adaptive routing, contextual RL) | **4. Interactive Noise Routing** | Finishes the coolest unfinished thread in `v2` with a visual payoff |
