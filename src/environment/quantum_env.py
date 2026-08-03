import gymnasium
from gymnasium import spaces
import numpy as np
import qutip
import matplotlib.pyplot as plt
from qutip.visualization import matrix_histogram
from qutip import gates
from qutip import concurrence
import os
import warnings
from scipy.linalg import LinAlgWarning

class QuantumPrepEnv(gymnasium.Env):
    """
    Custom Gymnasium Environment for Quantum State Preparation.

    The agent applies quantum gates to transform |00> into a target state
    (default: Bell state) with maximum fidelity.

    Observation Space (all floats in [-1, 1]):
        Single-target (default, 17 floats):
            [0:6]  Single-qubit Pauli expectations: <X0>, <Y0>, <Z0>, <X1>, <Y1>, <Z1>
            [6:15] Two-qubit correlators: <XX>, <XY>, <XZ>, <YX>, <YY>, <YZ>, <ZX>, <ZY>, <ZZ>
            [15]   Current fidelity (squared)
            [16]   Normalized step count (current_step / max_steps)
        Multi-target (multi_target=True, 32 floats):
            [0:17]  Same as single-target
            [17:32] Target state's Pauli expectations (6 single-qubit + 9 correlators)

    Multi-target mode:
        At each reset() the target is sampled uniformly from the 4 Bell states
        {|Φ+>, |Φ->, |Ψ+>, |Ψ->} (or pinned via fixed_target_index). The agent
        must read the target block of the observation to choose the right
        circuit. Info gains per-step target_{name} one-hot flags and, on
        episode end, per-target keys: final_fidelity_{name},
        episode_completed_{name}, episode_length_{name}.

    Action Space: Discrete(len(gate set)), selected via gate_set:
        "textbook" (default, 9 actions):
            0: H on Q0,  1: H on Q1,  2: X on Q0,  3: X on Q1,
            4: Z on Q0,  5: Z on Q1,  6: CNOT(0->1), 7: CNOT(1->0), 8: Identity
        "ibm" (19 actions, Eagle/Heron native basis {SX, Rz(theta), CX}):
            0: SX on Q0,  1: SX on Q1,
            2-8:   Rz(theta) on Q0, theta in {pi/4, pi/2, 3pi/4, pi, -3pi/4, -pi/2, -pi/4}
            9-15:  Rz(theta) on Q1, same angles
            16: CX(0->1), 17: CX(1->0), 18: Identity
            Rz gates are *virtual* (zero-duration software frame changes on
            IBM hardware): they skip the per-step noise evolution.

    Reward (Moving-Goalpost + Completion Bonus):
        If F_t > F_max:  reward = F_t - F_max, then F_max = F_t
        Else:            reward = -0.01  (step penalty)
        If F_t > completion_threshold: reward += 5.0 (completion bonus, episode terminates)

    Dynamic Action Masking:
        After each gate, the single action that would exactly undo it (its
        inverse within the gate set, up to global phase) is masked. Every
        textbook gate is self-inverse (H²=X²=Z²=CNOT²=I²=I), so there the
        masked action is the previous action itself. For Rz(theta) the mask
        falls on Rz(-theta); gates whose inverse is not in the set (e.g. SX,
        since SX^dagger is not an action) leave nothing masked.

    Info dict:
        Per-step: fidelity, max_fidelity, steps, entanglement, episode_return,
        completed, action_mask, action_{i}_taken flags.
        On episode end only (terminated or truncated): final_fidelity,
        final_max_fidelity, episode_completed, episode_length, final_return.
        These are emitted once per episode so vectorized trainers aggregate
        them into true per-episode statistics; the per-step keys get diluted
        by reset and mid-episode frames (e.g. a perfect 2-step Bell episode
        time-averages to fidelity 0.583 = mean(0.5, 0.25, 1.0)).

    Episode ends when fidelity > completion_threshold (default 0.95) or max_steps reached.
    """
    metadata = {'render_modes': ['human'], 'render_fps': 4}

    # The 4 Bell states used in multi-target mode (QuTiP bell_state codes).
    TARGET_NAMES = ("phi_plus", "phi_minus", "psi_plus", "psi_minus")
    BELL_CODES = ("00", "01", "10", "11")

    def __init__(
        self,
        num_qubits=2,
        target_state=None,
        max_steps=50,
        render_mode=None,
        gate_set="textbook",
        gate_time=0.1,
        amplitude_damping_rate=0.0,
        dephasing_rate=0.0,
        depolarizing_rate=0.0,
        bit_flip_rate=0.0,
        thermal_occupation=0.0,
        meta_noise=False,
        completion_threshold=0.95,
        multi_target=False,
        fixed_target_index=None,
        seed=None,
    ):
        self.multi_target = multi_target
        self.fixed_target_index = fixed_target_index
        self.num_qubits = num_qubits
        self.gate_set = gate_set

        # --- Gate Maps (these define the action space) ---
        self._gate_map, self._gate_name_map, self._virtual_actions = self._create_gate_maps()
        self._inverse_action = self._compute_inverse_actions()

        obs_dim = 32 if multi_target else 17
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(self._gate_map))

        # Seeding: a seed given here applies at the first reset() unless that
        # reset passes its own. All stochastic draws (meta-noise rates, target
        # sampling) use gymnasium's per-env self.np_random, never the global
        # numpy state -- vectorized workers stay decorrelated and library code
        # touching np.random cannot perturb an env's draws.
        self._init_seed = seed

        # Core environment parameters
        self.max_steps = max_steps
       
        # --- Noise Parameters ---
        self.gate_time = gate_time
        self.amplitude_damping_rate = amplitude_damping_rate
        self.dephasing_rate = dephasing_rate
        self.depolarizing_rate = depolarizing_rate
        self.bit_flip_rate = bit_flip_rate
        self.thermal_occupation = thermal_occupation  # n_th >=0; if >0, adds excitation to amplitude damping
        self.meta_noise = meta_noise
        self.completion_threshold = completion_threshold
       
        # --- Define Quantum States (as Density Matrices) ---
        # The initial state is |0...0> for the given number of qubits.
        initial_ket = qutip.tensor([qutip.basis(2, 0)] * self.num_qubits)
        self.initial_state = qutip.ket2dm(initial_ket)

        # Pauli operators are needed both for observations and (in multi-target
        # mode) for the precomputed target-state expectation vectors.
        self._build_pauli_operators()

        self.target_index = 0
        if self.multi_target:
            if self.num_qubits != 2:
                raise ValueError("multi_target mode is only defined for 2 qubits.")
            self.target_names = list(self.TARGET_NAMES)
            self.target_states = [
                qutip.ket2dm(qutip.bell_state(code)) for code in self.BELL_CODES
            ]
            self._target_paulis = [
                self._pauli_expectations(dm) for dm in self.target_states
            ]
            self.target_state = self.target_states[self.target_index]
        # The target state defaults to the Bell state |Φ+⟩ for 2 qubits.
        elif target_state is None:
            if self.num_qubits != 2:
                raise ValueError("Default target state is only defined for 2 qubits.")
            target_ket = qutip.bell_state('00')
            self.target_state = qutip.ket2dm(target_ket)
        else:
            # Ensure target is a density matrix
            self.target_state = target_state if target_state.isoper else qutip.ket2dm(target_state)

        # All built-in targets are pure, which lets fidelity be computed as a
        # plain trace (see _fidelity_sq). Detected once here.
        targets = self.target_states if self.multi_target else [self.target_state]
        self._target_pure = all(
            abs((t * t).tr().real - 1.0) < 1e-9 for t in targets
        )

        # Per-step noise channel, precomputed once per noise draw
        # (see _build_noise_propagator). None when noiseless.
        self._noise_propagator = self._build_noise_propagator()

        self.current_state = None
        self.current_step = None
        self.last_fidelity = None
        self.max_fidelity = None
        self.last_action = None
        self.episode_return = 0.0

        warnings.filterwarnings('ignore', category=LinAlgWarning)

        # --- Visualization ---
        self.render_mode = render_mode
        self.fig = None
        self.axes = None
        self.bloch = None
        if self.render_mode == "human":
            self.render_path = "renders"
            os.makedirs(self.render_path, exist_ok=True)
            self._initialize_plot()

    def _initialize_plot(self):
        """Initializes the plot for human rendering."""
        self.fig = plt.figure(figsize=(12, 5))
       
        # GridSpec for advanced layout
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1, 1])
        # Axes for the matrix histogram (must be 3D for view_init)
        ax1 = self.fig.add_subplot(gs[0], projection='3d')
       
        # Axes for the Bloch sphere (must be 3D)
        ax2 = self.fig.add_subplot(gs[1], projection='3d')
       
        self.axes = [ax1, ax2]
       
        # Create a single Bloch sphere instance to be reused
        self.bloch = qutip.Bloch(axes=self.axes[1])
        self.bloch.vector_color = ['r', 'g']
       
    def _create_gate_maps(self):
        """Creates the action-index -> (QuTiP gate, name) maps for the configured gate set.

        Returns (gate_map, gate_name_map, virtual_actions). Virtual actions
        model IBM's Rz: a software frame change with zero physical duration,
        so the per-step noise evolution is skipped when one is applied.
        """
        if self.num_qubits != 2:
            raise NotImplementedError("Gate map is only implemented for 2 qubits.")

        eye = qutip.qeye(2)
        # Two-qubit gates (shared by all gate sets)
        cnot_01 = gates.cnot()
        # To get CNOT with control=1 and target=0, we sandwich a standard
        # CNOT with SWAP gates.
        swap_gate = gates.swap()
        cnot_10 = swap_gate * cnot_01 * swap_gate
        identity = qutip.tensor(eye, eye)

        if self.gate_set == "textbook":
            h = gates.hadamard_transform()
            gate_map = {
                0: qutip.tensor(h, eye),
                1: qutip.tensor(eye, h),
                2: qutip.tensor(qutip.sigmax(), eye),
                3: qutip.tensor(eye, qutip.sigmax()),
                4: qutip.tensor(qutip.sigmaz(), eye),
                5: qutip.tensor(eye, qutip.sigmaz()),
                6: cnot_01, 7: cnot_10, 8: identity,
            }
            gate_name_map = {
                0: "Hadamard Q0",
                1: "Hadamard Q1",
                2: "Pauli-X Q0",
                3: "Pauli-X Q1",
                4: "Pauli-Z Q0",
                5: "Pauli-Z Q1",
                6: "CNOT (0->1)",
                7: "CNOT (1->0)",
                8: "Identity",
            }
            return gate_map, gate_name_map, frozenset()

        if self.gate_set == "ibm":
            # IBM Eagle/Heron native basis {SX, Rz(theta), CX}. SX and CX are
            # physical pulses; Rz is virtual (zero duration, zero error).
            # Angles are discretized to the nonzero multiples of pi/4.
            sx = qutip.Qobj(0.5 * np.array([[1 + 1j, 1 - 1j],
                                            [1 - 1j, 1 + 1j]]))

            def rz(theta):
                return qutip.Qobj(np.diag([np.exp(-1j * theta / 2),
                                           np.exp(1j * theta / 2)]))

            angle_labels = [
                (np.pi / 4, "pi/4"), (np.pi / 2, "pi/2"),
                (3 * np.pi / 4, "3pi/4"), (np.pi, "pi"),
                (-3 * np.pi / 4, "-3pi/4"), (-np.pi / 2, "-pi/2"),
                (-np.pi / 4, "-pi/4"),
            ]
            gate_map = {0: qutip.tensor(sx, eye), 1: qutip.tensor(eye, sx)}
            gate_name_map = {0: "SX Q0", 1: "SX Q1"}
            for q in (0, 1):
                for j, (theta, label) in enumerate(angle_labels):
                    a = 2 + q * len(angle_labels) + j
                    op = rz(theta)
                    gate_map[a] = qutip.tensor(op, eye) if q == 0 else qutip.tensor(eye, op)
                    gate_name_map[a] = f"Rz({label}) Q{q}"
            n = len(gate_map)
            gate_map[n], gate_name_map[n] = cnot_01, "CX (0->1)"
            gate_map[n + 1], gate_name_map[n + 1] = cnot_10, "CX (1->0)"
            gate_map[n + 2], gate_name_map[n + 2] = identity, "Identity"
            virtual = frozenset(
                a for a, name in gate_name_map.items() if name.startswith("Rz")
            )
            return gate_map, gate_name_map, virtual

        raise ValueError(
            f"Unknown gate_set {self.gate_set!r} (expected 'textbook' or 'ibm')")

    def _compute_inverse_actions(self):
        """For each action, find the in-set action that exactly undoes it, if any.

        Action b undoes action a when U_b @ U_a equals the identity up to a
        global phase (unobservable on density matrices). Every textbook gate
        is self-inverse, so there this reduces to {a: a}; in the IBM set
        Rz(theta) maps to Rz(-theta) and SX has no in-set inverse. Used for
        dynamic action masking.
        """
        mats = {a: g.full() for a, g in self._gate_map.items()}
        dim = next(iter(mats.values())).shape[0]
        eye = np.eye(dim)
        inverse = {}
        for a, u_a in mats.items():
            for b, u_b in mats.items():
                m = u_b @ u_a
                phase = m[0, 0]
                if abs(abs(phase) - 1.0) < 1e-9 and np.allclose(m, phase * eye, atol=1e-9):
                    inverse[a] = b
                    break
        return inverse


    def reset(self, seed=None, options=None):
        """Resets the environment for a new episode."""
        if seed is None:
            seed, self._init_seed = self._init_seed, None
        super().reset(seed=seed)
        if self.meta_noise:
            self.amplitude_damping_rate = float(self.np_random.uniform(0.0, 0.2))
            self.dephasing_rate = float(self.np_random.uniform(0.0, 0.1))
            self.depolarizing_rate = float(self.np_random.uniform(0.0, 0.05))
            self.bit_flip_rate = float(self.np_random.uniform(0.0, 0.05))
            self.thermal_occupation = float(self.np_random.uniform(0.0, 0.1))
            self._noise_propagator = self._build_noise_propagator()

        if self.multi_target:
            if self.fixed_target_index is not None:
                self.target_index = int(self.fixed_target_index)
            else:
                self.target_index = int(self.np_random.integers(len(self.target_states)))
            self.target_state = self.target_states[self.target_index]

        self.current_state = self.initial_state.copy()
        self.current_step = 0
        self.last_action = None
        self.episode_return = 0.0

        self.last_fidelity = self._fidelity_sq()
        self.max_fidelity = self.last_fidelity
       
        observation = self._get_obs()
        info = self._get_info()
       
        return observation, info
    
    def step(self, action):
        """Executes one time step by applying a quantum gate.

        Dynamic action masking: the action that would exactly undo the
        previous gate (its in-set inverse, up to global phase) is blocked.
        For self-inverse gates that is the previous action itself. We enforce
        this by skipping the gate application when the agent plays a blocked
        action, counting it as a wasted step.
        """
        blocked = None if self.last_action is None else self._inverse_action.get(self.last_action)
        apply_gate = (blocked is None) or (action != blocked)
        self.last_action = action

        if apply_gate:
            gate = self._gate_map[action]
            self.current_state = gate * self.current_state * gate.dag()
        # Virtual gates (IBM Rz frame changes) take zero physical time, so no
        # decoherence acts during them. Blocked/no-op steps still idle under
        # noise like any other wasted step.
        gate_is_virtual = apply_gate and action in self._virtual_actions
        if self._noise_propagator is not None and not gate_is_virtual:
            self.current_state = qutip.vector_to_operator(
                self._noise_propagator * qutip.operator_to_vector(self.current_state))
        self.current_step += 1
       
        # --- Moving-Goalpost Reward (MGR) ---
        current_fidelity = self._fidelity_sq()
        self.last_fidelity = current_fidelity

        if current_fidelity > self.max_fidelity:
            reward = current_fidelity - self.max_fidelity
            self.max_fidelity = current_fidelity
        else:
            reward = -0.01

        terminated = False
        if current_fidelity > self.completion_threshold:
            reward += 5.0
            terminated = True

        self.episode_return += reward
        truncated = self.current_step >= self.max_steps

        # --- Return values ---
        observation = self._get_obs()
        info = self._get_info(terminated=terminated)

        if terminated or truncated:
            info["final_fidelity"] = self.last_fidelity
            info["final_max_fidelity"] = self.max_fidelity
            info["episode_completed"] = 1.0 if terminated else 0.0
            info["episode_length"] = float(self.current_step)
            info["final_return"] = self.episode_return
            if self.multi_target:
                name = self.target_names[self.target_index]
                info[f"final_fidelity_{name}"] = self.last_fidelity
                info[f"episode_completed_{name}"] = 1.0 if terminated else 0.0
                info[f"episode_length_{name}"] = float(self.current_step)

        return observation, reward, terminated, truncated, info
    
    def _collapse_ops(self):
        """Collapse operators for the current noise rates (empty = noiseless)."""
        c_ops = []

        # Amplitude damping (and generalized if thermal_occupation > 0)
        if self.amplitude_damping_rate > 0:
            gamma = self.amplitude_damping_rate
            n_th = self.thermal_occupation
            for i in range(self.num_qubits):
                op_list_m = [qutip.qeye(2)] * self.num_qubits
                op_list_m[i] = qutip.sigmam()  # Decay (σ⁻)
                c_ops.append(np.sqrt(gamma * (1 + n_th)) * qutip.tensor(op_list_m))

                if n_th > 0:
                    op_list_p = [qutip.qeye(2)] * self.num_qubits
                    op_list_p[i] = qutip.sigmap()  # Excitation (σ⁺)
                    c_ops.append(np.sqrt(gamma * n_th) * qutip.tensor(op_list_p))

        # Dephasing
        if self.dephasing_rate > 0:
            gamma = self.dephasing_rate
            for i in range(self.num_qubits):
                op_list = [qutip.qeye(2)] * self.num_qubits
                op_list[i] = qutip.sigmaz()
                c_ops.append(np.sqrt(gamma / 2) * qutip.tensor(op_list))

        # Depolarizing (local per qubit)
        if self.depolarizing_rate > 0:
            gamma = self.depolarizing_rate
            for i in range(self.num_qubits):
                for pauli in [qutip.sigmax(), qutip.sigmay(), qutip.sigmaz()]:
                    op_list = [qutip.qeye(2)] * self.num_qubits
                    op_list[i] = pauli
                    c_ops.append(np.sqrt(gamma / 4) * qutip.tensor(op_list))

        # Bit flip (approximate)
        if self.bit_flip_rate > 0:
            gamma = self.bit_flip_rate
            for i in range(self.num_qubits):
                op_list = [qutip.qeye(2)] * self.num_qubits
                op_list[i] = qutip.sigmax()
                c_ops.append(np.sqrt(gamma / 2) * qutip.tensor(op_list))

        return c_ops

    def _build_noise_propagator(self):
        """Precompute the per-step noise channel exp(L*gate_time) as a superoperator.

        The collapse operators are fixed within an episode (meta-noise only
        resamples rates at reset) and the per-step evolution has no
        Hamiltonian, so the Lindblad integration mesolve used to run every
        step is one constant linear map on the density matrix. Computing
        exp(L*t) once per noise draw (a 16x16 matrix exponential for 2
        qubits) turns each noisy step into a single matrix product, and is
        exact where the ODE solve was tolerance-limited. Returns None when
        noiseless.
        """
        c_ops = self._collapse_ops()
        if not c_ops:
            return None
        h_null = qutip.qzero(self.initial_state.dims[0])
        liouv = qutip.liouvillian(h_null, c_ops)
        return (liouv * self.gate_time).expm()

    def _build_pauli_operators(self):
        """Pre-compute Pauli operators for observation (avoids per-step allocation)."""
        sx = qutip.sigmax()
        sy = qutip.sigmay()
        sz = qutip.sigmaz()
        eye = qutip.qeye(2)

        self._single_paulis = [
            qutip.tensor(sx, eye),  # X0
            qutip.tensor(sy, eye),  # Y0
            qutip.tensor(sz, eye),  # Z0
            qutip.tensor(eye, sx),  # X1
            qutip.tensor(eye, sy),  # Y1
            qutip.tensor(eye, sz),  # Z1
        ]

        paulis = [sx, sy, sz]
        self._two_qubit_paulis = []
        for p0 in paulis:
            for p1 in paulis:
                self._two_qubit_paulis.append(qutip.tensor(p0, p1))

    def _fidelity_sq(self):
        """Squared fidelity F^2 between the current state and the target.

        For a pure target sigma, F^2 = Tr(rho sigma) -- exact and free of
        qutip.fidelity's matrix square root, which can emit NaNs on
        numerically drifted singular (pure-state) density matrices (seen
        after long random circuits with the IBM gate set's irrational
        phases). The general Uhlmann formula is kept for mixed targets.
        """
        if self._target_pure:
            return float((self.current_state * self.target_state).tr().real)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LinAlgWarning)
            return qutip.fidelity(self.current_state, self.target_state) ** 2

    def _pauli_expectations(self, rho):
        """15-dim Pauli expectation vector (6 single-qubit + 9 correlators) for a state."""
        vals = np.empty(15, dtype=np.float32)
        for i, op in enumerate(self._single_paulis):
            vals[i] = (op * rho).tr().real
        for i, op in enumerate(self._two_qubit_paulis):
            vals[6 + i] = (op * rho).tr().real
        return vals

    def _get_obs(self):
        """Observation: current-state Paulis, fidelity, step (+ target Paulis in multi-target mode)."""
        obs = np.empty(self.observation_space.shape[0], dtype=np.float32)
        obs[0:15] = self._pauli_expectations(self.current_state)
        obs[15] = np.float32(self.last_fidelity)
        obs[16] = np.float32(self.current_step / self.max_steps)
        if self.multi_target:
            obs[17:32] = self._target_paulis[self.target_index]
        return obs
    
    def _get_info(self, terminated=False):
        """Returns auxiliary diagnostic information and dynamic action mask."""
        info = {
            "fidelity": self.last_fidelity,
            "max_fidelity": self.max_fidelity,
            "steps": self.current_step,
            "entanglement": concurrence(self.current_state),
            "episode_return": self.episode_return,
            "completed": 1.0 if terminated else 0.0,
        }

        if self.last_action is not None:
            for i in range(self.action_space.n):
                info[f"action_{i}_taken"] = 1.0 if self.last_action == i else 0.0

        if self.multi_target:
            for i, name in enumerate(self.target_names):
                info[f"target_{name}"] = 1.0 if i == self.target_index else 0.0

        mask = np.ones(self.action_space.n, dtype=bool)
        if self.last_action is not None:
            blocked = self._inverse_action.get(self.last_action)
            if blocked is not None:
                mask[blocked] = False
        info["action_mask"] = mask

        return info

    def render(self):
        """Renders the environment for human viewing."""
        if self.render_mode == 'human':
            if self.fig is None:
                self._initialize_plot()
            # --- 1. Plot Matrix Histogram ---
            self.axes[0].clear()
            matrix_histogram(self.current_state, ax=self.axes[0])
            self.axes[0].set_title("Current State Density Matrix")
            # --- 2. Plot Bloch Spheres ---
            self.bloch.clear()  # Clear previous states
           
            # Partial trace to get individual qubit states
            state_qbit0 = self.current_state.ptrace(0)
            state_qbit1 = self.current_state.ptrace(1)
           
            # Add new states to the sphere
            self.bloch.add_states([state_qbit0, state_qbit1])
            self.bloch.make_sphere() # Redraw the sphere
            self.axes[1].set_title("Bloch Spheres")
            # --- Update Titles and Draw ---
            self.fig.suptitle(
                f"Step: {self.current_step} | Fidelity: {self.last_fidelity:.4f}",
                fontsize=16
            )
           
            # Save the figure instead of showing it interactively
            save_path = os.path.join(self.render_path, f"step_{self.current_step}.png")
            self.fig.savefig(save_path)
    def close(self):
        """Cleans up any resources."""
        if self.fig is not None and plt.fignum_exists(self.fig.number):
            plt.ioff()
            plt.close(self.fig)