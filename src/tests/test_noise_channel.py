"""
Regression tests for the precomputed noise channel.

The env applies per-step noise as a precomputed superoperator exp(L*t)
instead of integrating the Lindblad equation with mesolve every step. These
tests pin the two representations to each other and anchor the documented
fixed-noise ceiling (Run 4: F=0.9834 for the optimal 2-gate circuit).
"""
import numpy as np
import qutip

from src.environment.quantum_env import QuantumPrepEnv

RATES = dict(amplitude_damping_rate=0.05, dephasing_rate=0.02,
             depolarizing_rate=0.01, thermal_occupation=0.05)


def test_propagator_matches_mesolve():
    env = QuantumPrepEnv(completion_threshold=1.0, **RATES)
    env.reset()
    rho = env.initial_state.copy()
    c_ops = env._collapse_ops()
    h_null = qutip.qzero(rho.dims[0])
    for a in [0, 6, 8, 2, 1]:  # H0, CNOT01, I, X0, H1 -- nothing masked
        env.step(a)
        gate = env._gate_map[a]
        rho = gate * rho * gate.dag()
        rho = qutip.mesolve(h_null, rho, [0, env.gate_time],
                            c_ops, e_ops=[]).states[-1]
    diff = np.abs(env.current_state.full() - rho.full()).max()
    assert diff < 1e-6, f"propagator diverged from mesolve by {diff:.2e}"
    env.close()


def test_fixed_noise_ceiling_regression():
    """H0 -> CNOT01 under the Run 4 rates sits on the documented 0.9834 ceiling."""
    env = QuantumPrepEnv(completion_threshold=1.0, amplitude_damping_rate=0.05,
                         dephasing_rate=0.02, depolarizing_rate=0.01)
    env.reset()
    for a in (0, 6):
        _, _, _, _, info = env.step(a)
    assert abs(info["fidelity"] - 0.9834) < 1e-3, (
        f"fixed-noise ceiling moved: {info['fidelity']:.6f}")
    env.close()


def test_noiseless_env_has_no_propagator():
    env = QuantumPrepEnv()
    assert env._noise_propagator is None
    env.reset()
    for a in (0, 6):
        _, _, _, _, info = env.step(a)
    assert info["fidelity"] > 1.0 - 1e-9
    env.close()


def test_meta_noise_rebuilds_propagator_per_episode():
    env = QuantumPrepEnv(meta_noise=True, seed=3)
    env.reset()
    p1 = env._noise_propagator.full().copy()
    env.reset()
    p2 = env._noise_propagator.full().copy()
    assert not np.allclose(p1, p2), "propagator must track resampled rates"
    env.close()
