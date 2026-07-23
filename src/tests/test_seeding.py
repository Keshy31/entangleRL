"""
Determinism and isolation of the per-env RNG.

The env draws meta-noise rates and multi-target samples from gymnasium's
per-env self.np_random -- never the global numpy state -- so vectorized
workers stay decorrelated and seeded runs reproduce exactly.
"""
import numpy as np

from src.environment.quantum_env import QuantumPrepEnv


def draws(seed, n=5):
    env = QuantumPrepEnv(meta_noise=True, multi_target=True, seed=seed)
    out = []
    for _ in range(n):
        env.reset()
        out.append((env.amplitude_damping_rate, env.dephasing_rate,
                    env.target_index))
    env.close()
    return out


def test_same_seed_reproduces():
    assert draws(7) == draws(7)


def test_different_seeds_differ():
    assert draws(7) != draws(9)


def test_independent_of_global_numpy():
    np.random.seed(0)
    a = draws(5)
    np.random.seed(12345)
    b = draws(5)
    assert a == b, "env draws must not depend on global np.random state"


def test_reset_seed_overrides_constructor_seed():
    env = QuantumPrepEnv(meta_noise=True, seed=1)
    env.reset(seed=99)
    r1 = env.amplitude_damping_rate
    env.close()

    env2 = QuantumPrepEnv(meta_noise=True)
    env2.reset(seed=99)
    assert env2.amplitude_damping_rate == r1
    env2.close()


def test_unseeded_envs_decorrelate():
    a = QuantumPrepEnv(meta_noise=True)
    a.reset()
    b = QuantumPrepEnv(meta_noise=True)
    b.reset()
    assert a.amplitude_damping_rate != b.amplitude_damping_rate
    a.close()
    b.close()
