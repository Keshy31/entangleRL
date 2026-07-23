"""
Shared greedy-evaluation helpers for seed_sweep and select_checkpoint.

Rolls out a policy state dict greedily against the environment described by
a checkpoint config (per fixed target for multi-target configs, under the
config's noise) and summarizes completion, fidelity, and circuit statistics.
"""
from collections import Counter

import numpy as np
import pufferlib.emulation
import pufferlib.models

from src.environment.quantum_env import QuantumPrepEnv
from src.tools.evaluate import rollout_episode


def _summarize(episodes):
    f_end = np.array([e["final_fidelity"] for e in episodes])
    comp = np.array([float(e["completed"]) for e in episodes])
    lens = np.array([e["length"] for e in episodes])
    circuits = Counter(
        tuple(s["gate"] for s in e["steps"] if s["gate"] is not None)
        for e in episodes
    )
    modal_circuit, modal_count = circuits.most_common(1)[0]
    return {
        "episodes": len(episodes),
        "completion": float(comp.mean()),
        "mean_final_fidelity": float(f_end.mean()),
        "std_final_fidelity": float(f_end.std()),
        "mean_length": float(lens.mean()),
        "modal_circuit": list(modal_circuit),
        "modal_circuit_share": modal_count / len(episodes),
        "modal_depth": len(modal_circuit),
        "num_distinct_circuits": len(circuits),
    }


def greedy_eval(env_kwargs, state_dict, hidden_size=128, episodes=100,
                eval_seed=12345):
    """Greedy rollouts of a policy; returns per-target and overall metrics.

    Multi-target configs are evaluated per pinned target so worst-target
    statistics are visible (mean-over-random-targets hides a weak target).
    """
    env_kwargs = dict(env_kwargs)
    multi = env_kwargs.get("multi_target", False)
    target_indices = list(range(4)) if multi else [None]
    rng = np.random.default_rng(eval_seed)

    per_target = {}
    for idx in target_indices:
        kwargs = dict(env_kwargs)
        if idx is not None:
            kwargs["fixed_target_index"] = idx
        raw = QuantumPrepEnv(**kwargs, seed=eval_seed + (idx or 0))
        env = pufferlib.emulation.GymnasiumPufferEnv(raw)
        policy = pufferlib.models.Default(env=env, hidden_size=hidden_size)
        policy.load_state_dict(state_dict)
        policy.eval()
        eps = [rollout_episode(env, policy, sample=False, rng=rng)
               for _ in range(episodes)]
        name = raw.target_names[idx] if idx is not None else "single"
        per_target[name] = _summarize(eps)
        env.close()

    overall = {
        "min_completion": min(t["completion"] for t in per_target.values()),
        "min_mean_final_fidelity": min(t["mean_final_fidelity"]
                                       for t in per_target.values()),
        "mean_completion": float(np.mean([t["completion"]
                                          for t in per_target.values()])),
        "mean_final_fidelity": float(np.mean([t["mean_final_fidelity"]
                                              for t in per_target.values()])),
        "mean_length": float(np.mean([t["mean_length"]
                                      for t in per_target.values()])),
        "depths": "/".join(str(t["modal_depth"]) for t in per_target.values()),
    }
    return {"per_target": per_target, "overall": overall}


def handedness(circuit):
    """Which qubit the first gate acts on ('Q0', 'Q1', or '?')."""
    if not circuit:
        return "?"
    first = circuit[0]
    for tag in ("Q0", "Q1"):
        if tag in first:
            return tag
    return "?"
