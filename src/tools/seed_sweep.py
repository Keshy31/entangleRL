"""
Multi-seed training sweeps with aggregated statistics.

Every headline result in EXPERIMENTS.md is a single run of seed 42. This
tool turns a preset into a distribution: it trains N seeds (one subprocess
per seed, skipping seeds whose final.pt already exists), parses each run's
TensorBoard scalars for time-to-solve, rolls out each final policy
greedily, and writes per-seed plus aggregate statistics to
results/seed_sweeps/ (committed, unlike models/ and logs/).

Usage:
    python -m src.tools.seed_sweep --experiment noiseless_mgr --num_seeds 10
    python -m src.tools.seed_sweep --experiment multi_bell_meta_noise --num_seeds 5 --episodes 100
    python -m src.tools.seed_sweep --experiment noiseless_mgr --num_seeds 10 --skip_training
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from src.tools.evaluate import load_checkpoint
from src.tools.policy_eval import greedy_eval, handedness
from src.training.train import EXPERIMENT_PRESETS


def steps_to_solve(tb_dir, threshold=0.95, patience=2):
    """First global step where Env/episode_completed holds >= threshold for
    `patience` consecutive logged points; None if it never does.

    Env/episode_completed is the windowed mean over *training* episodes,
    i.e. the sampled (stochastic) policy -- with the constant ent_coef 0.05
    a fully converged run still shows ~0.97-0.99 here, never 1.0. The
    default 0.95 therefore means "the exploring policy completes 95% of
    episodes", a robust convergence marker; greedy quality is measured
    separately by the rollout stats."""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator)
    if not os.path.isdir(tb_dir):
        return None
    ea = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if "Env/episode_completed" not in ea.Tags().get("scalars", []):
        return None
    run_start, run_len = None, 0
    for ev in ea.Scalars("Env/episode_completed"):
        if ev.value >= threshold:
            if run_len == 0:
                run_start = ev.step
            run_len += 1
            if run_len >= patience:
                return int(run_start)
        else:
            run_len = 0
    return None


def train_seed(experiment, run_name, seed, overrides, force):
    final = os.path.join("models", run_name, "final.pt")
    if os.path.exists(final) and not force:
        print(f"  [{run_name}] final.pt exists -- skipping training")
        return True
    if force:
        shutil.rmtree(os.path.join("models", run_name), ignore_errors=True)
        shutil.rmtree(os.path.join("logs", "tensorboard", run_name),
                      ignore_errors=True)
    cmd = [sys.executable, "-m", "src.training.train",
           "--experiment", experiment, "--seed", str(seed),
           "--experiment_name", run_name]
    for key, val in overrides.items():
        if val is not None:
            cmd += [f"--{key}", str(val)]
    print(f"  [{run_name}] training (seed {seed}) ...")
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(f"  [{run_name}] FAILED (exit {proc.returncode})")
        return False
    print(f"  [{run_name}] done in {time.time() - t0:.0f}s")
    return True


def median_iqr(values):
    if not values:
        return None
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return {"median": float(q50), "q25": float(q25), "q75": float(q75)}


def fmt_mi(mi, as_int=False):
    if mi is None:
        return "n/a"
    fmt = (lambda v: f"{v:,.0f}") if as_int else (lambda v: f"{v:.3f}")
    return f"{fmt(mi['median'])} [{fmt(mi['q25'])}-{fmt(mi['q75'])}]"


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate an experiment preset across seeds",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--experiment", type=str, required=True,
                        choices=list(EXPERIMENT_PRESETS.keys()))
    parser.add_argument("--num_seeds", type=int, default=10)
    parser.add_argument("--base_seed", type=int, default=101)
    parser.add_argument("--episodes", type=int, default=200,
                        help="Greedy eval episodes per target per seed")
    parser.add_argument("--eval_seed", type=int, default=12345)
    parser.add_argument("--solve_threshold", type=float, default=0.95,
                        help="Training-time completion rate that counts as solved")
    parser.add_argument("--skip_training", action="store_true",
                        help="Only (re)run the analysis/aggregation pass")
    parser.add_argument("--force", action="store_true",
                        help="Retrain seeds even if final.pt exists")
    parser.add_argument("--total_timesteps", type=int, default=None,
                        help="Override preset timesteps (forwarded to train)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--backend", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--completion_threshold", type=float, default=None,
                        help="Override the preset's completion threshold")
    parser.add_argument("--name", type=str, default=None,
                        help="Run-name stem (default: the preset's experiment_name); "
                             "needed to keep threshold variants apart")
    args = parser.parse_args()

    preset_name = args.name or EXPERIMENT_PRESETS[args.experiment]["experiment_name"]
    seeds = list(range(args.base_seed, args.base_seed + args.num_seeds))
    overrides = {"total_timesteps": args.total_timesteps, "device": args.device,
                 "backend": args.backend, "num_workers": args.num_workers,
                 "completion_threshold": args.completion_threshold}

    print(f"{'=' * 70}")
    print(f"SEED SWEEP: {args.experiment} ({preset_name})")
    print(f"  seeds: {seeds}")
    print(f"  eval:  {args.episodes} greedy episodes/target, eval_seed {args.eval_seed}")
    print(f"{'=' * 70}")

    runs = []
    for seed in seeds:
        run_name = f"{preset_name}_s{seed}"
        if args.skip_training or train_seed(args.experiment, run_name, seed,
                                            overrides, args.force):
            runs.append((seed, run_name))

    print(f"\n--- Greedy evaluation ---")
    records = []
    for seed, run_name in runs:
        final = os.path.join("models", run_name, "final.pt")
        if not os.path.exists(final):
            print(f"  [{run_name}] no final.pt -- skipping analysis")
            continue
        state_dict, config = load_checkpoint(final)
        env_kwargs = config.get("env", {})
        hidden = config.get("train", {}).get("hidden_size", 128)
        result = greedy_eval(env_kwargs, state_dict, hidden_size=hidden,
                             episodes=args.episodes, eval_seed=args.eval_seed)
        tts = steps_to_solve(os.path.join("logs", "tensorboard", run_name),
                             threshold=args.solve_threshold)
        first_target = next(iter(result["per_target"].values()))
        rec = {
            "seed": seed,
            "run_name": run_name,
            "steps_to_solve": tts,
            "handedness": handedness(first_target["modal_circuit"]),
            **result["overall"],
            "per_target": result["per_target"],
        }
        records.append(rec)
        tts_str = f"{tts:,}" if tts is not None else "never"
        print(f"  [{run_name}] steps_to_solve={tts_str}  "
              f"minComp={rec['min_completion']:.2f}  "
              f"meanF={rec['mean_final_fidelity']:.4f}  "
              f"depths={rec['depths']}  first_gate={rec['handedness']}")

    if not records:
        sys.exit("No completed runs to aggregate.")

    solved = [r["steps_to_solve"] for r in records
              if r["steps_to_solve"] is not None]
    aggregate = {
        "num_seeds_analyzed": len(records),
        "steps_to_solve": median_iqr(solved),
        "unconverged": len(records) - len(solved),
        "min_completion": median_iqr([r["min_completion"] for r in records]),
        "mean_final_fidelity": median_iqr(
            [r["mean_final_fidelity"] for r in records]),
        "depth_profiles": dict(Counter(r["depths"] for r in records)),
        "handedness": dict(Counter(r["handedness"] for r in records)),
    }

    payload = {
        "experiment": args.experiment,
        "preset_name": preset_name,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_seed": args.base_seed,
        "num_seeds": args.num_seeds,
        "episodes_per_target": args.episodes,
        "eval_seed": args.eval_seed,
        "total_timesteps_override": args.total_timesteps,
        "completion_threshold_override": args.completion_threshold,
        "seeds": records,
        "aggregate": aggregate,
    }

    out_dir = os.path.join("results", "seed_sweeps")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{preset_name}.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    md_path = os.path.join(out_dir, f"{preset_name}.md")
    with open(md_path, "w") as f:
        f.write(f"# Seed sweep: {preset_name}\n\n")
        f.write(f"Generated {payload['generated']} -- {len(records)} seeds "
                f"({args.base_seed}..{args.base_seed + args.num_seeds - 1}), "
                f"{args.episodes} greedy episodes/target.\n")
        if args.total_timesteps is not None:
            f.write(f"Timesteps override: {args.total_timesteps:,}.\n")
        if args.completion_threshold is not None:
            f.write(f"Completion threshold override: {args.completion_threshold}.\n")
        f.write("\n| seed | steps to solve | worst-target completion | "
                "mean F_end | depths | first gate |\n")
        f.write("|---:|---:|---:|---:|:--|:--|\n")
        for r in records:
            tts = f"{r['steps_to_solve']:,}" if r["steps_to_solve"] is not None else "never"
            f.write(f"| {r['seed']} | {tts} | {r['min_completion']:.2f} | "
                    f"{r['mean_final_fidelity']:.4f} | {r['depths']} | "
                    f"{r['handedness']} |\n")
        f.write(f"\n**Aggregate** -- steps-to-solve median "
                f"{fmt_mi(aggregate['steps_to_solve'], as_int=True)}"
                f" ({aggregate['unconverged']} unconverged); "
                f"worst-target completion {fmt_mi(aggregate['min_completion'])}; "
                f"mean F_end {fmt_mi(aggregate['mean_final_fidelity'])}; "
                f"depth profiles {aggregate['depth_profiles']}; "
                f"first-gate split {aggregate['handedness']}.\n")

    print(f"\n--- Aggregate over {len(records)} seeds ---")
    print(f"  steps_to_solve: {fmt_mi(aggregate['steps_to_solve'], as_int=True)}"
          f"  ({aggregate['unconverged']} unconverged)")
    print(f"  worst-target completion: {fmt_mi(aggregate['min_completion'])}")
    print(f"  mean F_end: {fmt_mi(aggregate['mean_final_fidelity'])}")
    print(f"  depth profiles: {aggregate['depth_profiles']}")
    print(f"  first-gate split: {aggregate['handedness']}")
    print(f"\nWrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
