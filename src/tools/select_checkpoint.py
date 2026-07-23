"""
Rank every checkpoint in a model dir by greedy-eval quality; write best.pt.

Run 7 documented final.pt being strictly dominated by checkpoint_159744
(deeper circuits, lower fidelity, 95% vs 100% completion) after 850K
further training steps -- so model selection cannot default to "last".
This tool rolls out every checkpoint greedily (per pinned target for
multi-target configs, under the config's noise), ranks by worst-target
completion, then worst-target mean fidelity, then mean episode length,
copies the winner to best.pt, and records the table in
results/checkpoint_selection/.

Usage:
    python -m src.tools.select_checkpoint --model_dir models/multi_bell_meta_noise
    python -m src.tools.select_checkpoint --model_dir models/ibm_multi_bell_meta_noise --episodes 100
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone

from src.tools.evaluate import load_checkpoint
from src.tools.policy_eval import greedy_eval


def checkpoint_paths(model_dir):
    paths = glob.glob(os.path.join(model_dir, "checkpoint_*.pt"))

    def step_of(p):
        m = re.search(r"checkpoint_(\d+)\.pt$", p)
        return int(m.group(1)) if m else -1

    paths.sort(key=step_of)
    final = os.path.join(model_dir, "final.pt")
    if os.path.exists(final):
        paths.append(final)
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate all checkpoints in a model dir and write best.pt",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=50,
                        help="Greedy eval episodes per target per checkpoint")
    parser.add_argument("--eval_seed", type=int, default=12345)
    args = parser.parse_args()

    paths = checkpoint_paths(args.model_dir)
    if not paths:
        sys.exit(f"No checkpoints found in {args.model_dir}")

    print(f"Evaluating {len(paths)} checkpoints in {args.model_dir} "
          f"({args.episodes} greedy episodes/target each)\n")

    rows = []
    for path in paths:
        state_dict, config = load_checkpoint(path)
        env_kwargs = config.get("env", {})
        hidden = config.get("train", {}).get("hidden_size", 128)
        result = greedy_eval(env_kwargs, state_dict, hidden_size=hidden,
                             episodes=args.episodes, eval_seed=args.eval_seed)
        o = result["overall"]
        rows.append({"checkpoint": os.path.basename(path), "path": path,
                     **o, "per_target": result["per_target"]})
        print(f"  {os.path.basename(path):>22}:  "
              f"minComp={o['min_completion']:.2f}  "
              f"minF={o['min_mean_final_fidelity']:.4f}  "
              f"len={o['mean_length']:.2f}  depths={o['depths']}")

    best = max(rows, key=lambda r: (r["min_completion"],
                                    r["min_mean_final_fidelity"],
                                    -r["mean_length"]))
    best_path = os.path.join(args.model_dir, "best.pt")
    shutil.copy2(best["path"], best_path)

    print(f"\nBest checkpoint: {best['checkpoint']}  "
          f"(minComp={best['min_completion']:.2f}, "
          f"minF={best['min_mean_final_fidelity']:.4f}, "
          f"len={best['mean_length']:.2f})")
    print(f"Copied to {best_path}")
    if best["checkpoint"] != "final.pt":
        print("NOTE: final.pt is NOT the best checkpoint -- training past the "
              "best policy (the Run 7 failure mode). Deploy best.pt.")

    out_dir = os.path.join("results", "checkpoint_selection")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir, f"{os.path.basename(os.path.normpath(args.model_dir))}.json")
    with open(out_path, "w") as f:
        json.dump({
            "model_dir": args.model_dir,
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "episodes_per_target": args.episodes,
            "eval_seed": args.eval_seed,
            "best": best["checkpoint"],
            "checkpoints": [{k: v for k, v in r.items() if k != "path"}
                            for r in rows],
        }, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
