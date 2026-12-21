"""Print the latest value of a few scalars for TensorBoard runs matching a prefix.

Usage: python -m src.tools.tb_progress logs/tensorboard mbmn_ [tag ...]
"""
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    root, prefix = sys.argv[1], sys.argv[2]
    tags = sys.argv[3:] or ["Performance/SPS", "Env/episode_completed", "Env/episode_length"]
    for run in sorted(d for d in os.listdir(root) if d.startswith(prefix)):
        ea = EventAccumulator(os.path.join(root, run), size_guidance={"scalars": 0})
        ea.Reload()
        have = ea.Tags().get("scalars", [])
        parts = []
        for tag in tags:
            if tag in have:
                ev = ea.Scalars(tag)[-1]
                parts.append(f"{tag.split('/')[-1]}={ev.value:.3f}@{ev.step:,}")
        print(f"{run:28s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
