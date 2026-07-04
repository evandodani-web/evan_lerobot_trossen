#!/usr/bin/env python
"""Plot joint torque (external-effort) data from a LeRobot dataset parquet file.

The bimanual WidowX dataset stores a 28-dim ``observation.state`` per frame:
each arm contributes 7 joint positions (``.pos``) followed by 7 external-effort
channels (``.ext_eff``). The ``.ext_eff`` channels are the joint torques, so we
locate them by name from ``meta/info.json`` rather than hard-coding indices.

Usage:
    python tools/plot_joint_torque.py --episode 0
    python tools/plot_joint_torque.py --episode 3 --output /tmp/torque_ep3.png
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render to file, no display needed
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_DATASET = os.path.expanduser(
    "~/.cache/huggingface/lerobot/datasets/trossen-bimanual-transfer-cube-external-effort-v2"
)


def load_state_feature_names(dataset_root: Path) -> list[str]:
    info = json.loads((dataset_root / "meta" / "info.json").read_text())
    return info["features"]["observation.state"]["names"]


def find_parquet(dataset_root: Path) -> Path:
    files = sorted(dataset_root.glob("data/**/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_root / 'data'}")
    return files[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="Dataset root directory")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to plot")
    parser.add_argument("--output", type=str, default=None, help="Output PNG path")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for the time axis")
    args = parser.parse_args()

    dataset_root = Path(args.dataset)
    state_names = load_state_feature_names(dataset_root)

    # Torque channels are the external-effort entries in observation.state.
    eff_idx = [i for i, name in enumerate(state_names) if name.endswith(".ext_eff")]
    if not eff_idx:
        raise ValueError("No '.ext_eff' channels found in observation.state — does this dataset record effort?")
    eff_names = [state_names[i] for i in eff_idx]

    parquet_path = find_parquet(dataset_root)
    df = pd.read_parquet(parquet_path, columns=["observation.state", "episode_index", "frame_index"])
    ep = df[df["episode_index"] == args.episode].sort_values("frame_index")
    if ep.empty:
        raise ValueError(f"Episode {args.episode} not found (dataset has episodes {sorted(df['episode_index'].unique())[:5]}...)")

    # Each observation.state cell is a length-28 array; stack into a [T, 28] matrix.
    states = pd.DataFrame(ep["observation.state"].tolist())
    t = ep["frame_index"].to_numpy() / args.fps

    def split_channels(side):
        joints = [(i, n) for i, n in zip(eff_idx, eff_names)
                  if n.startswith(side) and "carriage" not in n]
        carriage = [(i, n) for i, n in zip(eff_idx, eff_names)
                    if n.startswith(side) and "carriage" in n]
        return joints, carriage

    left_joints, left_carriage = split_channels("left_")
    right_joints, right_carriage = split_channels("right_")

    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)

    panels = [
        (axes[0], left_joints,   "Left arm — joints (ext. effort)"),
        (axes[1], left_carriage, "Left arm — gripper carriage (ext. effort)"),
        (axes[2], right_joints,  "Right arm — joints (ext. effort)"),
        (axes[3], right_carriage,"Right arm — gripper carriage (ext. effort)"),
    ]

    for ax, channels, title in panels:
        for col_idx, name in channels:
            label = name.replace("left_", "").replace("right_", "").replace(".ext_eff", "")
            ax.plot(t, states[col_idx], label=label, linewidth=1.0)
        ax.set_title(title)
        ax.set_ylabel("torque (N·m)" if "joints" in title else "effort (N)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=4, fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(
        f"Joint torque — {dataset_root.name}\nepisode {args.episode} ({len(ep)} frames)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    output = args.output or os.path.join(
        os.path.dirname(__file__), f"joint_torque_episode_{args.episode}.png"
    )
    fig.savefig(output, dpi=120)
    print(f"Saved plot to: {output}")
    print(f"Episode {args.episode}: {len(ep)} frames, {len(eff_idx)} torque channels")


if __name__ == "__main__":
    main()
