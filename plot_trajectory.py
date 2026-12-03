import argparse
from pathlib import Path

import numpy as np
import yaml


def load_run(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    root = config_path.parent
    seq = f"{int(cfg['sequence']):02d}"
    start, end = int(cfg["frame_start"]), int(cfg["frame_end"])
    images = root / cfg["images"] / "sequences" / seq
    csv_path = root / cfg.get("csv_path", "output.csv")
    pose_path = root / cfg["poses"] / "dataset" / "poses" / f"{seq}.txt"

    rows = np.atleast_1d(np.genfromtxt(csv_path, delimiter=",", names=True))
    poses = np.loadtxt(pose_path, ndmin=2).reshape(-1, 3, 4)

    if not 0 <= start <= end < len(poses):
        raise ValueError(f"Invalid frame range {start} through {end} for {pose_path}")
    if not np.array_equal(rows["index"], np.arange(end - start + 1)):
        raise ValueError(f"{csv_path} must contain one indexed row per configured frame")

    estimate = np.column_stack([rows[axis] for axis in ("x", "y", "z")])

    # KITTI poses are relative to sequence frame 0. full_svo() starts at
    # identity at frame_start, which can be anywhere in the sequence.
    poses = poses[start:end + 1]
    rotations = poses[:, :, :3]
    centers = poses[:, :, 3]
    truth = (centers - centers[0]) @ rotations[0]
    orientations = rotations[0].T @ rotations

    return images, start, estimate, truth, orientations


def main():
    parser = argparse.ArgumentParser(description="Compare VO and KITTI trajectories")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--save", help="Save the plot, e.g. trajectory.png")
    args = parser.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images, start, estimate, truth, _ = load_run(args.config)
    frames = start + np.arange(len(truth))
    errors = np.linalg.norm(estimate - truth, axis=1)

    fig, (path, error) = plt.subplots(
        1, 2, figsize=(11, 4.5), constrained_layout=True
    )

    path.plot(truth[:, 0], truth[:, 2], color="tab:green", lw=3, label="Ground truth")
    path.plot(estimate[:, 0], estimate[:, 2], "--", color="tab:orange", label="VO")
    path.scatter(0, 0, color="black", s=20, label="Start", zorder=3)
    path.set(xlabel="Right, x (m)", ylabel="Forward, z (m)", title="Top-down trajectory")
    path.set_aspect("equal", adjustable="box")
    path.legend()

    error.plot(frames, errors, color="tab:blue")
    error.set(
        xlabel="KITTI frame",
        ylabel="3D position error (m)",
        title=f"Final position error: {errors[-1]:.2f} m",
    )

    for ax in (path, error):
        ax.grid(alpha=0.25)

    fig.suptitle(f"Sequence {images.name} | Frames {start} to {frames[-1]}")
    if args.save:
        fig.savefig(args.save, dpi=160)
    else:
        plt.show()


if __name__ == "__main__":
    main()