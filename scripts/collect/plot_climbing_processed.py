"""Make a static QA plot from one processed climbing trajectory."""

from __future__ import annotations

import argparse
import io
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Processed data.tar")
    parser.add_argument("--trajectory", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    prefix = f"trajectory_{args.trajectory:06d}."
    output = args.output or args.dataset.with_name("preview.png")

    with tarfile.open(args.dataset) as archive:
        def load(name: str) -> np.ndarray:
            member = archive.extractfile(prefix + name + ".npy")
            if member is None:
                raise FileNotFoundError(prefix + name + ".npy")
            return np.load(io.BytesIO(member.read()))

        robot = load("robot_root_state")
        reference = load("reference_root_pos_w")
        pointcloud = load("observation_pointcloud")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    axes[0, 0].plot(robot[:, 0], robot[:, 1], label="robot root")
    axes[0, 0].plot(reference[:, 0], reference[:, 1], label="reference root")
    axes[0, 0].set(xlabel="world x (m)", ylabel="world y (m)", title="Root path")
    axes[0, 0].axis("equal")
    axes[0, 0].legend()
    axes[0, 1].plot(robot[:, 2], label="robot root z")
    axes[0, 1].plot(reference[:, 2], label="reference root z")
    axes[0, 1].set(xlabel="frame", ylabel="height (m)", title="Root height")
    axes[0, 1].legend()

    for ax, index, title in (
        (axes[1, 0], 0, "Observation PC, first frame"),
        (axes[1, 1], len(pointcloud) - 1, "Observation PC, last frame"),
    ):
        points = pointcloud[index]
        valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 1e-6)
        points = points[valid]
        ax.scatter(points[:, 0], points[:, 2], c=points[:, 1], s=1, cmap="viridis")
        ax.set(
            xlabel="camera x (m)", ylabel="camera z (m)",
            title=f"{title} ({len(points)} valid points)",
        )
        ax.axis("equal")

    fig.suptitle(f"Climbing trajectory {args.trajectory}: {len(robot)} frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(output)


if __name__ == "__main__":
    main()
