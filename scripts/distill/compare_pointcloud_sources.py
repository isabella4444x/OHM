#!/usr/bin/env python3
"""Compare training point clouds with the current offline PC assets.

The processed clouds and rebuilt clouds are placed at the same saved poses in
the same ego-camera frame. This isolates mesh/template sampling differences
from simulator state and camera-frame differences.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    transform_poses_to_camera,
)


DEFAULT_DATA_TAR = Path("data/collect/processed/woodchair_002_w_hands/data.tar")
DEFAULT_OBJECT_PC = Path("assets/objects/woodchair/woodchair_pc.npz")
DEFAULT_ROBOT_PC = Path(
    "assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz"
)
DEFAULT_OUTPUT_DIR = Path("data/collect/processed/pointcloud_source_comparison")


def _load_member(archive: tarfile.TarFile, name: str) -> bytes:
    member = archive.extractfile(name)
    if member is None:
        raise KeyError(f"Missing tar member: {name}")
    return member.read()


def _member_name(archive: tarfile.TarFile, key: str, field: str, suffix: str) -> str:
    candidates = (f"{key}.{field}.{suffix}", f"{key}/{field}.{suffix}")
    names = archive.getnames()
    for candidate in candidates:
        if candidate in names:
            return candidate
    raise KeyError(f"{key} does not contain {field}.{suffix}")


def _load_trajectory(
    tar_path: Path,
    episode: int,
) -> tuple[str, dict[str, np.ndarray], dict[str, Any]]:
    key = f"trajectory_{episode:06d}"
    required = (
        "camera_pose",
        "object_pose",
        "robot_body_pos_w",
        "robot_body_quat_w",
        "condition_object_pointcloud",
        "synthetic_robot_pointcloud",
    )
    with tarfile.open(tar_path, "r:*") as archive:
        metadata_name = _member_name(archive, key, "metadata", "json")
        metadata = json.loads(_load_member(archive, metadata_name))
        arrays = {}
        for field in required:
            name = _member_name(archive, key, field, "npy")
            arrays[field] = np.load(io.BytesIO(_load_member(archive, name)), allow_pickle=False)
    lengths = {field: len(value) for field, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Trajectory fields have inconsistent lengths: {lengths}")
    return key, arrays, metadata


def _as_poses(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    return np.concatenate((position, quaternion), axis=-1).astype(np.float32)


def _valid_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    return points[np.isfinite(points).all(axis=-1) & np.any(points != 0, axis=-1)]


def _distance_stats(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    reference = _valid_points(reference)
    candidate = _valid_points(candidate)
    if not len(reference) or not len(candidate):
        raise ValueError("Cannot compare empty point clouds")
    ref_to_candidate = cKDTree(candidate).query(reference, workers=-1)[0]
    candidate_to_ref = cKDTree(reference).query(candidate, workers=-1)[0]

    def summarize(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }

    return {
        "training_to_offline_m": summarize(ref_to_candidate),
        "offline_to_training_m": summarize(candidate_to_ref),
        "symmetric_chamfer_l2_m": float(
            0.5 * (np.mean(ref_to_candidate) + np.mean(candidate_to_ref))
        ),
        "centroid_delta_m": np.linalg.norm(
            np.mean(reference, axis=0) - np.mean(candidate, axis=0)
        ).item(),
        "training_bbox_extent_m": np.ptp(reference, axis=0).tolist(),
        "offline_bbox_extent_m": np.ptp(candidate, axis=0).tolist(),
        "training_points": int(len(reference)),
        "offline_points": int(len(candidate)),
    }


def _common_limits(training: np.ndarray, offline: np.ndarray) -> tuple[np.ndarray, float]:
    combined = np.concatenate((_valid_points(training), _valid_points(offline)), axis=0)
    low = np.percentile(combined, 0.5, axis=0)
    high = np.percentile(combined, 99.5, axis=0)
    center = 0.5 * (low + high)
    radius = max(float(np.max(high - low)) * 0.58, 0.05)
    return center, radius


def _style_axis(ax: Any, center: np.ndarray, radius: float) -> None:
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=19, azim=-62)
    ax.set_xlabel("camera x", fontsize=7)
    ax.set_ylabel("camera y", fontsize=7)
    ax.set_zlabel("camera z", fontsize=7)
    ax.tick_params(labelsize=6, pad=0)
    ax.grid(True, linewidth=0.3, alpha=0.35)


def _scatter(ax: Any, points: np.ndarray, color: str, label: str | None = None) -> None:
    points = _valid_points(points)
    ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        s=2.2, c=color, alpha=0.72, edgecolors="none", label=label,
    )


def _render_comparison(
    output_path: Path,
    key: str,
    frame: int,
    clouds: dict[str, np.ndarray],
    stats: dict[str, Any],
) -> None:
    figure = plt.figure(figsize=(18, 9), constrained_layout=True)
    figure.suptitle(
        f"Training processed PC vs current offline assets | {key} frame {frame}",
        fontsize=16,
    )
    rows = (
        ("object", "Object condition", "#e08b2c"),
        ("robot", "Synthetic robot", "#d54a4a"),
    )
    for row, (prefix, row_title, offline_color) in enumerate(rows):
        training = clouds[f"training_{prefix}"]
        offline = clouds[f"offline_{prefix}"]
        center, radius = _common_limits(training, offline)
        error = cKDTree(_valid_points(offline)).query(_valid_points(training), workers=-1)[0]

        axes = [figure.add_subplot(2, 4, row * 4 + column + 1, projection="3d") for column in range(4)]
        _scatter(axes[0], training, "#2878b5")
        axes[0].set_title(f"{row_title}: training processed", fontsize=10)
        _scatter(axes[1], offline, offline_color)
        axes[1].set_title(f"{row_title}: current offline rebuilt", fontsize=10)
        _scatter(axes[2], training, "#2878b5", "training")
        _scatter(axes[2], offline, offline_color, "offline")
        axes[2].set_title("Overlay", fontsize=10)
        axes[2].legend(loc="upper right", fontsize=7)

        training_valid = _valid_points(training)
        scatter = axes[3].scatter(
            training_valid[:, 0], training_valid[:, 1], training_valid[:, 2],
            s=2.5, c=error * 100.0, cmap="magma", edgecolors="none",
        )
        p95 = stats[prefix]["training_to_offline_m"]["p95"] * 100.0
        axes[3].set_title(f"Training nearest error (cm), p95={p95:.2f}", fontsize=10)
        figure.colorbar(scatter, ax=axes[3], shrink=0.60, pad=0.02, label="cm")
        for axis in axes:
            _style_axis(axis, center, radius)

    figure.text(
        0.5,
        0.005,
        "Both clouds use the processed trajectory's saved pose and ego-camera frame. "
        "Visible separation therefore measures template/sampling differences, not state alignment.",
        ha="center",
        fontsize=9,
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _parse_frames(value: str, length: int) -> list[int]:
    if value == "auto":
        return sorted(set(np.linspace(0, length - 1, num=min(5, length), dtype=np.int64).tolist()))
    frames = sorted(set(int(item.strip()) for item in value.split(",") if item.strip()))
    invalid = [frame for frame in frames if frame < 0 or frame >= length]
    if invalid:
        raise ValueError(f"Frames outside [0, {length - 1}]: {invalid}")
    if not frames:
        raise ValueError("--frames must select at least one frame")
    return frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-tar", type=Path, default=DEFAULT_DATA_TAR)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", default="auto", help="Comma-separated frame indices or 'auto'.")
    parser.add_argument("--object-pointcloud-path", type=Path, default=DEFAULT_OBJECT_PC)
    parser.add_argument("--robot-pointcloud-path", type=Path, default=DEFAULT_ROBOT_PC)
    parser.add_argument(
        "--robot-pointcloud-mode",
        choices=("auto", "hands", "foots", "both", "whole_body"),
        default="auto",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tar_path = args.data_tar.expanduser().resolve()
    object_path = args.object_pointcloud_path.expanduser().resolve()
    robot_path = args.robot_pointcloud_path.expanduser().resolve()
    for path in (tar_path, object_path, robot_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    key, arrays, metadata = _load_trajectory(tar_path, args.episode)
    length = len(arrays["camera_pose"])
    frames = _parse_frames(args.frames, length)
    output_dir = args.output_dir.expanduser().resolve() / key
    output_dir.mkdir(parents=True, exist_ok=True)

    body_names = [str(name) for name in metadata.get("body_names", [])]
    if len(body_names) != arrays["robot_body_pos_w"].shape[1]:
        raise ValueError(
            f"metadata body_names={len(body_names)} does not match robot poses="
            f"{arrays['robot_body_pos_w'].shape[1]}"
        )
    robot_mode = (
        str(metadata.get("robot_pointcloud_mode", "hands"))
        if args.robot_pointcloud_mode == "auto"
        else args.robot_pointcloud_mode
    )
    object_offset = int(metadata.get("actual_condition_timestep_offset", 0))
    templates = TemplateLibrary()
    report: dict[str, Any] = {
        "data_tar": str(tar_path),
        "trajectory": key,
        "length": length,
        "frames": frames,
        "coordinate_frame": "ego_camera",
        "object_pointcloud_path": str(object_path),
        "robot_pointcloud_path": str(robot_path),
        "robot_pointcloud_mode": robot_mode,
        "object_condition_timestep_offset": object_offset,
        "comparison_contract": "same saved poses and camera frame; template/sampling difference only",
        "per_frame": {},
    }

    for frame in frames:
        camera_pose = arrays["camera_pose"][frame:frame + 1]

        object_pose_index = min(frame + object_offset, length - 1)
        object_pose = arrays["object_pose"][object_pose_index:object_pose_index + 1]
        object_pos_cam, object_quat_cam = transform_poses_to_camera(
            object_pose[..., :3], object_pose[..., 3:7], camera_pose
        )
        offline_object = build_condition_pointcloud(
            _as_poses(object_pos_cam, object_quat_cam),
            [str(object_path)],
            templates,
            sample_count=arrays["condition_object_pointcloud"].shape[1],
        )[0]

        robot_pos_cam, robot_quat_cam = transform_poses_to_camera(
            arrays["robot_body_pos_w"][frame:frame + 1],
            arrays["robot_body_quat_w"][frame:frame + 1],
            camera_pose,
        )
        offline_robot = build_robot_pointcloud(
            _as_poses(robot_pos_cam, robot_quat_cam),
            body_names,
            str(robot_path),
            templates,
            sample_count=arrays["synthetic_robot_pointcloud"].shape[1],
            mode=robot_mode,
        )[0]

        clouds = {
            "training_object": arrays["condition_object_pointcloud"][frame],
            "offline_object": offline_object,
            "training_robot": arrays["synthetic_robot_pointcloud"][frame],
            "offline_robot": offline_robot,
        }
        frame_stats = {
            "object": _distance_stats(clouds["training_object"], clouds["offline_object"]),
            "robot": _distance_stats(clouds["training_robot"], clouds["offline_robot"]),
            "object_pose_source_frame": object_pose_index,
        }
        report["per_frame"][str(frame)] = frame_stats

        stem = f"{key}_frame_{frame:06d}"
        _render_comparison(output_dir / f"{stem}.png", key, frame, clouds, frame_stats)
        np.savez_compressed(output_dir / f"{stem}.npz", **clouds)

    for source in ("object", "robot"):
        values = [
            report["per_frame"][str(frame)][source]["symmetric_chamfer_l2_m"]
            for frame in frames
        ]
        report[f"{source}_mean_symmetric_chamfer_l2_m"] = float(np.mean(values))
    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(frames)} comparison figures to {output_dir}")
    print(f"Summary: {report_path}")
    print(
        "Mean symmetric nearest distance: "
        f"object={report['object_mean_symmetric_chamfer_l2_m'] * 100:.3f} cm, "
        f"robot={report['robot_mean_symmetric_chamfer_l2_m'] * 100:.3f} cm"
    )


if __name__ == "__main__":
    main()
