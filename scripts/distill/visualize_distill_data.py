#!/usr/bin/env python3
"""Replay OHM processed DP3 samples in Viser.

Observation and synthetic-robot point clouds are stored in ego-camera
coordinates. V5 condition-object point clouds and pose blocks can additionally
use env-local or pelvis-heading coordinates; every field is composed into the
selected camera/world display frame from its metadata. The red robot cloud is
read only from ``synthetic_robot_pointcloud.npy``; no URDF is reconstructed.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import viser


COLORS = {
    "observation": (100, 200, 255),
    "object": (255, 190, 70),
    "terrain": (120, 220, 120),
    "robot": (255, 90, 90),
    "actual": (70, 150, 255),
    "target": (255, 100, 220),
}
ENDPOINTS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
POSE_NAMES = ("base", *ENDPOINTS)


@dataclass
class Sample:
    key: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]


def _load_processed_tar(path: Path) -> tuple[list[Sample], dict[str, Any]]:
    groups: dict[str, dict[str, tarfile.TarInfo]] = {}
    dataset_metadata: dict[str, Any] = {}
    with tarfile.open(path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            if member.name == "_dataset_metadata.json":
                source = archive.extractfile(member)
                if source is not None:
                    dataset_metadata = json.load(source)
                continue
            if "." not in member.name:
                continue
            key, suffix = member.name.split(".", 1)
            if key.startswith("trajectory_"):
                groups.setdefault(key, {})[suffix] = member
        samples = []
        for key in sorted(groups):
            members = groups[key]
            metadata_file = archive.extractfile(members["metadata.json"])
            assert metadata_file is not None
            metadata = json.load(metadata_file)
            arrays: dict[str, np.ndarray] = {}
            for suffix, member in members.items():
                if not suffix.endswith(".npy"):
                    continue
                source = archive.extractfile(member)
                assert source is not None
                arrays[suffix[:-4]] = np.load(io.BytesIO(source.read()), allow_pickle=False)
            # Dataset-level declarations are the canonical fallback, while
            # trajectory metadata carries per-field layouts and frames.
            samples.append(Sample(key, arrays, {**dataset_metadata, **metadata}))
    if not samples:
        raise ValueError(f"No processed trajectories found in {path}")
    return samples, dataset_metadata


def _validate_action_contract(
    samples: list[Sample], dataset_metadata: dict[str, Any], expected_delta: bool | None
) -> tuple[bool, str]:
    metadata = {**dataset_metadata, **samples[0].metadata}
    actual_delta = bool(metadata.get("use_delta_action", False))
    action_type = str(
        metadata.get(
            "action_type",
            "joint_position_delta_action" if actual_delta else "absolute_action",
        )
    )
    expected_type = "joint_position_delta_action" if actual_delta else "absolute_action"
    if action_type != expected_type:
        raise ValueError(
            f"Processed action metadata is inconsistent: use_delta_action={actual_delta}, "
            f"action_type={action_type!r}."
        )
    if expected_delta is not None and actual_delta != expected_delta:
        raise ValueError(
            f"Action-mode mismatch: CLI use_delta_action={expected_delta}, but the processed "
            f"dataset declares use_delta_action={actual_delta}."
        )
    if actual_delta:
        units = metadata.get("action_units")
        reference = metadata.get("delta_action_reference")
        scaling = metadata.get("delta_action_scaling")
        target_limit = metadata.get("delta_target_joint_limit")
        if (
            units != "normalized_delta_action"
            or reference != "current_robot_joint_position"
            or scaling != "expert_absolute_action_scales"
            or target_limit != "soft"
        ):
            raise ValueError(
                "Delta data must be normalized by expert action scales and reconstruct a "
                "soft-limit-clamped target; got "
                f"units={units!r}, reference={reference!r}, scaling={scaling!r}, "
                f"target_limit={target_limit!r}."
            )
    return actual_delta, action_type


def _quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    x, y, z, w = np.moveaxis(quat, -1, 0)
    result = np.empty((*quat.shape[:-1], 3, 3), dtype=np.float32)
    result[..., 0, 0] = 1 - 2 * (y * y + z * z)
    result[..., 0, 1] = 2 * (x * y - w * z)
    result[..., 0, 2] = 2 * (x * z + w * y)
    result[..., 1, 0] = 2 * (x * y + w * z)
    result[..., 1, 1] = 1 - 2 * (x * x + z * z)
    result[..., 1, 2] = 2 * (y * z - w * x)
    result[..., 2, 0] = 2 * (x * z - w * y)
    result[..., 2, 1] = 2 * (y * z + w * x)
    result[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return result


def _matrices_to_xyzw(matrices: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    flat = np.asarray(matrices).reshape(-1, 3, 3)
    return Rotation.from_matrix(flat).as_quat().reshape(*matrices.shape[:-2], 4).astype(np.float32)


def _points_to_world(points: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    rotation = _quat_xyzw_to_matrix(camera_pose[:, 3:7])
    return (np.einsum("tij,tnj->tni", rotation, points) + camera_pose[:, None, :3]).astype(np.float32)


def _points_to_camera(points: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    rotation_inv = np.swapaxes(
        _quat_xyzw_to_matrix(camera_pose[:, 3:7]), -1, -2
    )
    return np.einsum(
        "tij,tnj->tni",
        rotation_inv,
        points - camera_pose[:, None, :3],
    ).astype(np.float32)


def _points_from_base_heading(points: np.ndarray, base_pose: np.ndarray) -> np.ndarray:
    base_rotation = _quat_xyzw_to_matrix(base_pose[:, 3:7])
    yaw = np.arctan2(base_rotation[:, 1, 0], base_rotation[:, 0, 0])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    heading_rotation = np.zeros((len(points), 3, 3), dtype=np.float32)
    heading_rotation[:, 0, 0] = cosine
    heading_rotation[:, 0, 1] = -sine
    heading_rotation[:, 1, 0] = sine
    heading_rotation[:, 1, 1] = cosine
    heading_rotation[:, 2, 2] = 1.0
    return (
        np.einsum("tij,tnj->tni", heading_rotation, points)
        + base_pose[:, None, :3]
    ).astype(np.float32)


def _pointcloud_coordinate_frame(metadata: dict[str, Any], field: str) -> str:
    frames = metadata.get("pointcloud_coordinate_frames", {})
    if isinstance(frames, dict) and field in frames:
        return str(frames[field])
    explicit = metadata.get(f"{field}_coordinate_frame")
    if explicit is not None:
        return str(explicit)
    if field in {"condition_pointcloud", "condition_object_pointcloud"}:
        return str(metadata.get("condition_pointcloud_coordinate_frame", "ego_camera"))
    return "ego_camera"


def _pointcloud_for_display(
    points: np.ndarray,
    field: str,
    metadata: dict[str, Any],
    camera_pose: np.ndarray | None,
    base_pose: np.ndarray | None,
    *,
    world: bool,
) -> np.ndarray:
    coordinate_frame = _pointcloud_coordinate_frame(metadata, field)
    if coordinate_frame == "ego_camera":
        if world:
            if camera_pose is None:
                raise KeyError(f"{field} uses ego_camera but camera_pose.npy is missing")
            return _points_to_world(points, camera_pose)
        return points

    if coordinate_frame == "pelvis_heading":
        if base_pose is None:
            raise KeyError(
                f"{field} uses pelvis_heading but proprio_layout has no base pose"
            )
        env_points = _points_from_base_heading(points, base_pose)
    elif coordinate_frame in {"env_local", "world"}:
        env_points = points
    else:
        raise ValueError(
            f"Unsupported point-cloud coordinate frame {coordinate_frame!r} for {field!r}"
        )

    if world:
        return env_points
    if camera_pose is None:
        raise KeyError(
            f"{field} uses {coordinate_frame}, but camera_pose.npy is required "
            "to display it in camera coordinates"
        )
    return _points_to_camera(env_points, camera_pose)


def _poses_to_world(poses: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    output = poses.copy()
    camera_rotation = _quat_xyzw_to_matrix(camera_pose[:, 3:7])
    local_rotation = _quat_xyzw_to_matrix(poses[:, 3:7])
    output[:, :3] = np.einsum("tij,tj->ti", camera_rotation, poses[:, :3]) + camera_pose[:, :3]
    output[:, 3:7] = _matrices_to_xyzw(camera_rotation @ local_rotation)
    return output


def _poses_to_camera(poses: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    output = poses.copy()
    camera_rotation_inv = np.swapaxes(
        _quat_xyzw_to_matrix(camera_pose[:, 3:7]), -1, -2
    )
    local_rotation = _quat_xyzw_to_matrix(poses[:, 3:7])
    output[:, :3] = np.einsum(
        "tij,tj->ti", camera_rotation_inv, poses[:, :3] - camera_pose[:, :3]
    )
    output[:, 3:7] = _matrices_to_xyzw(camera_rotation_inv @ local_rotation)
    return output


def _poses_from_base_heading(poses: np.ndarray, base_pose: np.ndarray) -> np.ndarray:
    output = poses.copy()
    base_rotation = _quat_xyzw_to_matrix(base_pose[:, 3:7])
    yaw = np.arctan2(base_rotation[:, 1, 0], base_rotation[:, 0, 0])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    heading_rotation = np.zeros((len(poses), 3, 3), dtype=np.float32)
    heading_rotation[:, 0, 0] = cosine
    heading_rotation[:, 0, 1] = -sine
    heading_rotation[:, 1, 0] = sine
    heading_rotation[:, 1, 1] = cosine
    heading_rotation[:, 2, 2] = 1.0
    output[:, :3] = (
        np.einsum("tij,tj->ti", heading_rotation, poses[:, :3])
        + base_pose[:, :3]
    )
    output[:, 3:7] = _matrices_to_xyzw(
        heading_rotation @ _quat_xyzw_to_matrix(poses[:, 3:7])
    )
    return output


def _pose_blocks(array: np.ndarray, layout: dict[str, Any]) -> dict[str, np.ndarray]:
    slices = layout.get("slices", {})
    return {
        name: array[:, int(slices[name][0]):int(slices[name][1])]
        for name in POSE_NAMES
        if name in slices and int(slices[name][1]) - int(slices[name][0]) == 7
    }


def _pose_blocks_for_display(
    blocks: dict[str, np.ndarray],
    layout: dict[str, Any],
    camera_pose: np.ndarray | None,
    *,
    world: bool,
) -> dict[str, np.ndarray]:
    coordinate_frames = layout.get("pose_coordinate_frames", {})
    default_frame = str(layout.get("coordinate_frame", "ego_camera"))
    base_pose = blocks.get("base")
    output: dict[str, np.ndarray] = {}
    for name, pose in blocks.items():
        coordinate_frame = str(coordinate_frames.get(name, default_frame))
        if coordinate_frame == "ego_camera":
            output[name] = _poses_to_world(pose, camera_pose) if world else pose
            continue
        if coordinate_frame == "pelvis_heading":
            if base_pose is None:
                raise ValueError(
                    f"Pose block {name!r} uses pelvis_heading but layout has no base pose"
                )
            pose_env = _poses_from_base_heading(pose, base_pose)
        elif coordinate_frame == "env_local":
            pose_env = pose
        else:
            raise ValueError(
                f"Unsupported pose coordinate frame {coordinate_frame!r} for {name!r}"
            )
        if world:
            output[name] = pose_env
        else:
            if camera_pose is None:
                raise KeyError(
                    "camera_pose.npy is required to display env-local/pelvis-heading poses "
                    "in camera coordinates"
                )
            output[name] = _poses_to_camera(pose_env, camera_pose)
    return output


def _segments(paths: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    segment_list: list[np.ndarray] = []
    color_list: list[np.ndarray] = []
    palette = ((255, 80, 80), (80, 160, 255), (255, 180, 40), (80, 230, 130))
    for color, name in zip(palette, ENDPOINTS, strict=True):
        pose = paths.get(name)
        if pose is None or len(pose) < 2:
            continue
        segment_list.append(np.stack((pose[:-1, :3], pose[1:, :3]), axis=1))
        color_list.append(np.tile(np.asarray(color, np.uint8), (len(pose) - 1, 2, 1)))
    if not segment_list:
        return np.zeros((0, 2, 3), np.float32), np.zeros((0, 2, 3), np.uint8)
    return np.concatenate(segment_list), np.concatenate(color_list)


class DistillVisualizer:
    def __init__(
        self,
        samples: list[Sample],
        initial: int,
        fps: int,
        world: bool,
        action_type: str,
    ) -> None:
        self.samples = samples
        self.sample_index = int(np.clip(initial, 0, len(samples) - 1))
        self.frame_index = 0
        self.paused = False
        self.world = world
        self.action_type = action_type
        self.data: dict[str, Any] = {}
        self.server = viser.ViserServer()
        self.server.scene.add_grid("/world/grid", width=6.0, height=6.0)
        self.camera_frame = self.server.scene.add_frame("/camera", axes_length=0.12, axes_radius=0.003)

        self.cloud_handles = {
            "observation": self._cloud("/pointcloud/observation", "observation"),
            "object": self._cloud("/pointcloud/condition_object", "object"),
            "terrain": self._cloud("/pointcloud/condition_terrain", "terrain"),
            "robot": self._cloud("/pointcloud/synthetic_robot", "robot"),
        }
        self.actual_frames = {
            name: self.server.scene.add_frame(
                f"/frames/actual/{name}", axes_length=0.045, axes_radius=0.0018
            ) for name in POSE_NAMES
        }
        self.target_frames = {
            name: self.server.scene.add_frame(
                f"/frames/target/{name}", axes_length=0.065, axes_radius=0.0025
            ) for name in POSE_NAMES
        }
        self.actual_path = self.server.scene.add_line_segments(
            "/trajectory/actual", points=np.zeros((0, 2, 3)), colors=np.zeros((0, 2, 3), np.uint8), line_width=1.5
        )
        self.target_path = self.server.scene.add_line_segments(
            "/trajectory/target", points=np.zeros((0, 2, 3)), colors=np.zeros((0, 2, 3), np.uint8), line_width=2.5
        )

        with self.server.gui.add_folder("Playback"):
            self.sample_slider = self.server.gui.add_slider(
                "Sample", min=0, max=len(samples) - 1, step=1, initial_value=self.sample_index
            )
            self.frame_slider = self.server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
            self.pause_button = self.server.gui.add_button("Pause / Resume")
            self.fps_slider = self.server.gui.add_slider("FPS", min=1, max=120, step=1, initial_value=fps)
            self.info = self.server.gui.add_text("Info", initial_value="")
        with self.server.gui.add_folder("Visibility"):
            self.visibility = {
                "observation": self.server.gui.add_checkbox("Observation depth PC", initial_value=True),
                "object": self.server.gui.add_checkbox("Object condition PC", initial_value=True),
                "terrain": self.server.gui.add_checkbox("Terrain condition PC", initial_value=True),
                "robot": self.server.gui.add_checkbox("Synthetic robot PC", initial_value=True),
                "actual_frames": self.server.gui.add_checkbox("Actual endpoint frames", initial_value=True),
                "target_frames": self.server.gui.add_checkbox("Target endpoint frames", initial_value=True),
                "trajectories": self.server.gui.add_checkbox("Endpoint trajectories", initial_value=False),
            }
        self.sample_slider.on_update(self._on_sample)
        self.frame_slider.on_update(self._on_frame)
        self.pause_button.on_click(self._on_pause)
        for key, handle in self.visibility.items():
            handle.on_update(lambda _, key=key: self._update_visibility(key))
        self._load_sample()

    def _cloud(self, name: str, color_key: str):
        return self.server.scene.add_point_cloud(
            name, points=np.zeros((0, 3)), colors=np.zeros((0, 3), np.uint8),
            point_size=0.002 if color_key != "robot" else 0.0025,
        )

    def _load_sample(self) -> None:
        sample = self.samples[self.sample_index]
        arrays, metadata = sample.arrays, sample.metadata
        required = ("proprio", "motion_condition", "observation_pointcloud", "synthetic_robot_pointcloud")
        missing = [name for name in required if name not in arrays]
        if missing:
            raise KeyError(f"{sample.key} missing {missing}")
        length = len(arrays["proprio"])
        empty = np.zeros((length, 0, 3), np.float32)
        observation = arrays["observation_pointcloud"].astype(np.float32)
        robot = arrays["synthetic_robot_pointcloud"].astype(np.float32)
        object_pc = arrays.get("condition_object_pointcloud", empty).astype(np.float32)
        terrain_pc = arrays.get("condition_terrain_pointcloud", empty).astype(np.float32)
        camera = arrays.get("camera_pose")
        actions = arrays.get("actions")
        if actions is None or len(actions) != length:
            raise KeyError(f"{sample.key} must contain one actions row per frame")
        if self.world and camera is None:
            raise KeyError("--world requires camera_pose.npy")
        proprio_layout = metadata.get("proprio_layout", {})
        motion_layout = metadata.get("motion_condition_layout", {})
        actual_raw = _pose_blocks(arrays["proprio"], proprio_layout)
        target_raw = _pose_blocks(arrays["motion_condition"], motion_layout)
        base_pose = actual_raw.get("base")
        actual = _pose_blocks_for_display(
            actual_raw, proprio_layout, camera, world=self.world
        )
        target = _pose_blocks_for_display(
            target_raw, motion_layout, camera, world=self.world
        )
        observation = _pointcloud_for_display(
            observation,
            "observation_pointcloud",
            metadata,
            camera,
            base_pose,
            world=self.world,
        )
        robot = _pointcloud_for_display(
            robot,
            "synthetic_robot_pointcloud",
            metadata,
            camera,
            base_pose,
            world=self.world,
        )
        object_pc = _pointcloud_for_display(
            object_pc,
            "condition_object_pointcloud",
            metadata,
            camera,
            base_pose,
            world=self.world,
        )
        terrain_pc = _pointcloud_for_display(
            terrain_pc,
            "condition_terrain_pointcloud",
            metadata,
            camera,
            base_pose,
            world=self.world,
        )
        self.data = {
            "key": sample.key, "length": length, "camera": camera,
            "observation": observation, "robot": robot, "object": object_pc,
            "terrain": terrain_pc, "actual": actual, "target": target,
        }
        actual_segments, actual_colors = _segments(actual)
        target_segments, target_colors = _segments(target)
        self.actual_path.points, self.actual_path.colors = actual_segments, actual_colors
        self.target_path.points, self.target_path.colors = target_segments, target_colors
        self.frame_index = 0
        self.frame_slider.max = max(0, length - 1)
        self.frame_slider.value = 0
        self.info.value = (
            f"{sample.key} | {length} frames | obs={observation.shape[1]} "
            f"robot={robot.shape[1]} object={object_pc.shape[1]} terrain={terrain_pc.shape[1]} "
            f"| frame={'world' if self.world else 'camera'} | action={self.action_type} "
            f"rms={float(np.sqrt(np.mean(np.square(actions)))):.4f}"
        )
        self._update_visibility("all")
        self._update_frame()

    def _set_cloud(self, name: str) -> None:
        points = self.data[name][self.frame_index]
        points = points[np.isfinite(points).all(axis=-1) & np.any(points != 0, axis=-1)]
        handle = self.cloud_handles[name]
        handle.points = points
        handle.colors = np.tile(np.asarray(COLORS[name], np.uint8), (len(points), 1))

    def _set_pose(self, handle, pose: np.ndarray) -> None:
        handle.position = tuple(pose[:3])
        handle.wxyz = tuple(pose[[6, 3, 4, 5]])  # stored XYZW -> Viser WXYZ

    def _update_frame(self) -> None:
        self.frame_index = min(self.frame_index, self.data["length"] - 1)
        for name in self.cloud_handles:
            self._set_cloud(name)
        for name, handle in self.actual_frames.items():
            if name in self.data["actual"]:
                self._set_pose(handle, self.data["actual"][name][self.frame_index])
        for name, handle in self.target_frames.items():
            if name in self.data["target"]:
                self._set_pose(handle, self.data["target"][name][self.frame_index])
        camera = self.data["camera"]
        if self.world and camera is not None:
            self.camera_frame.position = tuple(camera[self.frame_index, :3])
            self.camera_frame.wxyz = tuple(camera[self.frame_index, [6, 3, 4, 5]])
        else:
            self.camera_frame.position = (0.0, 0.0, 0.0)
            self.camera_frame.wxyz = (1.0, 0.0, 0.0, 0.0)

    def _update_visibility(self, _: str) -> None:
        for name, handle in self.cloud_handles.items():
            handle.visible = self.visibility[name].value
        for handle in self.actual_frames.values():
            handle.visible = self.visibility["actual_frames"].value
        for handle in self.target_frames.values():
            handle.visible = self.visibility["target_frames"].value
        self.actual_path.visible = self.visibility["trajectories"].value
        self.target_path.visible = self.visibility["trajectories"].value

    def _on_sample(self, _) -> None:
        index = int(self.sample_slider.value)
        if index != self.sample_index:
            self.sample_index = index
            self._load_sample()

    def _on_frame(self, _) -> None:
        self.frame_index = int(self.frame_slider.value)
        self._update_frame()

    def _on_pause(self, _) -> None:
        self.paused = not self.paused

    def run(self) -> None:
        print("Viser ready: use Sample/Frame/Pause/FPS and Visibility controls; Ctrl+C exits.")
        try:
            while True:
                if not self.paused:
                    self.frame_index = (self.frame_index + 1) % self.data["length"]
                    self.frame_slider.value = self.frame_index
                    self._update_frame()
                time.sleep(1.0 / max(1, int(self.fps_slider.value)))
        except KeyboardInterrupt:
            print("Shutting down.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize OHM processed DP3 data with Viser")
    parser.add_argument("--input", required=True, help="Processed data.tar or containing directory")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--world", action="store_true", help="Display camera-frame data in world coordinates")
    parser.add_argument(
        "--use-delta-action",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Validate that the processed dataset uses delta or absolute actions.",
    )
    args = parser.parse_args()
    path = Path(args.input).expanduser()
    tar_path = path / "data.tar" if path.is_dir() else path
    samples, dataset_metadata = _load_processed_tar(tar_path)
    _, action_type = _validate_action_contract(samples, dataset_metadata, args.use_delta_action)
    print(
        f"Loaded {len(samples)} trajectories from {tar_path}; "
        f"action_type={action_type}."
    )
    DistillVisualizer(samples, args.sample_idx, args.fps, args.world, action_type).run()


if __name__ == "__main__":
    main()
