"""Convert raw OHM rollouts into a named-array distillation tar."""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
from ohm.collect.schema import RawRolloutEpisode, iter_rollout_tar
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    build_terrain_pointcloud,
    transform_points_to_camera,
    transform_poses_to_camera,
)

_TEMPLATES = TemplateLibrary()

_EXACT_STATE_FIELDS = (
    "robot_root_state",
    "robot_joint_pos",
    "robot_joint_vel",
    "object_root_state",
    "motion_timestep",
)


def _array_to_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


class _ProcessedTarWriter:
    """Write WebDataset-style named arrays and publish the tar atomically."""

    def __init__(self, output_path: Path):
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.incomplete_path = output_path.with_name(f"{output_path.name}.incomplete")
        self.incomplete_path.unlink(missing_ok=True)
        self._tar = tarfile.open(self.incomplete_path, mode="w")
        self._committed = False
        self.episode_lengths: list[int] = []
        self.array_specs: dict[str, dict[str, object]] = {}

    def write(self, key: str, arrays: dict[str, np.ndarray], metadata: dict[str, object]) -> None:
        if not arrays:
            raise ValueError(f"Processed sample {key} has no arrays")
        lengths = {int(value.shape[0]) for value in arrays.values()}
        if len(lengths) != 1:
            shapes = {name: list(value.shape) for name, value in arrays.items()}
            raise ValueError(f"Processed sample {key} has inconsistent lengths: {shapes}")
        length = lengths.pop()
        self.episode_lengths.append(length)
        for name, value in arrays.items():
            array = np.asarray(value)
            self._add_bytes(f"{key}.{name}.npy", _array_to_npy_bytes(array))
            self.array_specs.setdefault(
                name,
                {"shape": ["T", *array.shape[1:]], "dtype": str(array.dtype)},
            )
        out_meta = {**metadata, "__key__": key, "length": length}
        self._add_bytes(
            f"{key}.metadata.json",
            json.dumps(out_meta, indent=2).encode("utf-8"),
        )

    def close(self, metadata: dict[str, object] | None = None) -> Path:
        if self._committed:
            return self.output_path
        dataset_metadata = {
            "format": "ohm.distill_tar.v7",
            "num_trajectories": len(self.episode_lengths),
            "total_steps": sum(self.episode_lengths),
            "episode_lengths": self.episode_lengths,
            "arrays": self.array_specs,
            **(metadata or {}),
        }
        self._add_bytes(
            "_dataset_metadata.json",
            json.dumps(dataset_metadata, indent=2).encode("utf-8"),
        )
        self._tar.close()
        with self.incomplete_path.open("rb") as archive_file:
            os.fsync(archive_file.fileno())
        os.replace(self.incomplete_path, self.output_path)
        self._committed = True
        return self.output_path

    def abort(self) -> None:
        if self._committed:
            return
        try:
            self._tar.close()
        finally:
            self.incomplete_path.unlink(missing_ok=True)

    def _add_bytes(self, name: str, value: bytes) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(value)
        self._tar.addfile(info, io.BytesIO(value))


def _as_object_pose(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    if pos.ndim == 2:
        pos = pos[:, None, :]
    if quat.ndim == 2:
        quat = quat[:, None, :]
    if pos.shape[:2] != quat.shape[:2]:
        raise ValueError(f"Object position/quaternion shapes do not match: {pos.shape}, {quat.shape}")
    return np.concatenate([pos, quat], axis=-1).astype(np.float32)


def _build_proprio(
    channels: dict[str, np.ndarray], metadata: dict[str, object], camera_pose: np.ndarray
) -> tuple[np.ndarray, dict[str, object]]:
    """Vid2Dex-style actual robot state: endpoint poses plus joint positions."""
    positions = np.asarray(channels.get("robot_body_pos_w"), dtype=np.float32)
    quaternions = np.asarray(channels.get("robot_body_quat_w"), dtype=np.float32)
    joint_pos = np.asarray(channels.get("robot_joint_pos"), dtype=np.float32)
    body_names = [str(name) for name in metadata.get("body_names", [])]
    if positions.ndim != 3 or quaternions.ndim != 3 or joint_pos.ndim != 2:
        raise ValueError("proprio requires robot_body_pos_w/quat_w and robot_joint_pos")
    if positions.shape[:2] != quaternions.shape[:2] or positions.shape[1] != len(body_names):
        raise ValueError("Actual robot body poses do not match metadata body_names")
    positions, quaternions = transform_poses_to_camera(
        positions, quaternions, camera_pose
    )

    def endpoint(side: str, part: str, preferred: str) -> int:
        candidates = [
            index for index, name in enumerate(body_names)
            if side in name.lower() and part in name.lower()
        ]
        if not candidates:
            raise KeyError(f"No actual robot {side} {part} body in {body_names}")
        return next(
            (index for index in candidates if preferred in body_names[index].lower()),
            candidates[-1],
        )

    endpoints = (
        ("left_wrist", endpoint("left", "wrist", "yaw")),
        ("right_wrist", endpoint("right", "wrist", "yaw")),
        ("left_ankle", endpoint("left", "ankle", "roll")),
        ("right_ankle", endpoint("right", "ankle", "roll")),
    )
    parts: list[np.ndarray] = []
    slices: dict[str, list[int]] = {}
    cursor = 0
    for label, body_index in endpoints:
        parts.append(np.concatenate((positions[:, body_index], quaternions[:, body_index]), axis=-1))
        slices[label] = [cursor, cursor + 7]
        cursor += 7
    parts.append(joint_pos)
    slices["robot_joint_pos"] = [cursor, cursor + joint_pos.shape[1]]
    cursor += joint_pos.shape[1]
    return np.concatenate(parts, axis=-1).astype(np.float32), {
        "dimension": cursor,
        "coordinate_frame": "ego_camera",
        "quaternion_convention": "xyzw",
        "endpoint_body_names": {label: body_names[index] for label, index in endpoints},
        "slices": slices,
    }


def _build_motion_condition(
    channels: dict[str, np.ndarray], metadata: dict[str, object], camera_pose: np.ndarray
) -> tuple[np.ndarray, dict[str, object]]:
    """Build a camera-frame target from retargeted reference body poses.

    ``reference_body_*`` contains the subset selected by the WBT command's
    ``body_names_to_track`` and sampled from the retargeted demo trajectory.
    """
    positions = channels.get("reference_body_pos_w")
    quaternions = channels.get("reference_body_quat_w")
    tracked_names = [str(name) for name in metadata.get("tracked_body_names", [])]
    if positions is None or quaternions is None:
        raise KeyError("motion_condition requires reference_body_pos_w and reference_body_quat_w")
    positions = np.asarray(positions, dtype=np.float32)
    quaternions = np.asarray(quaternions, dtype=np.float32)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"reference_body_pos_w must be (T,K,3), got {positions.shape}")
    if quaternions.ndim != 3 or quaternions.shape[-1] != 4:
        raise ValueError(f"reference_body_quat_w must be (T,K,4), got {quaternions.shape}")
    if positions.shape[:2] != quaternions.shape[:2] or positions.shape[1] != len(tracked_names):
        raise ValueError(
            f"Reference body arrays/names disagree: {positions.shape}, {quaternions.shape}, "
            f"{len(tracked_names)} names"
        )
    positions, quaternions = transform_poses_to_camera(positions, quaternions, camera_pose)

    def find_endpoint(side: str, part: str, preferred: str) -> int:
        candidates = [
            i for i, name in enumerate(tracked_names)
            if side in name.lower() and part in name.lower()
        ]
        if not candidates:
            raise KeyError(f"No tracked {side} {part} body in {tracked_names}")
        return next((i for i in candidates if preferred in tracked_names[i].lower()), candidates[-1])

    endpoints = (
        ("left_wrist", find_endpoint("left", "wrist", "yaw")),
        ("right_wrist", find_endpoint("right", "wrist", "yaw")),
        ("left_ankle", find_endpoint("left", "ankle", "roll")),
        ("right_ankle", find_endpoint("right", "ankle", "roll")),
    )
    parts: list[np.ndarray] = []
    slices: dict[str, list[int]] = {}
    cursor = 0
    endpoint_indices = {index for _, index in endpoints}
    for label, body_index in endpoints:
        parts.append(np.concatenate([positions[:, body_index], quaternions[:, body_index]], axis=-1))
        slices[label] = [cursor, cursor + 7]
        cursor += 7
    remaining_names: list[str] = []
    for body_index, body_name in enumerate(tracked_names):
        if body_index in endpoint_indices:
            continue
        parts.append(positions[:, body_index])
        slices[f"{body_name}_position"] = [cursor, cursor + 3]
        remaining_names.append(body_name)
        cursor += 3
    return np.concatenate(parts, axis=-1).astype(np.float32), {
        "dimension": cursor,
        "endpoint_body_names": {label: tracked_names[index] for label, index in endpoints},
        "remaining_position_body_names": remaining_names,
        "slices": slices,
        "coordinate_frame": "ego_camera",
        "quaternion_convention": "xyzw",
    }


def _contact_mask(
    channels: dict[str, np.ndarray], metadata: dict[str, object], length: int
) -> np.ndarray:
    contact = channels.get("contact")
    if contact is None:
        return np.zeros((length,), dtype=np.uint8)
    part_names = [str(name) for name in metadata.get("contact_part_names", [])]
    target_names = [str(name) for name in metadata.get("contact_target_names", [])]
    hand_indices = [
        index for index, name in enumerate(part_names) if name in {"left_hand", "right_hand"}
    ]
    object_indices = [index for index, name in enumerate(target_names) if name == "object"]
    if contact.ndim == 3 and hand_indices and object_indices:
        selected = contact[:, hand_indices, :][:, :, object_indices]
        return np.any(selected, axis=(1, 2)).astype(np.uint8)
    if contact.ndim == 1:
        return (contact > 0).astype(np.uint8)
    return np.any(contact > 0, axis=tuple(range(1, contact.ndim))).astype(np.uint8)


def process_episode(
    raw: RawRolloutEpisode,
    action_field: str = "action",
    use_delta_action: bool = False,
    object_mesh_paths: tuple[str, ...] = (),
    terrain_mesh_paths: tuple[str, ...] = (),
    num_condition_points: int | None = None,
    num_object_condition_points: int | None = None,
    num_terrain_condition_points: int | None = None,
    robot_pointcloud_path: str | None = None,
    num_robot_points: int = 1024,
    robot_pointcloud_mode: str = "both",
    use_synthetic_robot_pointcloud: bool = True,
    use_actual_object_condition: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build one named-array distillation sample from a raw rollout."""
    include_terrain = bool(
        raw.metadata.get("include_terrain", raw.metadata.get("use_terrain", False))
    )
    if num_condition_points is None:
        num_condition_points = int(raw.metadata.get("num_observation_points", 1024))
    requested_condition_points = num_condition_points
    if include_terrain:
        default_object_count = int(
            raw.metadata.get("num_object_observation_points", num_condition_points // 2)
        )
        object_point_count = (
            default_object_count
            if num_object_condition_points is None
            else num_object_condition_points
        )
        terrain_point_count = (
            num_condition_points - object_point_count
            if num_terrain_condition_points is None
            else num_terrain_condition_points
        )
    else:
        object_point_count = (
            num_condition_points
            if num_object_condition_points is None
            else num_object_condition_points
        )
        terrain_point_count = 0
    if not object_mesh_paths:
        object_point_count = 0
        if include_terrain and num_terrain_condition_points is None:
            terrain_point_count = requested_condition_points
    if object_point_count < 0 or terrain_point_count < 0:
        raise ValueError("Condition point counts must be non-negative")
    num_condition_points = object_point_count + terrain_point_count

    source_length = int(next(iter(raw.channels.values())).shape[0])
    reference_pos = raw.channels.get("reference_object_pos_w")
    reference_quat = raw.channels.get("reference_object_quat_w")
    actual_pos = raw.channels.get("reference_simulator_object_pos_w")
    actual_quat = raw.channels.get("reference_simulator_object_quat_w")
    if reference_pos is None or reference_quat is None:
        if actual_pos is not None and actual_quat is not None:
            reference_pos, reference_quat = actual_pos, actual_quat
        else:
            reference_pos = np.zeros((source_length, 0, 3), dtype=np.float32)
            reference_quat = np.zeros((source_length, 0, 4), dtype=np.float32)
    has_object = reference_pos.shape[-2] > 0 if reference_pos.ndim == 3 else True
    if actual_pos is None or actual_quat is None:
        if use_actual_object_condition and has_object:
            raise KeyError(
                "use_actual_object_condition requires reference_simulator_object_pos_w and "
                "reference_simulator_object_quat_w"
            )
        actual_pos, actual_quat = reference_pos, reference_quat
    apply_actual_object_condition = use_actual_object_condition and has_object

    channels = {name: value for name, value in raw.channels.items()}
    if apply_actual_object_condition:
        if next(iter(channels.values())).shape[0] < 2:
            raise ValueError("use_actual_object_condition requires at least two frames")
        condition_pos = actual_pos[1:]
        condition_quat = actual_quat[1:]
        channels = {name: value[:-1] for name, value in channels.items()}
    else:
        condition_pos = reference_pos
        condition_quat = reference_quat

    length = next(iter(channels.values())).shape[0]
    camera_pose = np.asarray(channels.get("ego_camera_pose"), dtype=np.float32)
    if camera_pose.shape != (length, 7):
        raise ValueError(f"ego_camera_pose must be (T,7) XYZW, got {camera_pose.shape}")
    templates = _TEMPLATES
    if object_point_count > 0 and object_mesh_paths:
        object_pos_cam, object_quat_cam = transform_poses_to_camera(
            condition_pos, condition_quat, camera_pose
        )
        condition_object_pointcloud = build_condition_pointcloud(
            _as_object_pose(object_pos_cam, object_quat_cam),
            object_mesh_paths,
            templates,
            sample_count=object_point_count,
        )
    else:
        condition_object_pointcloud = None
    center_source = channels.get("reference_root_pos_w", channels.get("reference_object_pos_w"))
    centers = (
        center_source[:, 0] if center_source is not None and center_source.ndim == 3
        else center_source if center_source is not None
        else np.zeros((length, 3), dtype=np.float32)
    )
    env_origin = channels.get("env_origin")
    condition_terrain_pointcloud = build_terrain_pointcloud(
        centers,
        terrain_mesh_paths,
        templates,
        terrain_point_count,
        env_origin=None if env_origin is None else env_origin[0],
    )
    if condition_object_pointcloud is None:
        condition_object_pointcloud = np.zeros((length, 0, 3), dtype=np.float32)
    if condition_terrain_pointcloud is None:
        condition_terrain_pointcloud = np.zeros((length, 0, 3), dtype=np.float32)
    elif condition_terrain_pointcloud.shape[1] > 0:
        condition_terrain_pointcloud = transform_points_to_camera(
            condition_terrain_pointcloud, camera_pose
        )
    condition_pointcloud = np.concatenate(
        [condition_object_pointcloud, condition_terrain_pointcloud], axis=1
    ).astype(np.float32)

    proprio, proprio_layout = _build_proprio(channels, raw.metadata, camera_pose)
    motion_condition, motion_condition_layout = _build_motion_condition(
        channels, raw.metadata, camera_pose
    )
    selected_action_field = "target_delta_action" if use_delta_action else action_field
    if selected_action_field not in channels:
        raise KeyError(
            f"Missing action field {selected_action_field!r}. Available fields: {sorted(channels)}"
        )
    actions = np.asarray(channels[selected_action_field], dtype=np.float32)
    if actions.ndim != 2:
        actions = actions.reshape(length, -1)

    actual_pose_pos = channels.get("reference_simulator_object_pos_w")
    actual_pose_quat = channels.get(
        "reference_simulator_object_quat_w"
    )
    if actual_pose_pos is None or actual_pose_quat is None:
        actual_pose_pos = actual_pos[:-1] if apply_actual_object_condition else actual_pos
        actual_pose_quat = actual_quat[:-1] if apply_actual_object_condition else actual_quat
    object_pose = _as_object_pose(actual_pose_pos, actual_pose_quat)
    reference_pose_pos = channels.get("reference_object_pos_w")
    reference_pose_quat = channels.get("reference_object_quat_w")
    if reference_pose_pos is None or reference_pose_quat is None:
        reference_pose_pos = reference_pos[:-1] if apply_actual_object_condition else reference_pos
        reference_pose_quat = reference_quat[:-1] if apply_actual_object_condition else reference_quat
    object_condition = _as_object_pose(reference_pose_pos, reference_pose_quat)
    camera_intrinsics = np.asarray(
        channels.get("ego_camera_intrinsics", np.zeros((length, 3, 3))), dtype=np.float32
    )
    observation_pointcloud = np.asarray(
        channels.get("observation_pointcloud", np.zeros((length, 0, 3))), dtype=np.float32
    )
    if use_synthetic_robot_pointcloud:
        robot_pos = np.asarray(channels.get("robot_body_pos_w"), dtype=np.float32)
        robot_quat = np.asarray(channels.get("robot_body_quat_w"), dtype=np.float32)
        robot_names = [str(name) for name in raw.metadata.get("body_names", [])]
        if not robot_pointcloud_path:
            raise ValueError("use_synthetic_robot_pointcloud requires --robot-pointcloud-path")
        if robot_pos.shape[:2] != robot_quat.shape[:2] or robot_pos.shape[1] != len(robot_names):
            raise ValueError("Robot body poses do not match metadata body_names")
        robot_pos_cam, robot_quat_cam = transform_poses_to_camera(
            robot_pos, robot_quat, camera_pose
        )
        synthetic_robot_pointcloud = build_robot_pointcloud(
            _as_object_pose(robot_pos_cam, robot_quat_cam),
            robot_names,
            robot_pointcloud_path,
            templates,
            sample_count=num_robot_points,
            mode=robot_pointcloud_mode,
        )
    else:
        synthetic_robot_pointcloud = np.zeros((length, 0, 3), dtype=np.float32)

    arrays: dict[str, np.ndarray] = {
        "proprio": proprio,
        "motion_condition": motion_condition,
        "object_condition": object_condition,
        "terrain_condition": condition_terrain_pointcloud,
        "actions": actions,
        "action_loss_mask": np.ones_like(actions, dtype=np.float32),
        "grasp_frame_mask": _contact_mask(channels, raw.metadata, length),
        "camera_pose": camera_pose,
        "camera_intrinsics": camera_intrinsics,
        "observation_pointcloud": observation_pointcloud,
        "object_pose": object_pose,
        "condition_pointcloud": condition_pointcloud,
        "condition_object_pointcloud": condition_object_pointcloud,
        "condition_terrain_pointcloud": condition_terrain_pointcloud,
        "synthetic_robot_pointcloud": synthetic_robot_pointcloud,
    }
    for name in (
        "env_origin",
        "motion_id",
        "motion_timestep",
        "robot_root_state",
        "robot_joint_pos",
        "robot_joint_vel",
        "robot_body_pos_w",
        "robot_body_quat_w",
        "reference_body_pos_w",
        "reference_body_quat_w",
        "reference_root_pos_w",
        "reference_root_quat_w",
        "object_root_state",
        "reference_simulator_object_pos_w",
        "reference_simulator_object_quat_w",
        "reference_simulator_object_lin_vel_w",
        "reference_object_pos_w",
        "reference_object_quat_w",
        "reference_object_lin_vel_w",
        "reward",
        "done",
        "terminated",
        "time_out",
        "motion_end",
        "contact",
    ):
        if name in channels:
            arrays[name] = np.asarray(channels[name])

    metadata = {
        **raw.metadata,
        "format": "ohm.distill_episode.v7",
        "source_length": source_length,
        "proprio_source": "actual_robot_endpoint_poses_and_joint_positions",
        "motion_condition_source": "retargeted_reference_trajectory_camera_frame",
        "coordinate_frame": "ego_camera",
        "camera_pose_quaternion_convention": "xyzw",
        "action_field": selected_action_field,
        "action_type": (
            "target_delta_action"
            if selected_action_field == "target_delta_action"
            else "absolute_action"
        ),
        "requested_action_field": action_field,
        "use_delta_action": use_delta_action,
        "target_delta_action_source": (
            "next_processed_action_minus_current_processed_control_target"
            if selected_action_field == "target_delta_action"
            else "unavailable"
        ),
        "object_mesh_paths": list(object_mesh_paths),
        "terrain_mesh_paths": list(terrain_mesh_paths),
        "num_condition_points": num_condition_points,
        "num_object_condition_points": object_point_count,
        "num_terrain_condition_points": terrain_point_count,
        "proprio_layout": proprio_layout,
        "motion_condition_layout": motion_condition_layout,
        "use_actual_object_condition": use_actual_object_condition,
        "actual_object_condition_applied": apply_actual_object_condition,
        "actual_condition_timestep_offset": 1 if apply_actual_object_condition else 0,
        "use_synthetic_robot_pointcloud": use_synthetic_robot_pointcloud,
        "robot_pointcloud_path": robot_pointcloud_path,
        "robot_pointcloud_mode": robot_pointcloud_mode,
        "num_robot_points": num_robot_points if use_synthetic_robot_pointcloud else 0,
        "synthetic_robot_pointcloud_source": "actual_robot_link_meshes_camera_frame",
        "grasp_frame_mask_source": "contact" if "contact" in channels else "unavailable_zeros",
    }
    return arrays, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw OHM expert rollouts for distillation")
    parser.add_argument("--input", required=True, help="Raw data.tar or its containing directory")
    parser.add_argument(
        "--output",
        required=True,
        help="Processed tar path, or a directory in which data.tar will be written",
    )
    parser.add_argument("--action-field", default="action")
    parser.add_argument("--use-delta-action", action="store_true", default=False)
    parser.add_argument(
        "--min-epi-len",
        type=int,
        default=20,
        help="Discard episodes whose final processed sequence length is below this value.",
    )
    parser.add_argument(
        "--object-mesh-path",
        "--object-pointcloud-path",
        dest="object_mesh_path",
        action="append",
        default=[],
        help="Object mesh or precomputed .npy/.npz point cloud; repeat for multiple objects.",
    )
    parser.add_argument("--terrain-mesh-path", action="append", default=[])
    parser.add_argument("--num-condition-points", type=int, default=None)
    parser.add_argument("--num-object-condition-points", type=int, default=None)
    parser.add_argument("--num-terrain-condition-points", type=int, default=None)
    parser.add_argument("--robot-pointcloud-path", default=None, help="Per-link .npz or robot URDF")
    parser.add_argument("--num-robot-points", type=int, default=1024)
    parser.add_argument(
        "--robot-pointcloud-mode",
        choices=("hands", "foots", "both", "whole_body"),
        default="both",
        help="Robot links used to build synthetic_robot_pointcloud",
    )
    parser.add_argument(
        "--use-synthetic-robot-pointcloud",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--use-actual-object-condition", action="store_true", default=False)
    parser.add_argument(
        "--require-exact-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require actual simulator robot root/joint/object state and motion timestep. "
            "Keep enabled for replay/eval initialization alignment."
        ),
    )
    args = parser.parse_args()
    if args.min_epi_len < 0:
        parser.error("--min-epi-len must be non-negative")

    input_path = Path(args.input)
    input_tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    output_arg = Path(args.output)
    output_tar_path = output_arg if output_arg.suffix == ".tar" else output_arg / "data.tar"
    writer = _ProcessedTarWriter(output_tar_path)
    episode_count = 0
    total_steps = 0
    source_episode_count = 0
    skipped_episode_count = 0
    skipped_raw_steps = 0
    skipped_processed_steps = 0
    try:
        for index, raw in enumerate(iter_rollout_tar(input_tar_path)):
            source_episode_count += 1
            raw_length = int(next(iter(raw.channels.values())).shape[0])
            reference_object_pos = raw.channels.get("reference_object_pos_w")
            has_object = reference_object_pos is not None and (
                reference_object_pos.shape[-2] > 0
                if reference_object_pos.ndim == 3
                else True
            )
            expected_processed_length = raw_length - int(
                args.use_actual_object_condition and has_object
            )
            if expected_processed_length < args.min_epi_len:
                skipped_episode_count += 1
                skipped_raw_steps += raw_length
                skipped_processed_steps += max(expected_processed_length, 0)
                continue
            if args.require_exact_state:
                missing = [name for name in _EXACT_STATE_FIELDS if name not in raw.channels]
                if missing:
                    raise KeyError(
                        f"Raw trajectory {index} is missing exact-state channels {missing}. "
                        "Recollect it with the current run_collect_with_pc.sh."
                    )
                if raw.channels["robot_root_state"].shape[-1] < 13:
                    raise ValueError(
                        f"robot_root_state must contain pose and velocity (13D), got "
                        f"{raw.channels['robot_root_state'].shape}"
                    )
                if raw.channels["object_root_state"].shape[-1] < 13:
                    raise ValueError(
                        f"object_root_state must contain pose and velocity (13D), got "
                        f"{raw.channels['object_root_state'].shape}"
                    )
            object_mesh_paths = tuple(
                args.object_mesh_path or raw.metadata.get("object_mesh_paths", [])
            )
            terrain_mesh_paths = tuple(
                args.terrain_mesh_path or raw.metadata.get("terrain_mesh_paths", [])
            )
            arrays, metadata = process_episode(
                raw=raw,
                action_field=args.action_field,
                use_delta_action=args.use_delta_action,
                object_mesh_paths=object_mesh_paths,
                terrain_mesh_paths=terrain_mesh_paths,
                num_condition_points=args.num_condition_points,
                num_object_condition_points=args.num_object_condition_points,
                num_terrain_condition_points=args.num_terrain_condition_points,
                robot_pointcloud_path=args.robot_pointcloud_path,
                num_robot_points=args.num_robot_points,
                robot_pointcloud_mode=args.robot_pointcloud_mode,
                use_synthetic_robot_pointcloud=args.use_synthetic_robot_pointcloud,
                use_actual_object_condition=args.use_actual_object_condition,
            )
            expected_point_counts = {
                "observation_pointcloud": int(metadata.get("num_observation_points", 0)),
                "condition_pointcloud": int(metadata["num_condition_points"]),
                "synthetic_robot_pointcloud": (
                    int(metadata["num_robot_points"])
                    if metadata["use_synthetic_robot_pointcloud"]
                    else 0
                ),
            }
            for field_name, expected_count in expected_point_counts.items():
                value = arrays[field_name]
                if value.ndim != 3 or value.shape[1:] != (expected_count, 3):
                    raise ValueError(
                        f"{field_name} must be [T,{expected_count},3], got {value.shape} "
                        f"for trajectory {index}"
                    )
                if not np.isfinite(value).all():
                    raise ValueError(f"{field_name} contains non-finite values in trajectory {index}")
            source_key = f"trajectory_{index:06d}"
            output_key = f"trajectory_{episode_count:06d}"
            metadata["source_key"] = source_key
            writer.write(output_key, arrays, metadata)
            episode_count += 1
            total_steps += int(next(iter(arrays.values())).shape[0])
        if episode_count == 0:
            if source_episode_count == 0:
                raise FileNotFoundError(f"No rollout episodes found in {input_tar_path}")
            raise ValueError(
                f"All {skipped_episode_count} rollout episodes were shorter than "
                f"--min-epi-len={args.min_epi_len} after processing"
            )
        writer.close(
            {
                "source": str(input_tar_path),
                "source_num_trajectories": source_episode_count,
                "min_epi_len": args.min_epi_len,
                "skipped_short_trajectories": skipped_episode_count,
                "skipped_short_raw_steps": skipped_raw_steps,
                "skipped_short_processed_steps": skipped_processed_steps,
                "use_delta_action": args.use_delta_action,
                "use_actual_object_condition": args.use_actual_object_condition,
                "use_synthetic_robot_pointcloud": args.use_synthetic_robot_pointcloud,
                "robot_pointcloud_mode": args.robot_pointcloud_mode,
                "require_exact_state": args.require_exact_state,
            }
        )
    except BaseException:
        writer.abort()
        raise
    print(
        f"Processed {episode_count} episodes / {total_steps} steps into {output_tar_path}; "
        f"skipped {skipped_episode_count} short episodes / {skipped_raw_steps} raw steps "
        f"(min_epi_len={args.min_epi_len})"
    )


if __name__ == "__main__":
    main()
