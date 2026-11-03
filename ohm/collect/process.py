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
from ohm.collect.object_scale import episode_object_scales
from ohm.distill.dp3.joints_condition import (
    JOINTS_CONDITION_VERSION, build_joint_motion_condition, validate_joints_options,
)
from ohm.distill.dp3.depth_utils import (
    DEFAULT_DEPTH_CROP,
    DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    DEFAULT_DEPTH_SIZE,
    preprocess_depth_numpy,
)
from ohm.distill.dp3.pointcloud_utils import (
    TemplateLibrary,
    build_condition_pointcloud,
    build_robot_pointcloud,
    build_terrain_pointcloud,
    transform_camera_points_to_base,
    transform_poses_to_base,
    transform_points_to_base,
    transform_points_to_camera,
    transform_poses_to_camera,
    quat_xyzw_to_matrix,
)

_TEMPLATES = TemplateLibrary()

_EXACT_STATE_FIELDS = (
    "robot_root_state",
    "robot_joint_pos",
    "robot_joint_vel",
    "object_root_state",
    "motion_timestep",
)

_AUGMENTED_REFERENCE_FIELDS = (
    "reference_body_pos_w",
    "reference_body_quat_w",
    "reference_root_pos_w",
    "reference_root_quat_w",
    "reference_object_pos_w",
    "reference_object_quat_w",
    "reference_joint_pos",
    "reference_joint_vel",
    "reference_command",
    "contact",
)

_TRAJECTORY_TRANSFORM_FIELDS = (
    "trajectory_global_rotation_quat",
    "trajectory_global_translation",
    "trajectory_global_rotation_center",
    "trajectory_rotation_quat",
    "trajectory_translation",
    "trajectory_rotation_center",
    "trajectory_root_rotation_quat",
    "trajectory_root_translation",
    "trajectory_root_rotation_center",
    "trajectory_ankle_rotation_quat",
    "trajectory_ankle_translation",
    "trajectory_ankle_rotation_center",
)

_SOURCE_ROUTING_METADATA_FIELDS = frozenset(
    {
        "source_env_id",
        "episode_index",
        "episode_motion_start_timestep",
        "remaining_motion_length",
        "reference_motion_length",
        "reference_motion_end_timestep",
        "trajectory_id",
        "source_key",
    }
)


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def _validate_trajectory_reference_contract(
    raw: RawRolloutEpisode,
) -> bool:
    """Validate that conditions/actions came from one coherent reference."""
    randomize_trajectory = bool(raw.metadata.get("randomize_trajectory", False))
    if not randomize_trajectory:
        return False

    if not bool(raw.metadata.get("validate_trajectory", False)):
        raise ValueError(
            "randomize_trajectory=True distillation data must be collected with "
            "validate_trajectory=True"
        )
    if not bool(raw.metadata.get("trajectory_validation_completed", False)):
        raise ValueError(
            "Raw metadata says trajectory validation did not complete; refusing to build "
            "conditions from a potentially inconsistent augmented reference"
        )

    terrain_only = bool(raw.metadata.get("include_terrain", False)) and not any(
        name in raw.channels
        for name in ("reference_object_pos_w", "reference_object_quat_w")
    )
    required = tuple(
        name for name in (*_AUGMENTED_REFERENCE_FIELDS, *_TRAJECTORY_TRANSFORM_FIELDS)
        if not (terrain_only and name in {"reference_object_pos_w", "reference_object_quat_w"})
    )
    missing = [name for name in required if name not in raw.channels]
    if missing:
        raise KeyError(
            "Augmented raw rollout is missing final-reference channels "
            f"{missing}; recollect it with the current collector"
        )
    for name in required:
        value = np.asarray(raw.channels[name])
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Augmented reference channel {name!r} contains non-finite values")

    reference_joint_pos = np.asarray(raw.channels["reference_joint_pos"], dtype=np.float32)
    reference_joint_vel = np.asarray(raw.channels["reference_joint_vel"], dtype=np.float32)
    reference_command = np.asarray(raw.channels["reference_command"], dtype=np.float32)
    expected_command = np.concatenate((reference_joint_pos, reference_joint_vel), axis=-1)
    if reference_command.shape != expected_command.shape or not np.allclose(
        reference_command, expected_command, atol=1e-5, rtol=1e-5
    ):
        max_error = (
            float(np.max(np.abs(reference_command - expected_command)))
            if reference_command.shape == expected_command.shape
            else float("inf")
        )
        raise ValueError(
            "reference_command is not the validated reference_joint_pos/reference_joint_vel "
            f"pair (shape={reference_command.shape}, expected={expected_command.shape}, "
            f"max_error={max_error})"
        )

    # Each transform is sampled once per environment/rollout.  Any temporal
    # drift here would introduce unintended high-frequency target jitter.
    for name in _TRAJECTORY_TRANSFORM_FIELDS:
        value = np.asarray(raw.channels[name], dtype=np.float32)
        if len(value) > 1 and not np.allclose(value, value[:1], atol=1e-6, rtol=1e-6):
            max_drift = float(np.max(np.abs(value - value[:1])))
            raise ValueError(
                f"Trajectory transform {name!r} changes within one rollout "
                f"(max frame drift={max_drift})"
            )
    return True


def _array_to_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _anonymize_source_routing(
    arrays: dict[str, np.ndarray],
    metadata: dict[str, object],
    *,
    traj_id: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Remove source-sequence identity while retaining a replayable trajectory.

    The processed dataset is a flat collection of independently augmented
    trajectories.  Source motion IDs and global source timesteps are collection
    implementation details, not distillation labels.
    """
    arrays = dict(arrays)
    arrays.pop("motion_id", None)
    arrays.pop("motion_timestep", None)

    metadata = dict(metadata)
    for name in _SOURCE_ROUTING_METADATA_FIELDS:
        metadata.pop(name, None)
    for name in list(metadata):
        normalized = name.lower()
        if "motion_file" in normalized or normalized.endswith("motion_id"):
            metadata.pop(name, None)

    channel_groups = metadata.get("channel_groups")
    if isinstance(channel_groups, dict):
        metadata["channel_groups"] = {
            str(group): [
                value
                for value in values
                if value not in {"motion_id", "motion_timestep"}
            ]
            if isinstance(values, list)
            else values
            for group, values in channel_groups.items()
        }

    metadata["format"] = "ohm.distill_episode.v13"
    metadata["traj_id"] = int(traj_id)
    metadata["trajectory_identity"] = "traj_id"
    return arrays, metadata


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
        out_meta = {**metadata, "length": length}
        if metadata.get("trajectory_identity") != "traj_id":
            out_meta["__key__"] = key
        self._add_bytes(
            f"{key}.metadata.json",
            json.dumps(out_meta, indent=2).encode("utf-8"),
        )

    def close(self, metadata: dict[str, object] | None = None) -> Path:
        if self._committed:
            return self.output_path
        dataset_metadata = {
            "format": "ohm.distill_tar.v9",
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


def _find_body_index(body_names: list[str], requested_name: str = "torso_link") -> int:
    requested = requested_name.lower()
    exact = [index for index, name in enumerate(body_names) if name.lower() == requested]
    if exact:
        return exact[0]
    matches = [index for index, name in enumerate(body_names) if requested in name.lower()]
    if matches:
        return matches[0]
    raise KeyError(f"No {requested_name!r} body in {body_names}")


def _validate_base_pose_options(with_base: bool, relative_pose_to_base: bool) -> None:
    if relative_pose_to_base and not with_base:
        raise ValueError("relative_pose_to_base=True requires with_base=True")


def _build_dynamic_proprio_terms(
    channels: dict[str, np.ndarray],
    base_quaternions: np.ndarray,
    *,
    include_vel: bool,
    include_prev: bool,
) -> tuple[list[np.ndarray], dict[str, list[int]], int]:
    """Build the low-dimensional dynamics suffix used by DP3/DAgger.

    Angular velocity is actual torso angular velocity rotated into its full frame,
    gravity is ``[0, 0, -1]`` projected into that frame, and joint velocity is
    in the simulator DOF order.  No velocity is emitted as an action.
    """
    parts: list[np.ndarray] = []
    slices: dict[str, list[int]] = {}
    cursor = 0
    if include_vel:
        torso_omega = channels.get("robot_torso_ang_vel_w")
        joint_vel = channels.get("robot_joint_vel")
        if torso_omega is None or np.asarray(torso_omega).shape != (len(base_quaternions), 3):
            raise KeyError(
                "include_vel=True requires robot_torso_ang_vel_w [T,3]. "
                "Recollect with the torso-frame collector; pelvis/root omega is not equivalent."
            )
        if joint_vel is None or np.asarray(joint_vel).ndim != 2:
            raise KeyError("include_vel=True requires robot_joint_vel")
        torso_omega = np.asarray(torso_omega, dtype=np.float32)
        joint_vel = np.asarray(joint_vel, dtype=np.float32)
        rotation = quat_xyzw_to_matrix(np.asarray(base_quaternions, dtype=np.float32))
        rotation_inv = np.swapaxes(rotation, -1, -2)
        base_ang_vel = np.einsum("tij,tj->ti", rotation_inv, torso_omega)
        gravity = np.broadcast_to(
            np.asarray([0.0, 0.0, -1.0], dtype=np.float32), (torso_omega.shape[0], 3)
        )
        projected_gravity = np.einsum("tij,tj->ti", rotation_inv, gravity)
        for name, value in (
            ("base_ang_vel", base_ang_vel),
            ("robot_joint_vel", joint_vel),
            ("projected_gravity", projected_gravity),
        ):
            value = np.asarray(value, dtype=np.float32)
            parts.append(value)
            slices[name] = [cursor, cursor + value.shape[1]]
            cursor += value.shape[1]
    if include_prev:
        previous_action = channels.get("previous_action")
        if previous_action is None or np.asarray(previous_action).ndim != 2:
            raise KeyError(
                "include_prev=True requires previous_action in raw rollout channels; "
                "recollect with the current collector"
            )
        previous_action = np.asarray(previous_action, dtype=np.float32)
        parts.append(previous_action)
        slices["previous_action"] = [cursor, cursor + previous_action.shape[1]]
        cursor += previous_action.shape[1]
    return parts, slices, cursor


def _build_proprio(
    channels: dict[str, np.ndarray],
    metadata: dict[str, object],
    camera_pose: np.ndarray,
    *,
    with_base: bool = False,
    relative_pose_to_base: bool = False,
    include_vel: bool = False,
    include_prev: bool = False,
    use_joints_condition: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build actual base/endpoint poses plus joint positions.

    The optional torso pose stays in env-local/world orientation so it retains
    the robot's global motion. Endpoint poses are either camera-frame (legacy)
    or relative to the full torso frame.
    """
    _validate_base_pose_options(with_base, relative_pose_to_base)
    if use_joints_condition:
        validate_joints_options(with_base, include_vel, include_prev)
        base_joints, _ = build_joint_motion_condition(channels, metadata, actual=True)
        torso = list(metadata["body_names"]).index("torso_link")
        dynamics, dynamic_slices, _ = _build_dynamic_proprio_terms(
            channels, np.asarray(channels["robot_body_quat_w"])[:, torso],
            include_vel=True, include_prev=True,
        )
        values = np.concatenate([base_joints[:, :36], *dynamics], axis=-1).astype(np.float32)
        if values.shape[1] != 100 or not np.isfinite(values).all():
            raise ValueError("Joint proprio must be finite [T,100]")
        return values, {
            "dimension": 100, "representation": JOINTS_CONDITION_VERSION,
            "slices": {"base": [0, 7], "robot_joint_pos": [7, 36], **{
                key: [lo + 36, hi + 36] for key, (lo, hi) in dynamic_slices.items()
            }},
            "coordinate_frame": "mixed", "quaternion_convention": "xyzw",
            "base_body_name": "torso_link", "base_frame_convention": "torso_full_v1",
            "pose_coordinate_frames": {"base": "env_local"}, "endpoint_body_names": {},
            "with_base": True, "include_vel": True, "include_prev": True,
            "relative_pose_to_base": bool(relative_pose_to_base),
            "joint_order": "simulator_dof_order",
        }
    positions = np.asarray(channels.get("robot_body_pos_w"), dtype=np.float32)
    quaternions = np.asarray(channels.get("robot_body_quat_w"), dtype=np.float32)
    joint_pos = np.asarray(channels.get("robot_joint_pos"), dtype=np.float32)
    body_names = [str(name) for name in metadata.get("body_names", [])]
    if positions.ndim != 3 or quaternions.ndim != 3 or joint_pos.ndim != 2:
        raise ValueError("proprio requires robot_body_pos_w/quat_w and robot_joint_pos")
    if positions.shape[:2] != quaternions.shape[:2] or positions.shape[1] != len(body_names):
        raise ValueError("Actual robot body poses do not match metadata body_names")
    positions_camera, quaternions_camera = transform_poses_to_camera(
        positions, quaternions, camera_pose
    )
    base_index = _find_body_index(body_names) if (with_base or include_vel) else None
    if relative_pose_to_base:
        assert base_index is not None
        endpoint_positions, endpoint_quaternions = transform_poses_to_base(
            positions,
            quaternions,
            positions[:, base_index],
            quaternions[:, base_index],
        )
        endpoint_coordinate_frame = "torso"
    else:
        endpoint_positions = positions_camera
        endpoint_quaternions = quaternions_camera
        endpoint_coordinate_frame = "ego_camera"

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
    pose_coordinate_frames: dict[str, str] = {}
    cursor = 0
    if with_base:
        assert base_index is not None
        parts.append(
            np.concatenate(
                [positions[:, base_index], quaternions[:, base_index]],
                axis=-1,
            )
        )
        slices["base"] = [cursor, cursor + 7]
        pose_coordinate_frames["base"] = "env_local"
        cursor += 7
    for label, body_index in endpoints:
        parts.append(
            np.concatenate(
                [endpoint_positions[:, body_index], endpoint_quaternions[:, body_index]],
                axis=-1,
            )
        )
        slices[label] = [cursor, cursor + 7]
        pose_coordinate_frames[label] = endpoint_coordinate_frame
        cursor += 7
    parts.append(joint_pos)
    slices["robot_joint_pos"] = [cursor, cursor + joint_pos.shape[1]]
    cursor += joint_pos.shape[1]
    dynamic_parts, dynamic_slices, dynamic_dim = _build_dynamic_proprio_terms(
        channels,
        quaternions[:, base_index] if base_index is not None else quaternions[:, 0],
        include_vel=include_vel,
        include_prev=include_prev,
    )
    for value in dynamic_parts:
        parts.append(value)
    for name, bounds in dynamic_slices.items():
        slices[name] = [bounds[0] + cursor, bounds[1] + cursor]
    cursor += dynamic_dim
    return np.concatenate(parts, axis=-1).astype(np.float32), {
        "dimension": cursor,
        "coordinate_frame": "mixed" if (with_base or include_vel) else "ego_camera",
        "quaternion_convention": "xyzw",
        "with_base": bool(with_base),
        "relative_pose_to_base": bool(relative_pose_to_base),
        "include_vel": bool(include_vel),
        "include_prev": bool(include_prev),
        "base_body_name": body_names[base_index] if base_index is not None else None,
        "base_frame_convention": "torso_full_v1" if with_base or include_vel else None,
        "pose_coordinate_frames": pose_coordinate_frames,
        "dynamic_coordinate_frames": {
            "base_ang_vel": "torso",
            "robot_joint_vel": "joint_local",
            "projected_gravity": "torso",
            "previous_action": "normalized_action",
        },
        "endpoint_body_names": {label: body_names[index] for label, index in endpoints},
        "slices": slices,
    }


def _build_motion_condition(
    channels: dict[str, np.ndarray],
    metadata: dict[str, object],
    camera_pose: np.ndarray,
    *,
    with_base: bool = False,
    relative_pose_to_base: bool = False,
    use_joints_condition: bool = False,
    use_actual_condition: bool = False,
    with_key_pose: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build a reference base/endpoint target from retargeted body poses.

    ``reference_body_*`` contains the subset selected by the WBT command's
    ``body_names_to_track`` and sampled from the retargeted demo trajectory.
    """
    _validate_base_pose_options(with_base, relative_pose_to_base)
    if use_joints_condition:
        if not with_base:
            raise ValueError("Joint motion condition requires with_base=True")
        return build_joint_motion_condition(channels, metadata, actual=use_actual_condition, with_key_pose=with_key_pose)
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
    positions_camera, quaternions_camera = transform_poses_to_camera(
        positions, quaternions, camera_pose
    )
    base_index = _find_body_index(tracked_names) if with_base else None
    if relative_pose_to_base:
        assert base_index is not None
        endpoint_positions, endpoint_quaternions = transform_poses_to_base(
            positions,
            quaternions,
            positions[:, base_index],
            quaternions[:, base_index],
        )
        endpoint_coordinate_frame = "torso"
    else:
        endpoint_positions = positions_camera
        endpoint_quaternions = quaternions_camera
        endpoint_coordinate_frame = "ego_camera"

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
    pose_coordinate_frames: dict[str, str] = {}
    cursor = 0
    if with_base:
        assert base_index is not None
        parts.append(
            np.concatenate(
                [positions[:, base_index], quaternions[:, base_index]],
                axis=-1,
            )
        )
        slices["base"] = [cursor, cursor + 7]
        pose_coordinate_frames["base"] = "env_local"
        cursor += 7
    endpoint_indices = {index for _, index in endpoints}
    for label, body_index in endpoints:
        parts.append(
            np.concatenate(
                [endpoint_positions[:, body_index], endpoint_quaternions[:, body_index]],
                axis=-1,
            )
        )
        slices[label] = [cursor, cursor + 7]
        pose_coordinate_frames[label] = endpoint_coordinate_frame
        cursor += 7
    remaining_names: list[str] = []
    for body_index, body_name in enumerate(tracked_names):
        if body_index in endpoint_indices or (with_base and body_index == base_index):
            continue
        parts.append(endpoint_positions[:, body_index])
        slices[f"{body_name}_position"] = [cursor, cursor + 3]
        remaining_names.append(body_name)
        cursor += 3
    return np.concatenate(parts, axis=-1).astype(np.float32), {
        "dimension": cursor,
        "endpoint_body_names": {label: tracked_names[index] for label, index in endpoints},
        "remaining_position_body_names": remaining_names,
        "slices": slices,
        "coordinate_frame": "mixed" if with_base else "ego_camera",
        "quaternion_convention": "xyzw",
        "with_base": bool(with_base),
        "relative_pose_to_base": bool(relative_pose_to_base),
        "base_body_name": tracked_names[base_index] if base_index is not None else None,
        "base_frame_convention": "torso_full_v1" if with_base else None,
        "remaining_position_coordinate_frame": endpoint_coordinate_frame,
        "pose_coordinate_frames": pose_coordinate_frames,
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


def _absolute_action_contract(
    metadata: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resolve expert default pose, action scales, and soft joint limits.

    New raw rollouts serialize these values directly.  Older G1 rollouts can be
    migrated without recollection by rebuilding the same values from the G1
    robot configuration after verifying the exact DOF order.
    """
    saved_default = metadata.get("expert_default_dof_pos")
    saved_scales = metadata.get("expert_absolute_action_scales")
    from ohm.rl.config_values.robot import g1_29dof_w_object

    dof_names = [str(name) for name in metadata.get("dof_names", [])]
    expected_names = [str(name) for name in g1_29dof_w_object.dof_names]
    saved_lower = metadata.get("expert_dof_pos_lower_limits")
    saved_upper = metadata.get("expert_dof_pos_upper_limits")
    needs_g1_fallback = (
        saved_default is None
        or saved_scales is None
        or saved_lower is None
        or saved_upper is None
    )
    if needs_g1_fallback and dof_names != expected_names:
        raise ValueError(
            "Cannot derive normalized current-joint delta actions from this raw rollout: "
            "its DOF order does not exactly match g1_29dof_w_object and it lacks a complete "
            "serialized absolute-action/joint-limit contract."
        )

    if saved_default is not None and saved_scales is not None:
        default_q = np.asarray(saved_default, dtype=np.float32)
        action_scales = np.asarray(saved_scales, dtype=np.float32)
    else:
        control = g1_29dof_w_object.control
        default_q = np.asarray(
            [g1_29dof_w_object.init_state.default_joint_angles[name] for name in dof_names],
            dtype=np.float32,
        )
        if control.action_scales_by_effort_limit_over_p_gain:
            scales: list[float] = []
            for name, effort_limit in zip(
                dof_names, g1_29dof_w_object.dof_effort_limit_list, strict=True
            ):
                matching_stiffness = [
                    float(stiffness)
                    for pattern, stiffness in control.stiffness.items()
                    if pattern in name
                ]
                if len(matching_stiffness) != 1 or matching_stiffness[0] == 0.0:
                    raise ValueError(f"Cannot uniquely resolve PD stiffness for joint {name!r}")
                scales.append(float(control.action_scale) * float(effort_limit) / matching_stiffness[0])
            action_scales = np.asarray(scales, dtype=np.float32)
        else:
            action_scales = np.full(
                (len(dof_names),), float(control.action_scale), dtype=np.float32
            )

    hard_lower = np.asarray(
        saved_lower if saved_lower is not None else g1_29dof_w_object.dof_pos_lower_limit_list,
        dtype=np.float32,
    )
    hard_upper = np.asarray(
        saved_upper if saved_upper is not None else g1_29dof_w_object.dof_pos_upper_limit_list,
        dtype=np.float32,
    )
    soft_factor = float(
        metadata.get("expert_soft_dof_pos_limit", g1_29dof_w_object.soft_dof_pos_limit)
    )
    midpoint = 0.5 * (hard_lower + hard_upper)
    half_range = 0.5 * (hard_upper - hard_lower) * soft_factor
    return default_q, action_scales, midpoint - half_range, midpoint + half_range


def _derive_joint_position_delta_action(
    channels: dict[str, np.ndarray],
    metadata: dict[str, object],
    action_field: str,
) -> np.ndarray:
    """Reconstruct normalized, soft-limit-safe delta actions."""
    if action_field not in channels:
        raise KeyError(
            f"Cannot derive delta action because absolute field {action_field!r} is missing"
        )
    if "robot_joint_pos" not in channels:
        raise KeyError("Cannot derive delta action because robot_joint_pos is missing")

    absolute_action = np.asarray(channels[action_field], dtype=np.float32)
    current_q = np.asarray(channels["robot_joint_pos"], dtype=np.float32)
    if absolute_action.shape != current_q.shape:
        raise ValueError(
            "Absolute expert actions and robot_joint_pos must have identical shapes, got "
            f"{absolute_action.shape} and {current_q.shape}"
        )
    default_q, action_scales, lower_limits, upper_limits = _absolute_action_contract(metadata)
    if (
        default_q.shape != (absolute_action.shape[1],)
        or action_scales.shape != default_q.shape
        or lower_limits.shape != default_q.shape
        or upper_limits.shape != default_q.shape
    ):
        raise ValueError(
            "Absolute action contract does not match rollout action dimension: "
            f"default={default_q.shape}, scales={action_scales.shape}, "
            f"lower={lower_limits.shape}, upper={upper_limits.shape}, "
            f"action={absolute_action.shape}"
        )
    if np.any(action_scales == 0):
        raise ValueError("Cannot normalize delta action because an action scale is zero")
    expert_q_target = default_q[None, :] + action_scales[None, :] * absolute_action
    bounded_target = np.clip(expert_q_target, lower_limits[None, :], upper_limits[None, :])
    return ((bounded_target - current_q) / action_scales[None, :]).astype(np.float32)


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
    use_actual_condition: bool = False,
    actual_condition_timestep_offset: int = 1,
    pc_frame: str = "cam",
    with_base: bool = False,
    relative_pose_to_base: bool = False,
    include_vel: bool = False,
    include_prev: bool = False,
    use_joints_condition: bool = False,
    use_depth: bool = False,
    depth_source: str = "noised",
    depth_normalization_max_m: float = DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    depth_output_size: tuple[int, int] = DEFAULT_DEPTH_SIZE,
    depth_crop: tuple[int, int, int, int] = DEFAULT_DEPTH_CROP,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build one named-array distillation sample from a raw rollout."""
    _validate_base_pose_options(with_base, relative_pose_to_base)
    if use_joints_condition:
        validate_joints_options(with_base, include_vel, include_prev)
    pc_frame = str(pc_frame).strip().lower()
    if pc_frame not in {"cam", "base"}:
        raise ValueError("pc_frame must be 'cam' or 'base'")
    if int(actual_condition_timestep_offset) < 0:
        raise ValueError("actual_condition_timestep_offset must be non-negative")
    randomize_trajectory = _validate_trajectory_reference_contract(raw)
    include_terrain = bool(
        raw.metadata.get("include_terrain", raw.metadata.get("use_terrain", False))
    )
    include_robot_all = _parse_bool(raw.metadata.get("include_robot_all", False))
    if include_robot_all and use_synthetic_robot_pointcloud:
        raise ValueError(
            "Raw observation_pointcloud already includes all configured robot meshes "
            "(include_robot_all=True); disable --use-synthetic-robot-pointcloud to "
            "avoid duplicating robot geometry."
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
        if use_actual_condition and has_object:
            raise KeyError(
                "use_actual_condition requires reference_simulator_object_pos_w and "
                "reference_simulator_object_quat_w"
            )
        actual_pos, actual_quat = reference_pos, reference_quat
    apply_actual_object_condition = use_actual_condition and has_object
    actual_offset = int(actual_condition_timestep_offset)

    channels = {name: value for name, value in raw.channels.items()}
    next_reference_channels: dict[str, np.ndarray] = {}
    actual_condition_base_positions: np.ndarray | None = None
    actual_condition_base_quaternions: np.ndarray | None = None
    actual_condition_camera_pose: np.ndarray | None = None
    if apply_actual_object_condition:
        source_length = next(iter(channels.values())).shape[0]
        if source_length <= actual_offset:
            raise ValueError(
                "use_actual_condition requires more frames than the requested "
                f"actual_condition_timestep_offset={actual_offset}; got {source_length}"
            )
        condition_pos = actual_pos[actual_offset:]
        condition_quat = actual_quat[actual_offset:]
        # Vid2Dex hindsight semantics: condition object(t+offset) is expressed
        # in the body/camera frame belonging to t+offset, even though the
        # observation, action, and motion condition remain transition row t.
        if pc_frame == "base":
            actual_condition_base_positions = np.asarray(
                raw.channels["robot_body_pos_w"][actual_offset:], dtype=np.float32
            )
            actual_condition_base_quaternions = np.asarray(
                raw.channels["robot_body_quat_w"][actual_offset:], dtype=np.float32
            )
        else:
            actual_condition_camera_pose = np.asarray(
                raw.channels["ego_camera_pose"][actual_offset:], dtype=np.float32
            )
        for name in (
            "reference_joint_pos",
            "reference_joint_vel",
            "reference_command",
            "reference_body_pos_w",
            "reference_body_quat_w",
            "reference_root_pos_w",
            "reference_root_quat_w",
            "reference_object_pos_w",
            "reference_object_quat_w",
            "contact",
        ):
            if name in raw.channels:
                next_reference_channels[f"next_{name}"] = np.asarray(raw.channels[name][actual_offset:])
        # Keep only the actual torso pose used to express hindsight object PCs.
        # Saving all robot body poses at t+offset is unnecessary for training and
        # substantially larger than the single 7D pose needed by replay.
        if pc_frame == "base":
            if (
                actual_condition_base_positions is None
                or actual_condition_base_quaternions is None
            ):
                raise RuntimeError("Missing t+offset actual robot body poses")
            body_names = [str(name) for name in raw.metadata.get("body_names", [])]
            base_index = _find_body_index(body_names)
            next_reference_channels["actual_condition_base_pose"] = np.concatenate(
                (
                    actual_condition_base_positions[:, base_index],
                    actual_condition_base_quaternions[:, base_index],
                ),
                axis=-1,
            ).astype(np.float32)
        channels = {name: value[:-actual_offset] if actual_offset else value for name, value in channels.items()}
    else:
        condition_pos = reference_pos
        condition_quat = reference_quat

    length = next(iter(channels.values())).shape[0]
    camera_pose = np.asarray(channels.get("ego_camera_pose"), dtype=np.float32)
    if camera_pose.shape != (length, 7):
        raise ValueError(f"ego_camera_pose must be (T,7) XYZW, got {camera_pose.shape}")
    templates = _TEMPLATES
    condition_base_position: np.ndarray | None = None
    condition_base_quaternion: np.ndarray | None = None
    condition_camera_pose: np.ndarray | None = None
    if pc_frame == "base":
        if apply_actual_object_condition:
            if (
                actual_condition_base_positions is None
                or actual_condition_base_quaternions is None
            ):
                raise RuntimeError("Missing t+offset actual torso pose")
            base_positions = actual_condition_base_positions
            base_quaternions = actual_condition_base_quaternions
            base_names = [str(name) for name in raw.metadata.get("body_names", [])]
        else:
            base_positions = np.asarray(channels["reference_body_pos_w"], dtype=np.float32)
            base_quaternions = np.asarray(channels["reference_body_quat_w"], dtype=np.float32)
            base_names = [str(name) for name in raw.metadata.get("tracked_body_names", [])]
        base_index = _find_body_index(base_names)
        condition_base_position = base_positions[:, base_index]
        condition_base_quaternion = base_quaternions[:, base_index]
    else:
        condition_camera_pose = (
            actual_condition_camera_pose
            if apply_actual_object_condition
            else camera_pose
        )
        if condition_camera_pose is None:
            raise RuntimeError("Missing t+offset actual camera pose")

    object_scales = episode_object_scales(raw.metadata, _as_object_pose(condition_pos, condition_quat).shape[-2])
    if object_point_count > 0 and not has_object:
        # Terrain-only climbing motions still need the fixed condition-PC
        # shape expected by the student, with no fictitious object pose.
        condition_object_pointcloud = np.zeros(
            (length, object_point_count, 3), dtype=np.float32
        )
        condition_object_pointcloud_frame = "torso" if pc_frame == "base" else "ego_camera"
    elif object_point_count > 0 and object_mesh_paths:
        if pc_frame == "base":
            if condition_base_position is None or condition_base_quaternion is None:
                raise RuntimeError("Missing condition torso pose")
            object_pos_condition, object_quat_condition = transform_poses_to_base(
                condition_pos,
                condition_quat,
                condition_base_position,
                condition_base_quaternion,
            )
            condition_object_pointcloud_frame = "torso"
        else:
            if condition_camera_pose is None:
                raise RuntimeError("Missing condition camera pose")
            object_pos_condition, object_quat_condition = transform_poses_to_camera(
                condition_pos, condition_quat, condition_camera_pose
            )
            condition_object_pointcloud_frame = "ego_camera"
        condition_object_pointcloud = build_condition_pointcloud(
            _as_object_pose(object_pos_condition, object_quat_condition),
            object_mesh_paths,
            templates,
            sample_count=object_point_count,
            object_scales=object_scales,
        )
    else:
        condition_object_pointcloud = None
        condition_object_pointcloud_frame = (
            "torso" if pc_frame == "base" else "ego_camera"
        )
    if apply_actual_object_condition:
        center_source = next_reference_channels.get(
            "next_reference_root_pos_w",
            next_reference_channels.get("next_reference_object_pos_w"),
        )
    else:
        center_source = channels.get(
            "reference_root_pos_w", channels.get("reference_object_pos_w")
        )
    if center_source is None:
        center_source = channels.get(
            "reference_root_pos_w", channels.get("reference_object_pos_w")
        )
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
        if pc_frame == "base":
            if condition_base_position is None or condition_base_quaternion is None:
                raise RuntimeError("Missing condition torso pose")
            condition_terrain_pointcloud = transform_points_to_base(
                condition_terrain_pointcloud,
                condition_base_position,
                condition_base_quaternion,
            )
        else:
            if condition_camera_pose is None:
                raise RuntimeError("Missing condition camera pose")
            condition_terrain_pointcloud = transform_points_to_camera(
                condition_terrain_pointcloud, condition_camera_pose
            )
    condition_pointcloud = np.concatenate(
        [condition_object_pointcloud, condition_terrain_pointcloud], axis=1
    ).astype(np.float32)
    if pc_frame == "base":
        if condition_base_position is None or condition_base_quaternion is None:
            raise RuntimeError("Missing condition torso pose")
        condition_pointcloud_frame_pose = np.concatenate(
            [condition_base_position, condition_base_quaternion], axis=-1
        ).astype(np.float32)
    else:
        if condition_camera_pose is None:
            raise RuntimeError("Missing condition camera pose")
        condition_pointcloud_frame_pose = np.asarray(
            condition_camera_pose, dtype=np.float32
        )

    proprio, proprio_layout = _build_proprio(
        channels,
        raw.metadata,
        camera_pose,
        with_base=with_base,
        relative_pose_to_base=relative_pose_to_base,
        include_vel=include_vel,
        include_prev=include_prev,
        use_joints_condition=use_joints_condition,
    )
    motion_condition, motion_condition_layout = _build_motion_condition(
        channels,
        raw.metadata,
        camera_pose,
        with_base=with_base,
        relative_pose_to_base=relative_pose_to_base,
        use_joints_condition=use_joints_condition,
        use_actual_condition=use_actual_condition,
    )
    selected_action_field = "target_delta_action" if use_delta_action else action_field
    delta_action_source = "unavailable"
    delta_action_scales: np.ndarray | None = None
    delta_target_lower_limits: np.ndarray | None = None
    delta_target_upper_limits: np.ndarray | None = None
    if use_delta_action:
        (
            _,
            delta_action_scales,
            delta_target_lower_limits,
            delta_target_upper_limits,
        ) = _absolute_action_contract(raw.metadata)
        if selected_action_field in channels:
            delta_reference = raw.metadata.get("delta_action_reference")
            delta_units = raw.metadata.get("action_units")
            delta_scaling = raw.metadata.get("delta_action_scaling")
            delta_target_limit = raw.metadata.get("delta_target_joint_limit")
            if (
                delta_reference != "current_robot_joint_position"
                or delta_units != "normalized_delta_action"
                or delta_scaling != "expert_absolute_action_scales"
                or delta_target_limit != "soft"
            ):
                raise ValueError(
                    "This raw rollout contains target_delta_action with an obsolete delta "
                    "contract. Re-collect it or remove that channel so the processor can "
                    "derive a normalized, action-scaled, soft-limit-safe delta from absolute "
                    "expert actions."
                )
            delta_action_source = "collected_normalized_bounded_expert_target_delta"
        else:
            channels[selected_action_field] = _derive_joint_position_delta_action(
                channels, raw.metadata, action_field
            )
            delta_action_source = "derived_normalized_bounded_expert_target_delta"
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
        actual_pose_pos = (
            actual_pos[:-actual_offset] if apply_actual_object_condition and actual_offset else actual_pos
        )
        actual_pose_quat = (
            actual_quat[:-actual_offset] if apply_actual_object_condition and actual_offset else actual_quat
        )
    object_pose = _as_object_pose(actual_pose_pos, actual_pose_quat)
    reference_pose_pos = channels.get("reference_object_pos_w")
    reference_pose_quat = channels.get("reference_object_quat_w")
    if reference_pose_pos is None or reference_pose_quat is None:
        reference_pose_pos = (
            reference_pos[:-actual_offset] if apply_actual_object_condition and actual_offset else reference_pos
        )
        reference_pose_quat = (
            reference_quat[:-actual_offset] if apply_actual_object_condition and actual_offset else reference_quat
        )
    object_condition = _as_object_pose(reference_pose_pos, reference_pose_quat)
    camera_intrinsics = np.asarray(
        channels.get("ego_camera_intrinsics", np.zeros((length, 3, 3))), dtype=np.float32
    )
    observation_pointcloud = np.asarray(
        channels.get("observation_pointcloud", np.zeros((length, 0, 3))), dtype=np.float32
    )
    robot_pos = np.asarray(channels.get("robot_body_pos_w"), dtype=np.float32)
    robot_quat = np.asarray(channels.get("robot_body_quat_w"), dtype=np.float32)
    robot_names = [str(name) for name in raw.metadata.get("body_names", [])]
    if robot_pos.shape[:2] != robot_quat.shape[:2] or robot_pos.shape[1] != len(robot_names):
        raise ValueError("Robot body poses do not match metadata body_names")
    actual_base_index = _find_body_index(robot_names)
    actual_base_position = robot_pos[:, actual_base_index]
    actual_base_quaternion = robot_quat[:, actual_base_index]
    if pc_frame == "base" and observation_pointcloud.shape[1] > 0:
        observation_pointcloud = transform_camera_points_to_base(
            observation_pointcloud,
            camera_pose,
            actual_base_position,
            actual_base_quaternion,
        )
    depth_image: np.ndarray | None = None
    resolved_depth_source = "disabled"
    resolved_depth_normalization_max_m: float | None = None
    if use_depth:
        if depth_source not in {"raw", "noised"}:
            raise ValueError("depth_source must be 'raw' or 'noised'")
        resolved_depth_normalization_max_m = float(depth_normalization_max_m)
        if resolved_depth_normalization_max_m <= 0:
            raise ValueError("depth_normalization_max_m must be positive")
        if "ego_camera_depth_image" in channels:
            # Current compact collection format already stores the exact
            # normalized/cropped/resized student input. Convert float16 storage
            # back to float32 without repeating preprocessing.
            stored_depth_source = str(
                raw.metadata.get("depth_storage_source", depth_source)
            ).strip().lower()
            if stored_depth_source != depth_source:
                raise ValueError(
                    "Collected compact depth source does not match processing: "
                    f"stored={stored_depth_source!r}, requested={depth_source!r}. "
                    "Recollect or use matching DEPTH_SOURCE."
                )
            stored_depth_normalization_max_m = float(
                raw.metadata.get(
                    "depth_normalization_max_m",
                    raw.metadata.get("depth_max_distance_m", float("nan")),
                )
            )
            if (
                not np.isfinite(stored_depth_normalization_max_m)
                or not np.isclose(
                    stored_depth_normalization_max_m,
                    resolved_depth_normalization_max_m,
                )
            ):
                raise ValueError(
                    "Collected compact depth normalization does not match processing: "
                    f"stored={stored_depth_normalization_max_m}, "
                    f"requested={resolved_depth_normalization_max_m}. Recollect or use "
                    "matching DEPTH_NORMALIZATION_MAX_M."
                )
            stored_depth_crop = tuple(
                int(value)
                for value in raw.metadata.get("depth_crop", depth_crop)
            )
            if stored_depth_crop != tuple(int(value) for value in depth_crop):
                raise ValueError(
                    "Collected compact depth crop does not match processing: "
                    f"stored={stored_depth_crop}, requested={tuple(depth_crop)}. "
                    "Compact depth cannot be recropped after collection."
                )
            depth_image = np.asarray(
                channels["ego_camera_depth_image"], dtype=np.float32
            )
            expected_shape = (length, 1, int(depth_output_size[0]), int(depth_output_size[1]))
            if depth_image.shape != expected_shape:
                raise ValueError(
                    "Collected depth_image shape does not match the requested process output: "
                    f"stored={depth_image.shape}, requested={expected_shape}. "
                    "Recollect to change depth crop/resolution."
                )
            resolved_depth_source = stored_depth_source
        else:
            # Backward compatibility for older rollouts that saved metric depth.
            preferred_key = (
                "ego_camera_depth_noised"
                if depth_source == "noised"
                else "ego_camera_depth"
            )
            depth_key = (
                preferred_key
                if preferred_key in channels
                else "ego_camera_depth"
                if "ego_camera_depth" in channels
                else None
            )
            if depth_key is None:
                raise KeyError(
                    "use_depth=True requires ego_camera_depth_image, ego_camera_depth, or "
                    "ego_camera_depth_noised in the raw rollout. Recollect with USE_DEPTH=True."
                )
            resolved_depth_source = (
                "noised" if depth_key == "ego_camera_depth_noised" else "raw"
            )
            depth_image = preprocess_depth_numpy(
                np.asarray(channels[depth_key]),
                valid_mask=channels.get("ego_camera_depth_valid"),
                normalization_max_m=resolved_depth_normalization_max_m,
                output_size=depth_output_size,
                crop=depth_crop,
            )
    if use_synthetic_robot_pointcloud:
        if not robot_pointcloud_path:
            raise ValueError("use_synthetic_robot_pointcloud requires --robot-pointcloud-path")
        if pc_frame == "base":
            robot_pos_pc, robot_quat_pc = transform_poses_to_base(
                robot_pos,
                robot_quat,
                actual_base_position,
                actual_base_quaternion,
            )
        else:
            robot_pos_pc, robot_quat_pc = transform_poses_to_camera(
                robot_pos, robot_quat, camera_pose
            )
        synthetic_robot_pointcloud = build_robot_pointcloud(
            _as_object_pose(robot_pos_pc, robot_quat_pc),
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
        "condition_pointcloud_frame_pose": condition_pointcloud_frame_pose,
        "synthetic_robot_pointcloud": synthetic_robot_pointcloud,
        **next_reference_channels,
    }
    if depth_image is not None:
        arrays["depth_image"] = depth_image
    for name in (
        "env_origin",
        "motion_id",
        "motion_timestep",
        "robot_root_state",
        "robot_joint_pos",
        "robot_joint_vel",
        "robot_body_pos_w",
        "robot_body_quat_w",
        "robot_torso_ang_vel_w",
        "reference_body_pos_w",
        "reference_body_quat_w",
        "reference_root_pos_w",
        "reference_root_quat_w",
        "reference_joint_pos",
        "reference_joint_vel",
        "reference_command",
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
        *_TRAJECTORY_TRANSFORM_FIELDS,
    ):
        if name in channels:
            arrays[name] = np.asarray(channels[name])

    pc_coordinate_frame = "torso" if pc_frame == "base" else "ego_camera"
    if condition_object_pointcloud_frame != pc_coordinate_frame:
        raise RuntimeError(
            "Condition point-cloud frame diverged from the shared PC_FRAME contract: "
            f"condition={condition_object_pointcloud_frame}, shared={pc_coordinate_frame}"
        )
    metadata = {
        **raw.metadata,
        "format": "ohm.distill_episode.v13",
        "use_joints_condition": bool(use_joints_condition),
        "joints_condition_version": JOINTS_CONDITION_VERSION if use_joints_condition else None,
        "motion_condition_timestep_offset": 0,
        "source_length": source_length,
        "object_scale": object_scales.tolist(),
        "condition_object_scale_applied": True,
        "object_scale_source": "episode_metadata" if "object_scale" in raw.metadata else "legacy_unit_assumption",
        "proprio_source": (
            ("actual_robot_base_and_joint_positions" if use_joints_condition
             else "actual_robot_base_endpoint_poses_and_joint_positions")
            + ("_base_ang_vel_joint_vel_projected_gravity" if include_vel else "")
            + ("_previous_action" if include_prev else "")
        ),
        "motion_condition_source": (
            ("actual_base_joint_pos_joint_vel" if use_actual_condition
             else "validated_reference_base_joint_pos_joint_vel") if use_joints_condition else
            "validated_augmented_reference_base_and_body_trajectory"
            if randomize_trajectory
            else "source_motion_reference_base_and_body_trajectory"
        ),
        "trajectory_condition_contract": (
            "final_validated_reference_body_object_joint_command_contact"
            if randomize_trajectory
            else "source_motion_reference"
        ),
        "coordinate_frame": "mixed" if (with_base or include_vel) else "ego_camera",
        "camera_pose_quaternion_convention": "xyzw",
        "pc_frame": pc_frame,
        "condition_pointcloud_frame_pose_field": "condition_pointcloud_frame_pose",
        "pointcloud_coordinate_frames": {
            "observation_pointcloud": pc_coordinate_frame,
            "condition_pointcloud": pc_coordinate_frame,
            "condition_object_pointcloud": pc_coordinate_frame,
            "condition_terrain_pointcloud": pc_coordinate_frame,
            "synthetic_robot_pointcloud": pc_coordinate_frame,
        },
        "with_base": bool(with_base),
        "relative_pose_to_base": bool(relative_pose_to_base),
        "include_vel": bool(include_vel),
        "include_prev": bool(include_prev),
        "use_depth": bool(use_depth),
        "depth_source": resolved_depth_source,
        "depth_max_distance_m": (
            float(raw.metadata.get("depth_max_distance_m", 5.0)) if use_depth else None
        ),
        "depth_normalization_max_m": resolved_depth_normalization_max_m,
        "depth_coordinate_frame": (
            "ego_camera_projective_x_forward" if use_depth else None
        ),
        "depth_shape": list(depth_image.shape[1:]) if depth_image is not None else None,
        "depth_crop": list(depth_crop) if use_depth else None,
        "depth_normalization": (
            "[0,depth_normalization_max_m]_to_[0,1]" if use_depth else None
        ),
        "base_body_name": "torso_link",
        "base_pose_coordinate_frame": "env_local" if with_base else None,
        "base_frame_convention": (
            "torso_full_v1"
            if with_base or include_vel or relative_pose_to_base or pc_frame == "base"
            else None
        ),
        "motion_condition_remaining_coordinate_frame": (
            motion_condition_layout["remaining_position_coordinate_frame"]
        ),
        "action_field": selected_action_field,
        "action_type": (
            "joint_position_delta_action"
            if selected_action_field == "target_delta_action"
            else "absolute_action"
        ),
        "action_units": "normalized_delta_action" if use_delta_action else "normalized_absolute_target",
        "delta_action_reference": "current_robot_joint_position" if use_delta_action else None,
        "delta_action_scaling": "expert_absolute_action_scales" if use_delta_action else None,
        "delta_action_scales": (
            delta_action_scales.tolist() if delta_action_scales is not None else None
        ),
        "delta_target_joint_limit": "soft" if use_delta_action else None,
        "delta_target_lower_limits": (
            delta_target_lower_limits.tolist() if delta_target_lower_limits is not None else None
        ),
        "delta_target_upper_limits": (
            delta_target_upper_limits.tolist() if delta_target_upper_limits is not None else None
        ),
        "delta_action_controller": (
            "JointPositionDeltaActionTerm" if use_delta_action else None
        ),
        "requested_action_field": action_field,
        "use_delta_action": use_delta_action,
        "target_delta_action_source": (
            delta_action_source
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
        "use_actual_condition": use_actual_condition,
        "actual_object_condition_applied": apply_actual_object_condition,
        "actual_condition_timestep_offset": actual_offset if apply_actual_object_condition else 0,
        "object_condition_frame_timestep_offset": (
            actual_offset if apply_actual_object_condition else 0
        ),
        "use_synthetic_robot_pointcloud": use_synthetic_robot_pointcloud,
        "robot_pointcloud_path": robot_pointcloud_path,
        "robot_pointcloud_mode": robot_pointcloud_mode,
        "num_robot_points": num_robot_points if use_synthetic_robot_pointcloud else 0,
        "synthetic_robot_pointcloud_source": (
            f"actual_robot_link_meshes_{pc_coordinate_frame}_frame"
        ),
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
        "--use-joints-condition", "--use_joints_condition", type=_parse_bool,
        nargs="?", const=True, default=False,
        help="Use 100D actual proprio and 65D base+q+qvel motion condition; keep object PC unchanged.",
    )
    parser.add_argument(
        "--with-base",
        "--with_base",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="Add the torso pose to proprio and motion_condition.",
    )
    parser.add_argument(
        "--no-with-base",
        "--no_with_base",
        dest="with_base",
        action="store_false",
        default=False,
    )
    parser.add_argument(
        "--relative-pose-to-base",
        "--relative_pose_to_base",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=False,
        help=(
            "Express wrist/ankle poses in the full torso frame. "
            "Only valid together with --with-base."
        ),
    )
    parser.add_argument(
        "--no-relative-pose-to-base",
        "--no_relative_pose_to_base",
        dest="relative_pose_to_base",
        action="store_false",
        default=False,
    )
    parser.add_argument(
        "--pc-frame",
        choices=("cam", "base"),
        default="cam",
        help=(
            "Shared coordinate frame for observation, synthetic-robot, and condition "
            "point clouds. 'base' means the current full torso frame."
        ),
    )
    parser.add_argument(
        "--include-vel",
        "--include_vel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append base angular velocity, joint velocity, and projected gravity to proprio.",
    )
    parser.add_argument(
        "--include-prev",
        "--include_prev",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Append the previous normalized joint-position action to proprio.",
    )
    parser.add_argument(
        "--use-depth",
        "--use_depth",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Process collected metric depth into an additional depth_image observation.",
    )
    parser.add_argument(
        "--depth-source",
        choices=("raw", "noised"),
        default="noised",
        help="Prefer raw or noised collected depth; noised falls back to raw when unavailable.",
    )
    parser.add_argument(
        "--depth-normalization-max-m",
        "--depth-max-distance-m",
        dest="depth_normalization_max_m",
        type=float,
        default=DEFAULT_DEPTH_NORMALIZATION_MAX_M,
        help=(
            "Clip and normalize depth to this metric range before the student encoder. "
            "This is independent of the camera raycast max distance."
        ),
    )
    parser.add_argument("--depth-height", type=int, default=DEFAULT_DEPTH_SIZE[0])
    parser.add_argument("--depth-width", type=int, default=DEFAULT_DEPTH_SIZE[1])
    parser.add_argument(
        "--depth-crop",
        type=int,
        nargs=4,
        default=DEFAULT_DEPTH_CROP,
        metavar=("UP", "DOWN", "LEFT", "RIGHT"),
    )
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
    parser.add_argument("--use-actual-condition", "--use_actual_condition", type=_parse_bool,
                        nargs="?", const=True, default=False,
                        help="Use hindsight object PC and, in joint mode, actual base/q/qvel.")
    parser.add_argument(
        "--actual-condition-timestep-offset",
        type=int,
        default=1,
        help=(
            "Align actual simulator object[t+offset] with the sample's other fields at t. "
            "The default 1 matches the Vid2Dex/legacy OHM contract."
        ),
    )
    parser.add_argument(
        "--require-exact-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require actual simulator robot root/joint/object state and motion timestep. "
            "Keep enabled for replay/eval initialization alignment."
        ),
    )
    parser.add_argument(
        "--anonymize-source-routing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Write a flat traj_id-only dataset: remove source motion IDs, global "
            "source timesteps, and per-episode collection routing metadata."
        ),
    )
    args = parser.parse_args()
    if args.use_joints_condition:
        try:
            validate_joints_options(args.with_base, args.include_vel, args.include_prev)
        except ValueError as error:
            parser.error(str(error))
    if args.min_epi_len < 0:
        parser.error("--min-epi-len must be non-negative")
    if args.relative_pose_to_base and not args.with_base:
        parser.error("--relative-pose-to-base requires --with-base")
    if args.actual_condition_timestep_offset < 0:
        parser.error("--actual-condition-timestep-offset must be non-negative")
    if args.depth_height <= 0 or args.depth_width <= 0:
        parser.error("--depth-height and --depth-width must be positive")
    if args.depth_normalization_max_m <= 0:
        parser.error("--depth-normalization-max-m must be positive")

    input_path = Path(args.input)
    input_tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    output_arg = Path(args.output)
    output_tar_path = output_arg if output_arg.suffix == ".tar" else output_arg / "data.tar"
    if input_tar_path.resolve() == output_tar_path.resolve():
        parser.error("Input and output tar paths must differ")
    writer = _ProcessedTarWriter(output_tar_path)
    episode_count = 0
    total_steps = 0
    source_episode_count = 0
    skipped_episode_count = 0
    skipped_raw_steps = 0
    skipped_processed_steps = 0
    trajectory_randomization_modes: set[bool] = set()
    trajectory_validation_modes: set[bool] = set()
    try:
        for index, raw in enumerate(iter_rollout_tar(input_tar_path)):
            source_episode_count += 1
            randomize_trajectory = _validate_trajectory_reference_contract(raw)
            trajectory_randomization_modes.add(randomize_trajectory)
            trajectory_validation_modes.add(
                bool(raw.metadata.get("validate_trajectory", False))
            )
            raw_length = int(next(iter(raw.channels.values())).shape[0])
            reference_object_pos = raw.channels.get("reference_object_pos_w")
            has_object = reference_object_pos is not None and (
                reference_object_pos.shape[-2] > 0
                if reference_object_pos.ndim == 3
                else True
            )
            expected_processed_length = raw_length - int(
                args.use_actual_condition and has_object
            ) * args.actual_condition_timestep_offset
            if expected_processed_length < 0:
                expected_processed_length = 0
            if expected_processed_length < args.min_epi_len:
                skipped_episode_count += 1
                skipped_raw_steps += raw_length
                skipped_processed_steps += max(expected_processed_length, 0)
                continue
            if args.require_exact_state:
                exact_state_fields = tuple(
                    name
                    for name in _EXACT_STATE_FIELDS
                    if not (args.anonymize_source_routing and name == "motion_timestep")
                )
                missing = [name for name in exact_state_fields if name not in raw.channels]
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
                use_actual_condition=args.use_actual_condition,
                actual_condition_timestep_offset=args.actual_condition_timestep_offset,
                pc_frame=args.pc_frame,
                with_base=args.with_base,
                relative_pose_to_base=args.relative_pose_to_base,
                include_vel=args.include_vel,
                include_prev=args.include_prev,
                use_joints_condition=args.use_joints_condition,
                use_depth=args.use_depth,
                depth_source=args.depth_source,
                depth_normalization_max_m=args.depth_normalization_max_m,
                depth_output_size=(args.depth_height, args.depth_width),
                depth_crop=tuple(args.depth_crop),
            )
            if args.anonymize_source_routing:
                arrays, metadata = _anonymize_source_routing(
                    arrays,
                    metadata,
                    traj_id=episode_count,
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
            condition_frame_pose = arrays.get("condition_pointcloud_frame_pose")
            expected_frame_pose_shape = (expected_processed_length, 7)
            if (
                condition_frame_pose is None
                or condition_frame_pose.shape != expected_frame_pose_shape
            ):
                raise ValueError(
                    "condition_pointcloud_frame_pose must be the same-time [xyz,xyzw] "
                    f"pose for every processed condition row, expected "
                    f"{expected_frame_pose_shape}, got "
                    f"{None if condition_frame_pose is None else condition_frame_pose.shape}"
                )
            if not np.isfinite(condition_frame_pose).all():
                raise ValueError(
                    "condition_pointcloud_frame_pose contains non-finite values in "
                    f"trajectory {index}"
                )
            if args.use_depth:
                depth_image = arrays.get("depth_image")
                expected_depth_shape = (1, args.depth_height, args.depth_width)
                if depth_image is None or depth_image.shape[1:] != expected_depth_shape:
                    raise ValueError(
                        f"depth_image must be [T,{expected_depth_shape}], got "
                        f"{None if depth_image is None else depth_image.shape}"
                    )
                if not np.isfinite(depth_image).all():
                    raise ValueError(f"depth_image contains non-finite values in trajectory {index}")
            source_key = f"trajectory_{index:06d}"
            output_key = f"trajectory_{episode_count:06d}"
            if not args.anonymize_source_routing:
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
        if len(trajectory_randomization_modes) != 1:
            raise ValueError(
                "One processed tar must not mix randomized and non-randomized raw "
                f"trajectories; observed modes={sorted(trajectory_randomization_modes)}"
            )
        dataset_randomize_trajectory = next(iter(trajectory_randomization_modes))
        if len(trajectory_validation_modes) != 1:
            raise ValueError(
                "One processed tar must not mix trajectory-validation modes; "
                f"observed modes={sorted(trajectory_validation_modes)}"
            )
        dataset_validate_trajectory = next(iter(trajectory_validation_modes))
        dataset_metadata = {
                "input_num_trajectories": source_episode_count,
                "min_epi_len": args.min_epi_len,
                "skipped_short_trajectories": skipped_episode_count,
                "skipped_short_raw_steps": skipped_raw_steps,
                "skipped_short_processed_steps": skipped_processed_steps,
                "use_delta_action": args.use_delta_action,
                "action_type": (
                    "joint_position_delta_action" if args.use_delta_action else "absolute_action"
                ),
                "action_units": "normalized_delta_action" if args.use_delta_action else "normalized_absolute_target",
                "delta_action_reference": (
                    "current_robot_joint_position" if args.use_delta_action else None
                ),
                "delta_action_scaling": (
                    "expert_absolute_action_scales" if args.use_delta_action else None
                ),
                "delta_target_joint_limit": "soft" if args.use_delta_action else None,
                "use_actual_condition": args.use_actual_condition,
                "actual_condition_timestep_offset": (
                    args.actual_condition_timestep_offset
                    if args.use_actual_condition
                    else 0
                ),
                "object_condition_frame_timestep_offset": (
                    args.actual_condition_timestep_offset
                    if args.use_actual_condition
                    else 0
                ),
                "with_base": args.with_base,
                "use_joints_condition": args.use_joints_condition,
                "joints_condition_version": JOINTS_CONDITION_VERSION if args.use_joints_condition else None,
                "motion_condition_timestep_offset": 0,
                "relative_pose_to_base": args.relative_pose_to_base,
                "pc_frame": args.pc_frame,
                "condition_pointcloud_frame_pose_field": "condition_pointcloud_frame_pose",
                "include_vel": args.include_vel,
                "include_prev": args.include_prev,
                "use_depth": args.use_depth,
                "depth_source": args.depth_source if args.use_depth else "disabled",
                "depth_normalization_max_m": (
                    args.depth_normalization_max_m if args.use_depth else None
                ),
                "depth_coordinate_frame": (
                    "ego_camera_projective_x_forward" if args.use_depth else None
                ),
                "depth_shape": (
                    [1, args.depth_height, args.depth_width]
                    if args.use_depth
                    else None
                ),
                "depth_crop": list(args.depth_crop) if args.use_depth else None,
                "base_body_name": "torso_link",
                "base_pose_coordinate_frame": "env_local" if args.with_base else None,
                "base_frame_convention": (
                    "torso_full_v1"
                    if args.with_base or args.include_vel or args.relative_pose_to_base or args.pc_frame == "base"
                    else None
                ),
                "condition_pointcloud_coordinate_frame": (
                    "torso" if args.pc_frame == "base" else "ego_camera"
                ),
                "pointcloud_coordinate_frames": {
                    field: (
                        "torso" if args.pc_frame == "base" else "ego_camera"
                    )
                    for field in (
                        "observation_pointcloud",
                        "condition_pointcloud",
                        "condition_object_pointcloud",
                        "condition_terrain_pointcloud",
                        "synthetic_robot_pointcloud",
                    )
                },
                "motion_condition_remaining_coordinate_frame": (
                    "joint_local" if args.use_joints_condition else
                    "torso" if args.relative_pose_to_base else "ego_camera"
                ),
                "use_synthetic_robot_pointcloud": args.use_synthetic_robot_pointcloud,
                "robot_pointcloud_mode": args.robot_pointcloud_mode,
                "require_exact_state": args.require_exact_state,
                "randomize_trajectory": dataset_randomize_trajectory,
                "validate_trajectory": dataset_validate_trajectory,
                "trajectory_reference_source": (
                    "validated_augmented_reference"
                    if dataset_randomize_trajectory
                    else "source_motion_reference"
                ),
                "trajectory_condition_contract": (
                    "final_validated_reference_body_object_joint_command_contact"
                    if dataset_randomize_trajectory
                    else "source_motion_reference"
                ),
            }
        if args.anonymize_source_routing:
            dataset_metadata.update(
                {
                    "format": "ohm.distill_tar.v13",
                    "trajectory_identity": "traj_id",
                }
            )
        else:
            dataset_metadata["source"] = str(input_tar_path)
        writer.close(dataset_metadata)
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
