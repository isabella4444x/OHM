"""Convert raw OHM rollouts into a named-array distillation tar."""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import trimesh

from ohm.collect.schema import RawRolloutEpisode, iter_rollout_tar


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
            "format": "ohm.distill_tar.v3",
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


def _quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = quat.astype(np.float32, copy=False)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(norm, 1e-8)
    x, y, z, w = np.moveaxis(quat, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    matrix = np.empty((*quat.shape[:-1], 3, 3), dtype=np.float32)
    matrix[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    matrix[..., 0, 1] = 2.0 * (xy - wz)
    matrix[..., 0, 2] = 2.0 * (xz + wy)
    matrix[..., 1, 0] = 2.0 * (xy + wz)
    matrix[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    matrix[..., 1, 2] = 2.0 * (yz - wx)
    matrix[..., 2, 0] = 2.0 * (xz - wy)
    matrix[..., 2, 1] = 2.0 * (yz + wx)
    matrix[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return matrix


def _farthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if points.shape[0] == 0:
        return np.zeros((count, 3), dtype=np.float32)
    if points.shape[0] <= count:
        indices = np.arange(count) % points.shape[0]
        return points[indices].astype(np.float32)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = 0
    distances = np.full(points.shape[0], np.inf, dtype=np.float32)
    for index in range(1, count):
        last = points[selected[index - 1]]
        distances = np.minimum(distances, np.sum((points - last) ** 2, axis=-1))
        selected[index] = int(np.argmax(distances))
    return points[selected].astype(np.float32)


def _load_object_templates(mesh_paths: tuple[str, ...], point_count: int) -> list[np.ndarray]:
    templates: list[np.ndarray] = []
    per_object_count = max(1, int(np.ceil(point_count / max(len(mesh_paths), 1))))
    for mesh_path in mesh_paths:
        mesh = trimesh.load(Path(mesh_path), force="mesh", process=False)
        if mesh.is_empty:
            templates.append(np.zeros((per_object_count, 3), dtype=np.float32))
            continue
        sample_count = max(per_object_count * 4, 2048)
        points, _ = trimesh.sample.sample_surface(mesh, sample_count)
        templates.append(_farthest_point_sample(points.astype(np.float32), per_object_count))
    return templates


def _as_object_pose(pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    if pos.ndim == 2:
        pos = pos[:, None, :]
    if quat.ndim == 2:
        quat = quat[:, None, :]
    if pos.shape[:2] != quat.shape[:2]:
        raise ValueError(f"Object position/quaternion shapes do not match: {pos.shape}, {quat.shape}")
    return np.concatenate([pos, quat], axis=-1).astype(np.float32)


def _build_object_pointcloud(
    pos: np.ndarray | None,
    quat: np.ndarray | None,
    mesh_paths: tuple[str, ...],
    point_count: int,
) -> np.ndarray | None:
    if point_count <= 0 or not mesh_paths or pos is None or quat is None:
        return None
    if pos.ndim == 2:
        pos = pos[:, None, :]
    if quat.ndim == 2:
        quat = quat[:, None, :]
    if pos.shape[1] != len(mesh_paths):
        if len(mesh_paths) == 1:
            mesh_paths = mesh_paths * pos.shape[1]
        else:
            raise ValueError(
                f"Found {pos.shape[1]} object poses but {len(mesh_paths)} object mesh paths"
            )
    templates = _load_object_templates(mesh_paths, point_count)
    clouds = []
    for object_id, template in enumerate(templates):
        rotation = _quat_xyzw_to_matrix(quat[:, object_id])
        clouds.append(
            np.einsum("tij,nj->tni", rotation, template) + pos[:, object_id, None, :]
        )
    combined = np.concatenate(clouds, axis=1).astype(np.float32)
    if combined.shape[1] == point_count:
        return combined
    return np.stack(
        [_farthest_point_sample(frame, point_count) for frame in combined], axis=0
    ).astype(np.float32)


def _condition_center(channels: dict[str, np.ndarray]) -> np.ndarray:
    for key in ("reference_root_pos_w", "reference_object_pos_w"):
        value = channels.get(key)
        if value is not None:
            return value[:, 0] if value.ndim == 3 else value
    length = next(iter(channels.values())).shape[0]
    return np.zeros((length, 3), dtype=np.float32)


def _build_terrain_pointcloud(
    channels: dict[str, np.ndarray],
    terrain_mesh_paths: tuple[str, ...],
    point_count: int,
) -> np.ndarray | None:
    if point_count <= 0:
        return None
    centers = _condition_center(channels).astype(np.float32)
    if not terrain_mesh_paths:
        side = int(np.ceil(np.sqrt(point_count)))
        axis = np.linspace(-2.0, 2.0, side, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
        template = np.stack(
            [grid_x.reshape(-1), grid_y.reshape(-1), np.zeros(side * side)], axis=-1
        )
        template = _farthest_point_sample(template.astype(np.float32), point_count)
        points = np.repeat(template[None, :, :], centers.shape[0], axis=0)
        points[..., :2] += centers[:, None, :2]
        return points.astype(np.float32)

    templates = _load_object_templates(terrain_mesh_paths, max(point_count * 4, point_count))
    template = np.concatenate(templates, axis=0)
    env_origin = channels.get("env_origin")
    if env_origin is not None:
        template = template - env_origin[0]
    center = centers[0]
    distance_xy = np.linalg.norm(template[:, :2] - center[None, :2], axis=-1)
    nearby = template[distance_xy <= 3.0]
    sampled = _farthest_point_sample(nearby if nearby.shape[0] else template, point_count)
    return np.repeat(sampled[None, :, :], centers.shape[0], axis=0).astype(np.float32)


def _flatten_fields(
    channels: dict[str, np.ndarray], fields: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, list[int]], dict[str, list[int]]]:
    missing = [field for field in fields if field not in channels]
    if missing:
        raise KeyError(f"Missing raw rollout fields: {missing}. Available: {sorted(channels)}")
    arrays = [channels[field].reshape(channels[field].shape[0], -1) for field in fields]
    slices: dict[str, list[int]] = {}
    shapes: dict[str, list[int]] = {}
    start = 0
    for field, array in zip(fields, arrays):
        end = start + array.shape[1]
        slices[field] = [start, end]
        shapes[field] = list(channels[field].shape[1:])
        start = end
    return np.concatenate(arrays, axis=1).astype(np.float32), slices, shapes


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
    proprio_fields: tuple[str, ...],
    hand_condition_fields: tuple[str, ...],
    action_field: str = "action",
    object_mesh_paths: tuple[str, ...] = (),
    terrain_mesh_paths: tuple[str, ...] = (),
    num_condition_points: int | None = None,
    num_object_condition_points: int | None = None,
    num_terrain_condition_points: int | None = None,
    use_actual_object_condition: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build one named-array distillation sample from a raw rollout."""
    use_terrain = bool(raw.metadata.get("use_terrain", False))
    if num_condition_points is None:
        num_condition_points = int(raw.metadata.get("num_observation_points", 1024))
    requested_condition_points = num_condition_points
    if use_terrain:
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
        if use_terrain and num_terrain_condition_points is None:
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
    condition_object_pointcloud = _build_object_pointcloud(
        condition_pos,
        condition_quat,
        object_mesh_paths,
        object_point_count,
    )
    condition_terrain_pointcloud = _build_terrain_pointcloud(
        channels,
        terrain_mesh_paths,
        terrain_point_count,
    )
    if condition_object_pointcloud is None:
        condition_object_pointcloud = np.zeros((length, 0, 3), dtype=np.float32)
    if condition_terrain_pointcloud is None:
        condition_terrain_pointcloud = np.zeros((length, 0, 3), dtype=np.float32)
    condition_pointcloud = np.concatenate(
        [condition_object_pointcloud, condition_terrain_pointcloud], axis=1
    ).astype(np.float32)

    proprio, proprio_slices, proprio_shapes = _flatten_fields(channels, proprio_fields)
    hand_condition, hand_slices, hand_shapes = _flatten_fields(
        channels, hand_condition_fields
    )
    actions = np.asarray(channels[action_field], dtype=np.float32)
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
    camera_pose = np.asarray(channels.get("ego_camera_pose", np.zeros((length, 7))), dtype=np.float32)
    camera_intrinsics = np.asarray(
        channels.get("ego_camera_intrinsics", np.zeros((length, 3, 3))), dtype=np.float32
    )
    observation_pointcloud = np.asarray(
        channels.get("observation_pointcloud", np.zeros((length, 0, 3))), dtype=np.float32
    )
    synthetic_robot_pointcloud = np.asarray(
        channels.get("robot_body_pos_w", np.zeros((length, 0, 3))), dtype=np.float32
    )

    arrays: dict[str, np.ndarray] = {
        "proprio": proprio,
        "hand_condition": hand_condition,
        "motion_condition": hand_condition,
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
        "robot_joint_pos",
        "robot_body_pos_w",
        "robot_body_quat_w",
        "reference_robot_body_pos_w",
        "reference_robot_body_quat_w",
        "reference_body_pos_w",
        "reference_body_quat_w",
        "reference_root_pos_w",
        "reference_root_quat_w",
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
        "format": "ohm.distill_episode.v3",
        "source_length": source_length,
        "proprio_fields": list(proprio_fields),
        "hand_condition_fields": list(hand_condition_fields),
        "action_field": action_field,
        "object_mesh_paths": list(object_mesh_paths),
        "terrain_mesh_paths": list(terrain_mesh_paths),
        "num_condition_points": num_condition_points,
        "num_object_condition_points": object_point_count,
        "num_terrain_condition_points": terrain_point_count,
        "proprio_slices": proprio_slices,
        "proprio_shapes": proprio_shapes,
        "hand_condition_slices": hand_slices,
        "hand_condition_shapes": hand_shapes,
        "use_actual_object_condition": use_actual_object_condition,
        "actual_object_condition_applied": apply_actual_object_condition,
        "actual_condition_timestep_offset": 1 if apply_actual_object_condition else 0,
        "synthetic_robot_pointcloud_source": "robot_body_pos_w_body_centers",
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
    parser.add_argument("--proprio-fields", nargs="+", required=True)
    parser.add_argument("--hand-condition-fields", nargs="+", required=True)
    parser.add_argument("--action-field", default="action")
    parser.add_argument("--object-mesh-path", action="append", default=[])
    parser.add_argument("--terrain-mesh-path", action="append", default=[])
    parser.add_argument("--num-condition-points", type=int, default=None)
    parser.add_argument("--num-object-condition-points", type=int, default=None)
    parser.add_argument("--num-terrain-condition-points", type=int, default=None)
    parser.add_argument("--use-actual-object-condition", action="store_true", default=False)
    args = parser.parse_args()

    input_path = Path(args.input)
    input_tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    output_arg = Path(args.output)
    output_tar_path = output_arg if output_arg.suffix == ".tar" else output_arg / "data.tar"
    writer = _ProcessedTarWriter(output_tar_path)
    episode_count = 0
    total_steps = 0
    try:
        for index, raw in enumerate(iter_rollout_tar(input_tar_path)):
            object_mesh_paths = tuple(
                args.object_mesh_path or raw.metadata.get("object_mesh_paths", [])
            )
            terrain_mesh_paths = tuple(
                args.terrain_mesh_path or raw.metadata.get("terrain_mesh_paths", [])
            )
            arrays, metadata = process_episode(
                raw=raw,
                proprio_fields=tuple(args.proprio_fields),
                hand_condition_fields=tuple(args.hand_condition_fields),
                action_field=args.action_field,
                object_mesh_paths=object_mesh_paths,
                terrain_mesh_paths=terrain_mesh_paths,
                num_condition_points=args.num_condition_points,
                num_object_condition_points=args.num_object_condition_points,
                num_terrain_condition_points=args.num_terrain_condition_points,
                use_actual_object_condition=args.use_actual_object_condition,
            )
            key = f"trajectory_{index:06d}"
            metadata["source_key"] = key
            writer.write(key, arrays, metadata)
            episode_count += 1
            total_steps += int(next(iter(arrays.values())).shape[0])
        if episode_count == 0:
            raise FileNotFoundError(f"No rollout episodes found in {input_tar_path}")
        writer.close(
            {
                "source": str(input_tar_path),
                "use_actual_object_condition": args.use_actual_object_condition,
            }
        )
    except BaseException:
        writer.abort()
        raise
    print(f"Processed {episode_count} episodes / {total_steps} steps into {output_tar_path}")


if __name__ == "__main__":
    main()
