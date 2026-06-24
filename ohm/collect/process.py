"""Convert rich raw expert rollouts into the compact distillation schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

from ohm.collect.schema import ProcessedDistillEpisode, RawRolloutEpisode, iter_rollout_tar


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
    if points.shape[0] == 0:
        return np.zeros((count, 3), dtype=np.float32)
    if points.shape[0] <= count:
        out = np.zeros((count, 3), dtype=np.float32)
        out[: points.shape[0]] = points.astype(np.float32)
        return out
    selected = np.empty(count, dtype=np.int64)
    selected[0] = 0
    distances = np.full(points.shape[0], np.inf, dtype=np.float32)
    for index in range(1, count):
        last = points[selected[index - 1]]
        distances = np.minimum(distances, np.sum((points - last) ** 2, axis=-1))
        selected[index] = int(np.argmax(distances))
    return points[selected].astype(np.float32)


def _load_object_template(mesh_paths: tuple[str, ...], point_count: int) -> np.ndarray:
    clouds = []
    for mesh_path in mesh_paths:
        mesh = trimesh.load(Path(mesh_path), force="mesh", process=False)
        if mesh.is_empty:
            continue
        sample_count = max(point_count * 4, point_count, 2048)
        points, _ = trimesh.sample.sample_surface(mesh, sample_count)
        clouds.append(points.astype(np.float32))
    if not clouds:
        return np.zeros((point_count, 3), dtype=np.float32)
    return _farthest_point_sample(np.concatenate(clouds, axis=0), point_count)


def _build_condition_object_pointcloud(
    raw: RawRolloutEpisode,
    object_mesh_paths: tuple[str, ...],
    point_count: int,
) -> np.ndarray | None:
    if point_count <= 0 or not object_mesh_paths:
        return None
    pos = raw.channels.get("reference_object_pos_w")
    quat = raw.channels.get("reference_object_quat_w")
    if pos is None or quat is None:
        return None
    if pos.ndim == 2:
        pos = pos[:, None, :]
    if quat.ndim == 2:
        quat = quat[:, None, :]
    template = _load_object_template(object_mesh_paths, point_count)
    if pos.shape[1] == 1:
        rot = _quat_xyzw_to_matrix(quat[:, 0])
        return (np.einsum("tij,nj->tni", rot, template) + pos[:, 0, None, :]).astype(np.float32)

    per_object = []
    for obj_id in range(pos.shape[1]):
        rot = _quat_xyzw_to_matrix(quat[:, obj_id])
        per_object.append(np.einsum("tij,nj->tni", rot, template) + pos[:, obj_id, None, :])
    return np.concatenate(per_object, axis=1).astype(np.float32)


def _condition_center(raw: RawRolloutEpisode) -> np.ndarray:
    for key in ("reference_root_pos_w", "reference_object_pos_w"):
        value = raw.channels.get(key)
        if value is not None:
            return value[:, 0] if value.ndim == 3 else value
    length = next(iter(raw.channels.values())).shape[0]
    return np.zeros((length, 3), dtype=np.float32)


def _build_condition_terrain_pointcloud(
    raw: RawRolloutEpisode,
    terrain_mesh_paths: tuple[str, ...],
    point_count: int,
) -> np.ndarray | None:
    if point_count <= 0:
        return None
    centers = _condition_center(raw).astype(np.float32)
    if not terrain_mesh_paths:
        side = int(np.ceil(np.sqrt(point_count)))
        axis = np.linspace(-2.0, 2.0, side, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
        template = np.stack([grid_x.reshape(-1), grid_y.reshape(-1), np.zeros(side * side)], axis=-1)
        template = _farthest_point_sample(template.astype(np.float32), point_count)
        points = np.repeat(template[None, :, :], centers.shape[0], axis=0)
        points[..., :2] += centers[:, None, :2]
        return points.astype(np.float32)

    template = _load_object_template(terrain_mesh_paths, max(point_count * 4, point_count))
    env_origin = raw.channels.get("env_origin")
    if env_origin is not None:
        template = template - env_origin[0]
    center = centers[0]
    distance_xy = np.linalg.norm(template[:, :2] - center[None, :2], axis=-1)
    nearby = template[distance_xy <= 3.0]
    if nearby.shape[0] == 0:
        nearby = template
    sampled = _farthest_point_sample(nearby, point_count)
    return np.repeat(sampled[None, :, :], centers.shape[0], axis=0).astype(np.float32)


def _flatten_and_concat(
    raw: RawRolloutEpisode, fields: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, list[int]], dict[str, list[int]]]:
    missing = [field for field in fields if field not in raw.channels]
    if missing:
        raise KeyError(f"Missing raw rollout fields: {missing}. Available: {sorted(raw.channels)}")
    arrays = [raw.channels[field].reshape(raw.channels[field].shape[0], -1) for field in fields]
    slices: dict[str, list[int]] = {}
    shapes: dict[str, list[int]] = {}
    start = 0
    for field, array in zip(fields, arrays):
        end = start + array.shape[1]
        slices[field] = [start, end]
        shapes[field] = list(raw.channels[field].shape[1:])
        start = end
    return np.concatenate(arrays, axis=1).astype(np.float32), slices, shapes


def process_episode(
    raw: RawRolloutEpisode,
    observation_fields: tuple[str, ...],
    condition_fields: tuple[str, ...],
    action_field: str = "action",
    object_mesh_paths: tuple[str, ...] = (),
    terrain_mesh_paths: tuple[str, ...] = (),
    num_condition_points: int | None = None,
    num_object_condition_points: int | None = None,
    num_terrain_condition_points: int | None = None,
) -> ProcessedDistillEpisode:
    """Select raw channels for one explicitly configured student data contract."""
    use_terrain = bool(raw.metadata.get("use_terrain", False))
    condition_count_overridden = num_condition_points is not None
    if num_condition_points is None:
        num_condition_points = int(
            raw.metadata.get(
                "num_observation_points",
                raw.channels.get("observation_pointcloud", np.zeros((1, 1024, 3))).shape[1],
            )
        )
    if use_terrain:
        default_object_count = (
            num_condition_points // 2
            if condition_count_overridden
            else int(raw.metadata.get("num_object_observation_points", num_condition_points // 2))
        )
        object_point_count = num_object_condition_points or default_object_count
        terrain_point_count = num_terrain_condition_points or (num_condition_points - object_point_count)
    else:
        object_point_count = num_object_condition_points or num_condition_points
        terrain_point_count = 0
    if object_point_count < 0 or terrain_point_count < 0:
        raise ValueError("Condition point counts must be non-negative.")
    num_condition_points = object_point_count + terrain_point_count

    condition_object_pointcloud = _build_condition_object_pointcloud(
        raw, object_mesh_paths, object_point_count
    )
    condition_terrain_pointcloud = _build_condition_terrain_pointcloud(
        raw, terrain_mesh_paths, terrain_point_count
    )
    generated_channels = {}
    if condition_object_pointcloud is not None:
        generated_channels["condition_object_pointcloud"] = condition_object_pointcloud
    if condition_terrain_pointcloud is not None:
        generated_channels["condition_terrain_pointcloud"] = condition_terrain_pointcloud
    condition_parts = [
        points for points in (condition_object_pointcloud, condition_terrain_pointcloud) if points is not None
    ]
    if condition_parts:
        generated_channels["condition_pointcloud"] = np.concatenate(condition_parts, axis=1)
    raw = RawRolloutEpisode(channels={**raw.channels, **generated_channels}, metadata=raw.metadata)
    observation, observation_slices, observation_shapes = _flatten_and_concat(raw, observation_fields)
    condition, condition_slices, condition_shapes = _flatten_and_concat(raw, condition_fields)
    action, action_slices, action_shapes = _flatten_and_concat(raw, (action_field,))
    episode = ProcessedDistillEpisode(
        observation=observation,
        condition=condition,
        action=action,
        metadata={
            **raw.metadata,
            "format": "ohm.distill_episode.v2",
            "observation_fields": list(observation_fields),
            "condition_fields": list(condition_fields),
            "action_field": action_field,
            "object_mesh_paths": list(object_mesh_paths),
            "terrain_mesh_paths": list(terrain_mesh_paths),
            "num_condition_points": num_condition_points,
            "num_object_condition_points": object_point_count,
            "num_terrain_condition_points": terrain_point_count,
            "observation_slices": observation_slices,
            "condition_slices": condition_slices,
            "action_slices": action_slices,
            "observation_shapes": observation_shapes,
            "condition_shapes": condition_shapes,
            "action_shapes": action_shapes,
        },
    )
    episode.validate()
    return episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw OHM expert rollouts for distillation")
    parser.add_argument(
        "--input", required=True, help="Directory containing raw episode_*.npz files"
    )
    parser.add_argument("--output", required=True, help="Output directory for processed episodes")
    parser.add_argument(
        "--observation-fields",
        nargs="+",
        required=True,
        help="Raw channels selected as student observations; decide this after collection",
    )
    parser.add_argument(
        "--condition-fields",
        nargs="+",
        required=True,
        help="Raw channels selected as student conditions; decide this after collection",
    )
    parser.add_argument("--action-field", default="action")
    parser.add_argument(
        "--object-mesh-path",
        action="append",
        default=[],
        help="Object mesh path used to build condition_object_pointcloud. Defaults to raw metadata object_mesh_paths.",
    )
    parser.add_argument("--terrain-mesh-path", action="append", default=[])
    parser.add_argument("--num-condition-points", type=int, default=None)
    parser.add_argument("--num-object-condition-points", type=int, default=None)
    parser.add_argument("--num-terrain-condition-points", type=int, default=None)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input)
    tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    episode_count = 0
    for index, raw in enumerate(iter_rollout_tar(tar_path)):
        object_mesh_paths = tuple(args.object_mesh_path or raw.metadata.get("object_mesh_paths", []))
        terrain_mesh_paths = tuple(args.terrain_mesh_path or raw.metadata.get("terrain_mesh_paths", []))
        processed = process_episode(
            raw,
            tuple(args.observation_fields),
            tuple(args.condition_fields),
            args.action_field,
            object_mesh_paths,
            terrain_mesh_paths,
            args.num_condition_points,
            args.num_object_condition_points,
            args.num_terrain_condition_points,
        )
        processed.save(output / f"trajectory_{index:06d}.npz")
        episode_count += 1
    if episode_count == 0:
        raise FileNotFoundError(f"No rollout episodes found in {tar_path}")
    print(f"Processed {episode_count} episodes into {output}")


if __name__ == "__main__":
    main()
