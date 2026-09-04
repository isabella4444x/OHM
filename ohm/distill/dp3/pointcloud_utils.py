"""Camera-frame point-cloud and pose utilities for OHM DP3.

The API mirrors Vid2Dex's DP3 helpers, but uses NumPy/trimesh so offline
processing does not require PyTorch3D. Quaternions are XYZW throughout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    quat = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    x, y, z, w = np.moveaxis(quat, -1, 0)
    matrix = np.empty((*quat.shape[:-1], 3, 3), dtype=np.float32)
    matrix[..., 0, 0] = 1 - 2 * (y * y + z * z)
    matrix[..., 0, 1] = 2 * (x * y - w * z)
    matrix[..., 0, 2] = 2 * (x * z + w * y)
    matrix[..., 1, 0] = 2 * (x * y + w * z)
    matrix[..., 1, 1] = 1 - 2 * (x * x + z * z)
    matrix[..., 1, 2] = 2 * (y * z - w * x)
    matrix[..., 2, 0] = 2 * (x * z - w * y)
    matrix[..., 2, 1] = 2 * (y * z + w * x)
    matrix[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return matrix


def matrix_to_quat_xyzw(matrix: np.ndarray) -> np.ndarray:
    """Convert rotation matrices to normalized XYZW quaternions."""
    matrix = np.asarray(matrix, dtype=np.float32)
    flat = matrix.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4), dtype=np.float32)
    for index, m in enumerate(flat):
        trace = float(np.trace(m))
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            out[index] = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                          (m[1, 0] - m[0, 1]) / s, 0.25 * s)
        else:
            axis = int(np.argmax(np.diag(m)))
            if axis == 0:
                s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
                out[index] = (0.25 * s, (m[0, 1] + m[1, 0]) / s,
                              (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
            elif axis == 1:
                s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
                out[index] = ((m[0, 1] + m[1, 0]) / s, 0.25 * s,
                              (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
            else:
                s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
                out[index] = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                              0.25 * s, (m[1, 0] - m[0, 1]) / s)
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)
    return out.reshape(*matrix.shape[:-2], 4)


def transform_poses_to_camera(
    positions_world: np.ndarray,
    quaternions_world_xyzw: np.ndarray,
    camera_pose_world_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express world/env-local poses in the camera optical frame."""
    camera_pos = camera_pose_world_xyzw[..., :3]
    camera_rot = quat_xyzw_to_matrix(camera_pose_world_xyzw[..., 3:7])
    world_rot = quat_xyzw_to_matrix(quaternions_world_xyzw)
    while camera_pos.ndim < positions_world.ndim:
        camera_pos = camera_pos[..., None, :]
        camera_rot = camera_rot[..., None, :, :]
    camera_rot_inv = np.swapaxes(camera_rot, -1, -2)
    pos_camera = np.einsum("...ij,...j->...i", camera_rot_inv, positions_world - camera_pos)
    rot_camera = camera_rot_inv @ world_rot
    return pos_camera.astype(np.float32), matrix_to_quat_xyzw(rot_camera).astype(np.float32)


def transform_poses_to_base(
    positions_world: np.ndarray,
    quaternions_world_xyzw: np.ndarray,
    base_position_world: np.ndarray,
    base_quaternion_world_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Full body-local transform: R_base(t)^T (p(t)-p_base(t))."""
    base_pose = np.concatenate([base_position_world, base_quaternion_world_xyzw], axis=-1)
    return transform_poses_to_camera(positions_world, quaternions_world_xyzw, base_pose)


def transform_points_to_base(points_world, base_position_world, base_quaternion_world_xyzw):
    """World points to a same-time full body frame, including roll/pitch."""
    base_pose = np.concatenate([base_position_world, base_quaternion_world_xyzw], axis=-1)
    return transform_points_to_camera(points_world, base_pose)


def transform_camera_points_to_base(points_camera, camera_pose_world_xyzw,
                                    base_position_world, base_quaternion_world_xyzw):
    """Camera points to a same-time full body frame."""
    points = np.asarray(points_camera, dtype=np.float32)
    pose = np.asarray(camera_pose_world_xyzw, dtype=np.float32)
    position, rotation = pose[..., :3], quat_xyzw_to_matrix(pose[..., 3:7])
    while position.ndim < points.ndim:
        position = position[..., None, :]
        rotation = rotation[..., None, :, :]
    world = np.einsum("...ij,...j->...i", rotation, points) + position
    return transform_points_to_base(world, base_position_world, base_quaternion_world_xyzw)


def heading_rotation_from_quat_xyzw(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Return the yaw-only local-to-world rotation represented by a base pose."""
    base_rotation = quat_xyzw_to_matrix(quaternion_xyzw)
    yaw = np.arctan2(base_rotation[..., 1, 0], base_rotation[..., 0, 0])
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    heading_rotation = np.zeros((*yaw.shape, 3, 3), dtype=np.float32)
    heading_rotation[..., 0, 0] = cosine
    heading_rotation[..., 0, 1] = -sine
    heading_rotation[..., 1, 0] = sine
    heading_rotation[..., 1, 1] = cosine
    heading_rotation[..., 2, 2] = 1.0
    return heading_rotation


def transform_poses_to_base_heading(
    positions_world: np.ndarray,
    quaternions_world_xyzw: np.ndarray,
    base_position_world: np.ndarray,
    base_quaternion_world_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Express poses in the yaw-only heading frame centered at ``base_position_world``."""
    base_position = np.asarray(base_position_world, dtype=np.float32)
    heading_rotation = heading_rotation_from_quat_xyzw(base_quaternion_world_xyzw)
    world_rotation = quat_xyzw_to_matrix(quaternions_world_xyzw)
    while base_position.ndim < positions_world.ndim:
        base_position = base_position[..., None, :]
        heading_rotation = heading_rotation[..., None, :, :]
    heading_rotation_inv = np.swapaxes(heading_rotation, -1, -2)
    relative_position = np.einsum(
        "...ij,...j->...i",
        heading_rotation_inv,
        positions_world - base_position,
    )
    relative_rotation = heading_rotation_inv @ world_rotation
    return (
        relative_position.astype(np.float32),
        matrix_to_quat_xyzw(relative_rotation).astype(np.float32),
    )


def transform_points_to_camera(points_world: np.ndarray, camera_pose_world_xyzw: np.ndarray) -> np.ndarray:
    camera_pos = camera_pose_world_xyzw[..., :3]
    camera_rot_inv = np.swapaxes(
        quat_xyzw_to_matrix(camera_pose_world_xyzw[..., 3:7]), -1, -2
    )
    while camera_pos.ndim < points_world.ndim:
        camera_pos = camera_pos[..., None, :]
        camera_rot_inv = camera_rot_inv[..., None, :, :]
    return np.einsum("...ij,...j->...i", camera_rot_inv, points_world - camera_pos).astype(np.float32)


def transform_points_to_base_heading(
    points_world: np.ndarray,
    base_position_world: np.ndarray,
    base_quaternion_world_xyzw: np.ndarray,
) -> np.ndarray:
    """Express world/env-local points in the yaw-only frame of the pelvis."""
    points_world = np.asarray(points_world, dtype=np.float32)
    base_position = np.asarray(base_position_world, dtype=np.float32)
    heading_rotation_inv = np.swapaxes(
        heading_rotation_from_quat_xyzw(base_quaternion_world_xyzw), -1, -2
    )
    while base_position.ndim < points_world.ndim:
        base_position = base_position[..., None, :]
        heading_rotation_inv = heading_rotation_inv[..., None, :, :]
    return np.einsum(
        "...ij,...j->...i", heading_rotation_inv, points_world - base_position
    ).astype(np.float32)


def transform_camera_points_to_base_heading(
    points_camera: np.ndarray,
    camera_pose_world_xyzw: np.ndarray,
    base_position_world: np.ndarray,
    base_quaternion_world_xyzw: np.ndarray,
) -> np.ndarray:
    """Express camera-frame points in the same-time pelvis heading frame."""
    points_camera = np.asarray(points_camera, dtype=np.float32)
    camera_pose = np.asarray(camera_pose_world_xyzw, dtype=np.float32)
    camera_position = camera_pose[..., :3]
    camera_rotation = quat_xyzw_to_matrix(camera_pose[..., 3:7])
    while camera_position.ndim < points_camera.ndim:
        camera_position = camera_position[..., None, :]
        camera_rotation = camera_rotation[..., None, :, :]
    points_world = (
        np.einsum("...ij,...j->...i", camera_rotation, points_camera)
        + camera_position
    )
    return transform_points_to_base_heading(
        points_world,
        base_position_world,
        base_quaternion_world_xyzw,
    )


def farthest_point_sample(points: np.ndarray, count: int) -> np.ndarray:
    if count <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(points) == 0:
        return np.zeros((count, 3), dtype=np.float32)
    if len(points) <= count:
        return points[np.arange(count) % len(points)].astype(np.float32)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = 0
    distance = np.full(len(points), np.inf, dtype=np.float32)
    for index in range(1, count):
        distance = np.minimum(distance, np.sum((points - points[selected[index - 1]]) ** 2, axis=-1))
        selected[index] = int(np.argmax(distance))
    return points[selected].astype(np.float32)


RobotPointcloudMode = Literal["hands", "foots", "both", "whole_body"]

ROBOT_POINTCLOUD_LINKS: dict[str, tuple[str, ...]] = {
    "hands": (
        "left_elbow_link",
        "left_wrist_roll_link",
        "left_wrist_pitch_link",
        "left_wrist_yaw_link",
        "right_elbow_link",
        "right_wrist_roll_link",
        "right_wrist_pitch_link",
        "right_wrist_yaw_link",
    ),
    "foots": (
        "left_knee_link",
        "left_ankle_pitch_link",
        "left_ankle_roll_link",
        "right_knee_link",
        "right_ankle_pitch_link",
        "right_ankle_roll_link",
    ),
}
ROBOT_POINTCLOUD_LINKS["both"] = (
    ROBOT_POINTCLOUD_LINKS["hands"] + ROBOT_POINTCLOUD_LINKS["foots"]
)
ROBOT_POINTCLOUD_MODES = frozenset((*ROBOT_POINTCLOUD_LINKS.keys(), "whole_body"))


def select_robot_pointcloud_links(
    robot_link_names: Sequence[str],
    mode: RobotPointcloudMode = "both",
) -> list[tuple[int, str]]:
    """Return indexed links used for synthetic robot point-cloud generation.

    hands/foots intentionally mirror the ego raycaster camera segmentation link
    sets in ``wbt_pointcloud_manager.py``.
    """
    if mode not in ROBOT_POINTCLOUD_MODES:
        raise ValueError(
            f"Invalid robot pointcloud mode {mode!r}; expected one of "
            f"{sorted(ROBOT_POINTCLOUD_MODES)}"
        )
    indexed_names = [(index, str(name)) for index, name in enumerate(robot_link_names)]
    if mode == "whole_body":
        return indexed_names
    keep = set(ROBOT_POINTCLOUD_LINKS[mode])
    return [(index, name) for index, name in indexed_names if name in keep]


class TemplateLibrary:
    """Caches object meshes and per-link robot templates."""

    def __init__(self) -> None:
        self._objects: dict[str, np.ndarray] = {}
        self._object_layouts: dict[tuple[str, int], np.ndarray] = {}
        self._robots: dict[str, dict[str, np.ndarray]] = {}
        self._robot_layouts: dict[
            tuple[str, tuple[str, ...], int | None, str],
            tuple[np.ndarray, np.ndarray],
        ] = {}

    def get_object_template(self, path: str, sample_count: int = 4096) -> np.ndarray:
        key = str(Path(path).expanduser().resolve())
        if key not in self._objects:
            path_obj = Path(key)
            if path_obj.suffix.lower() == ".npy":
                points = np.load(path_obj, allow_pickle=False)
            elif path_obj.suffix.lower() == ".npz":
                data = np.load(path_obj, allow_pickle=False)
                if "points" not in data.files:
                    raise ValueError(f"Object point-cloud file must contain a 'points' array: {path_obj}")
                points = data["points"]
            else:
                mesh = trimesh.load(key, force="mesh", process=False)
                points, _ = trimesh.sample.sample_surface(mesh, sample_count)
            points = np.asarray(points, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError(f"Object point cloud must have shape (N, 3), got {points.shape}: {path_obj}")
            self._objects[key] = points
        return self._objects[key]

    def get_sampled_object_template(self, path: str, sample_count: int) -> np.ndarray:
        key = (str(Path(path).expanduser().resolve()), int(sample_count))
        if key not in self._object_layouts:
            self._object_layouts[key] = farthest_point_sample(
                self.get_object_template(path),
                sample_count,
            )
        return self._object_layouts[key]

    def get_robot_templates(self, path: str) -> dict[str, np.ndarray]:
        key = str(Path(path).expanduser().resolve())
        if key not in self._robots:
            self._robots[key] = _load_robot_templates(Path(key))
        return self._robots[key]


def _rpy_matrix(rpy: str | None) -> np.ndarray:
    r, p, y = (float(v) for v in (rpy or "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]], dtype=np.float32)


def _load_robot_templates(
    path: Path,
    sample_count_per_visual: int | None = None,
) -> dict[str, np.ndarray]:
    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=False)
        return {name: np.asarray(data[name], dtype=np.float32) for name in data.files}
    if path.suffix.lower() != ".urdf":
        raise ValueError(f"Robot template must be .npz or .urdf, got {path}")
    root = ET.parse(path).getroot()
    templates: dict[str, np.ndarray] = {}
    for link in root.findall("link"):
        pieces: list[np.ndarray] = []
        for visual in link.findall("visual"):
            geometry = visual.find("geometry")
            if geometry is None:
                continue
            mesh_node = geometry.find("mesh")
            if mesh_node is not None:
                mesh_path = mesh_node.get("filename", "").replace("package://", "")
                mesh_path = Path(mesh_path)
                if not mesh_path.is_absolute():
                    mesh_path = path.parent / mesh_path
                mesh = trimesh.load(mesh_path, force="mesh", process=False)
                scale = np.fromstring(mesh_node.get("scale", "1 1 1"), sep=" ", dtype=np.float32)
                mesh.apply_scale(scale)
            elif geometry.find("sphere") is not None:
                mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(geometry.find("sphere").get("radius")))
            elif geometry.find("box") is not None:
                mesh = trimesh.creation.box(np.fromstring(geometry.find("box").get("size"), sep=" "))
            elif geometry.find("cylinder") is not None:
                node = geometry.find("cylinder")
                mesh = trimesh.creation.cylinder(radius=float(node.get("radius")), height=float(node.get("length")))
            else:
                continue
            origin = visual.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
            rotation = _rpy_matrix(origin.get("rpy") if origin is not None else None)
            sample_count = (
                int(sample_count_per_visual)
                if sample_count_per_visual is not None
                else max(256, min(4096, len(mesh.faces) * 4))
            )
            points, _ = trimesh.sample.sample_surface(mesh, sample_count)
            pieces.append((points @ rotation.T + xyz).astype(np.float32))
        if pieces:
            templates[link.get("name")] = np.concatenate(pieces, axis=0)
    return templates


def build_robot_pointcloud(
    robot_link_pose_cam: np.ndarray,
    robot_link_names: Sequence[str],
    robot_pointcloud_path: str,
    templates: TemplateLibrary,
    sample_count: int | None = None,
    mode: RobotPointcloudMode = "both",
) -> np.ndarray:
    """Build a camera-frame robot cloud from selected per-link mesh templates.

    Args:
        robot_link_pose_cam: ``[..., num_links, 7]`` link poses in camera frame, XYZW.
        robot_link_names: Link names aligned with ``robot_link_pose_cam``.
        robot_pointcloud_path: Per-link ``.npz`` template path or robot URDF.
        templates: Shared template/cache object.
        sample_count: Optional farthest-point-sampled output count.
        mode: ``hands``, ``foots``, ``both`` (hands + foots), or ``whole_body``.
            The default is ``both`` to match the robot parts segmented by the
            OHM ego raycaster camera for distillation data.
    """
    poses = np.asarray(robot_link_pose_cam, dtype=np.float32)
    if sample_count == 0:
        return np.zeros((*poses.shape[:-2], 0, 3), dtype=np.float32)
    selected_links = select_robot_pointcloud_links(robot_link_names, mode)
    cache_key = (
        str(Path(robot_pointcloud_path).expanduser().resolve()),
        tuple(name for _, name in selected_links),
        sample_count,
        mode,
    )
    cached = templates._robot_layouts.get(cache_key)
    if cached is None:
        library = templates.get_robot_templates(robot_pointcloud_path)
        available_links = [
            (link_index, name, library[name])
            for link_index, name in selected_links
            if name in library and len(library[name])
        ]
        if not available_links:
            available = ", ".join(sorted(library.keys())[:16])
            raise ValueError(
                f"No robot mesh templates matched mode={mode!r}. "
                f"Selected links: {[name for _, name in selected_links]}. "
                f"First available templates: {available}"
            )
        if sample_count is None:
            quotas: list[int | None] = [None] * len(available_links)
        else:
            base, remainder = divmod(int(sample_count), len(available_links))
            quotas = [base + int(index < remainder) for index in range(len(available_links))]
        points: list[np.ndarray] = []
        link_indices: list[np.ndarray] = []
        for (link_index, _, template), quota in zip(available_links, quotas, strict=True):
            sampled = template if quota is None else farthest_point_sample(template, quota)
            if len(sampled):
                points.append(sampled)
                link_indices.append(np.full(len(sampled), link_index, dtype=np.int64))
        full = np.concatenate(points)
        indices = np.concatenate(link_indices)
        if sample_count is not None and len(full) != sample_count:
            raise RuntimeError(
                f"Robot point quota produced {len(full)} points, expected {sample_count}"
            )
        templates._robot_layouts[cache_key] = (full, indices)
    else:
        full, indices = cached
    output = np.empty((*poses.shape[:-2], len(full), 3), dtype=np.float32)
    rotations = quat_xyzw_to_matrix(poses[..., 3:7])
    for link_index in np.unique(indices):
        mask = indices == link_index
        output[..., mask, :] = (
            np.einsum("...ij,nj->...ni", rotations[..., link_index, :, :], full[mask])
            + poses[..., link_index, None, :3]
        )
    return output


def build_condition_pointcloud(
    object_poses_cam: np.ndarray,
    object_mesh_paths: Sequence[str],
    templates: TemplateLibrary,
    sample_count: int | None = None,
    object_scales: np.ndarray | None = None,
) -> np.ndarray:
    poses = np.asarray(object_poses_cam, dtype=np.float32)
    # Scale in the object's local axes, never camera/base axes. Broadcast
    # static episode [O,3] or online [E,O,3] across leading pose dimensions.
    scales = np.ones((*poses.shape[:-1], 3), dtype=np.float32)
    if object_scales is not None:
        value = np.asarray(object_scales, dtype=np.float32)
        if not np.isfinite(value).all() or (value <= 0).any():
            raise ValueError("Object scales must be finite and positive")
        scales = np.broadcast_to(value, scales.shape)
    clouds = []
    if sample_count is None:
        quotas: list[int | None] = [None] * len(object_mesh_paths)
    elif object_mesh_paths:
        base, remainder = divmod(int(sample_count), len(object_mesh_paths))
        quotas = [base + int(index < remainder) for index in range(len(object_mesh_paths))]
    else:
        quotas = []
    for index, (path, quota) in enumerate(zip(object_mesh_paths, quotas, strict=True)):
        template = (
            templates.get_object_template(path)
            if quota is None
            else templates.get_sampled_object_template(path, quota)
        )
        rotation = quat_xyzw_to_matrix(poses[..., index, 3:7])
        scaled_template = template * scales[..., index, None, :]
        clouds.append(np.einsum("...ij,...nj->...ni", rotation, scaled_template) + poses[..., index, None, :3])
    combined = np.concatenate(clouds, axis=-2) if clouds else np.zeros((*poses.shape[:-2], 0, 3), np.float32)
    if sample_count is not None and combined.shape[-2] != sample_count:
        raise RuntimeError(
            f"Object point quota produced {combined.shape[-2]} points, expected {sample_count}"
        )
    return combined.astype(np.float32)


def build_terrain_pointcloud(
    centers_world: np.ndarray,
    terrain_mesh_paths: Sequence[str],
    templates: TemplateLibrary,
    sample_count: int,
    env_origin: np.ndarray | None = None,
) -> np.ndarray:
    """Build a local world-frame terrain cloud; callers may convert it to camera frame."""
    centers = np.asarray(centers_world, dtype=np.float32)
    if sample_count <= 0:
        return np.zeros((len(centers), 0, 3), dtype=np.float32)
    if not terrain_mesh_paths:
        side = int(np.ceil(np.sqrt(sample_count)))
        axis = np.linspace(-2.0, 2.0, side, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(axis, axis, indexing="xy")
        template = np.stack((grid_x.ravel(), grid_y.ravel(), np.zeros(side * side)), axis=-1)
        sampled = farthest_point_sample(template.astype(np.float32), sample_count)
        result = np.repeat(sampled[None], len(centers), axis=0)
        result[..., :2] += centers[:, None, :2]
        return result.astype(np.float32)
    full = np.concatenate(
        [templates.get_object_template(path, max(sample_count * 4, 2048)) for path in terrain_mesh_paths]
    )
    if env_origin is not None:
        full = full - np.asarray(env_origin, dtype=np.float32)
    distance = np.linalg.norm(full[:, :2] - centers[0, None, :2], axis=-1)
    nearby = full[distance <= 3.0]
    sampled = farthest_point_sample(nearby if len(nearby) else full, sample_count)
    return np.repeat(sampled[None], len(centers), axis=0).astype(np.float32)
