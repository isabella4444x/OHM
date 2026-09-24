"""Compute per-frame body-part contacts for an OHM converted motion."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from ohm.contact_mapping import (
    CONTACT_PART_NAMES,
    CONTACT_TARGET_NAMES,
    G1_CONTACT_POINT_SPECS,
)
from ohm.retarget.config_types.data_type import SMPLH_DEMO_JOINTS


def _name(model: mujoco.MjModel, object_type: mujoco.mjtObj, index: int) -> str:
    return mujoco.mj_id2name(model, object_type, index) or f"unnamed_{index}"


def _load_model(scene_xml: Path) -> mujoco.MjModel:
    """Load a scene, repairing legacy climbing meshdir resolution in a temporary file."""
    try:
        return mujoco.MjModel.from_xml_path(str(scene_xml))
    except ValueError as original_error:
        text = scene_xml.read_text()
        repaired = re.sub(r'meshdir="[^"]+"', 'meshdir="."', text, count=1)
        if repaired == text:
            raise original_error
        temporary_xml = scene_xml.with_name(f".{scene_xml.stem}.contact_tmp_{os.getpid()}.xml")
        temporary_xml.write_text(repaired)
        try:
            return mujoco.MjModel.from_xml_path(str(temporary_xml))
        finally:
            temporary_xml.unlink(missing_ok=True)


def _descendants(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    descendants = {root_body_id}
    changed = True
    while changed:
        changed = False
        for body_id in range(model.nbody):
            if body_id not in descendants and int(model.body_parentid[body_id]) in descendants:
                descendants.add(body_id)
                changed = True
    return descendants


def _collision_geoms_for_bodies(model: mujoco.MjModel, body_ids: set[int]) -> list[int]:
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in body_ids
        and (int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0)
    ]


def _find_robot_and_target_bodies(
    model: mujoco.MjModel,
) -> tuple[set[int], set[int], set[int]]:
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        raise ValueError("Scene must contain a robot root body named 'pelvis'")
    robot_body_ids = _descendants(model, pelvis_id)

    object_body_ids: set[int] = set()
    for joint_id in range(model.njnt):
        body_id = int(model.jnt_bodyid[joint_id])
        if body_id in robot_body_ids:
            continue
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            object_body_ids.update(_descendants(model, body_id))

    terrain_body_ids = set(range(model.nbody)) - robot_body_ids - object_body_ids
    return robot_body_ids, object_body_ids, terrain_body_ids


def _contact_body_map(
    model: mujoco.MjModel,
    robot_body_ids: set[int],
) -> tuple[list[int], list[str]]:
    selected_ids = []
    selected_names = []
    for spec in G1_CONTACT_POINT_SPECS:
        body_id = -1
        for candidate in spec.mujoco_body_candidates:
            candidate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
            if candidate_id in robot_body_ids and _collision_geoms_for_bodies(model, {candidate_id}):
                body_id = candidate_id
                break
        if body_id < 0:
            raise ValueError(
                f"No collision body found for canonical contact point {spec.human_keypoint}: "
                f"{spec.mujoco_body_candidates}"
            )
        selected_ids.append(body_id)
        selected_names.append(_name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
    return selected_ids, selected_names


def _set_motion_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pos: np.ndarray,
    joint_names: list[str],
    object_pos: np.ndarray | None,
    object_quat_wxyz: np.ndarray | None,
    robot_body_ids: set[int],
    object_body_ids: set[int],
) -> None:
    data.qpos[:] = model.qpos0
    robot_free_joints = [
        joint_id
        for joint_id in range(model.njnt)
        if int(model.jnt_bodyid[joint_id]) in robot_body_ids
        and int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if len(robot_free_joints) != 1:
        raise ValueError(f"Expected one robot free joint, found {len(robot_free_joints)}")
    root_qpos_address = int(model.jnt_qposadr[robot_free_joints[0]])
    data.qpos[root_qpos_address : root_qpos_address + 7] = joint_pos[:7]

    for motion_joint_index, joint_name in enumerate(joint_names):
        model_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if model_joint_id < 0:
            raise KeyError(f"Motion joint '{joint_name}' is missing from the scene model")
        data.qpos[int(model.jnt_qposadr[model_joint_id])] = joint_pos[7 + motion_joint_index]

    if object_pos is not None and object_quat_wxyz is not None:
        object_free_joints = [
            joint_id
            for joint_id in range(model.njnt)
            if int(model.jnt_bodyid[joint_id]) in object_body_ids
            and int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(object_free_joints) != 1:
            raise ValueError(
                f"Motion has object pose but scene contains {len(object_free_joints)} object free joints"
            )
        object_qpos_address = int(model.jnt_qposadr[object_free_joints[0]])
        data.qpos[object_qpos_address : object_qpos_address + 3] = object_pos
        data.qpos[object_qpos_address + 3 : object_qpos_address + 7] = object_quat_wxyz
    mujoco.mj_forward(model, data)


def _minimum_geom_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    query_geom_ids: list[int],
    target_geom_ids: list[int],
    distance_limit: float,
) -> tuple[float, np.ndarray]:
    minimum_distance = float("inf")
    closest_query_point = np.zeros(3, dtype=np.float32)
    from_to = np.zeros(6, dtype=np.float64)
    for query_geom_id in query_geom_ids:
        for target_geom_id in target_geom_ids:
            distance = float(
                mujoco.mj_geomDistance(
                    model,
                    data,
                    query_geom_id,
                    target_geom_id,
                    distance_limit,
                    from_to,
                )
            )
            if distance < minimum_distance:
                minimum_distance = distance
                closest_query_point = from_to[:3].astype(np.float32, copy=True)
    return minimum_distance, closest_query_point


def compute_contacts(
    motion: dict[str, np.ndarray],
    scene_xml: Path,
    object_contact_threshold: float,
    terrain_contact_threshold: float,
    distance_limit: float,
    static_object_bodies: tuple[str, ...] = (),
) -> dict[str, np.ndarray]:
    """Compute bool contacts for semantic parts and their constituent keypoint bodies."""
    model = _load_model(scene_xml)
    data = mujoco.MjData(model)
    robot_body_ids, object_body_ids, terrain_body_ids = _find_robot_and_target_bodies(model)
    # Fixed support furniture is an object target, distinct from the floor.
    for name in static_object_bodies:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id <= 0 or body_id in robot_body_ids:
            raise ValueError(f"Invalid static object body: {name}")
        bodies = _descendants(model, body_id)
        object_body_ids.update(bodies)
        terrain_body_ids.difference_update(bodies)
    keypoint_body_ids, keypoint_body_names = _contact_body_map(model, robot_body_ids)
    if not keypoint_body_ids:
        raise ValueError("No hand/arm/foot/leg contact bodies were found in the scene model")

    target_geom_ids = {
        "object": _collision_geoms_for_bodies(model, object_body_ids),
        "terrain": _collision_geoms_for_bodies(model, terrain_body_ids),
    }
    thresholds = {
        "object": object_contact_threshold,
        "terrain": terrain_contact_threshold,
    }
    keypoint_geom_ids = {
        body_id: _collision_geoms_for_bodies(model, {body_id}) for body_id in keypoint_body_ids
    }

    joint_pos = motion["joint_pos"]
    joint_names = [str(name) for name in motion["joint_names"].tolist()]
    object_positions = motion.get("object_pos_w")
    object_quaternions = motion.get("object_quat_w")
    frame_count = int(joint_pos.shape[0])
    part_names = CONTACT_PART_NAMES
    keypoint_names = [spec.human_keypoint for spec in G1_CONTACT_POINT_SPECS]
    keypoint_parts = [spec.part for spec in G1_CONTACT_POINT_SPECS]
    target_names = CONTACT_TARGET_NAMES

    keypoint_distance = np.full(
        (frame_count, len(keypoint_body_ids), len(target_names)), np.inf, dtype=np.float32
    )
    keypoint_position = np.zeros(
        (frame_count, len(keypoint_body_ids), len(target_names), 3), dtype=np.float32
    )
    for frame in range(frame_count):
        _set_motion_frame(
            model=model,
            data=data,
            joint_pos=joint_pos[frame],
            joint_names=joint_names,
            object_pos=None if object_positions is None else object_positions[frame],
            object_quat_wxyz=None if object_quaternions is None else object_quaternions[frame],
            robot_body_ids=robot_body_ids,
            object_body_ids=object_body_ids,
        )
        for keypoint_index, body_id in enumerate(keypoint_body_ids):
            for target_index, target_name in enumerate(target_names):
                if not target_geom_ids[target_name]:
                    continue
                distance, position = _minimum_geom_distance(
                    model,
                    data,
                    keypoint_geom_ids[body_id],
                    target_geom_ids[target_name],
                    distance_limit,
                )
                keypoint_distance[frame, keypoint_index, target_index] = distance
                keypoint_position[frame, keypoint_index, target_index] = position

    keypoint_thresholds = np.asarray(
        [thresholds[target_name] for target_name in target_names], dtype=np.float32
    )
    keypoint_contact = keypoint_distance <= keypoint_thresholds[None, None, :]

    part_contact, part_distance, part_position = _aggregate_point_contacts(
        keypoint_distance,
        keypoint_position,
        keypoint_names,
        keypoint_parts,
        keypoint_thresholds,
    )
    metadata = {
        "format": "ohm.motion_contact.v2",
        "scene_xml": str(scene_xml),
        "part_names": list(part_names),
        "keypoint_names": keypoint_names,
        "target_names": list(target_names),
        "keypoint_robot_bodies": dict(zip(keypoint_names, keypoint_body_names)),
        "part_keypoints": {
            part_name: [
                spec.human_keypoint for spec in G1_CONTACT_POINT_SPECS if spec.part == part_name
            ]
            for part_name in part_names
        },
        "object_contact_threshold": object_contact_threshold,
        "terrain_contact_threshold": terrain_contact_threshold,
        "distance_limit": distance_limit,
        "object_target_geoms": [
            _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            for geom_id in target_geom_ids["object"]
        ],
        "terrain_target_geoms": [
            _name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            for geom_id in target_geom_ids["terrain"]
        ],
    }
    return {
        "contact": part_contact,
        "contact_distance": part_distance,
        "contact_position_w": part_position,
        "contact_part_names": np.asarray(part_names),
        "contact_keypoint": keypoint_contact,
        "contact_keypoint_distance": keypoint_distance,
        "contact_keypoint_position_w": keypoint_position,
        "contact_keypoint_names": np.asarray(keypoint_names),
        "contact_target_names": np.asarray(target_names),
        "contact_metadata_json": np.asarray(json.dumps(metadata)),
    }


def _aggregate_point_contacts(
    keypoint_distance: np.ndarray,
    keypoint_position: np.ndarray,
    keypoint_names: list[str],
    keypoint_parts: list[str],
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_count = keypoint_distance.shape[0]
    part_names = CONTACT_PART_NAMES
    part_distance = np.full(
        (frame_count, len(part_names), len(CONTACT_TARGET_NAMES)), np.inf, dtype=np.float32
    )
    part_position = np.zeros(
        (frame_count, len(part_names), len(CONTACT_TARGET_NAMES), 3), dtype=np.float32
    )
    for part_index, part_name in enumerate(part_names):
        indices = [index for index, keypoint_part in enumerate(keypoint_parts) if keypoint_part == part_name]
        if not indices:
            continue
        distances = keypoint_distance[:, indices, :]
        minimum_indices = np.argmin(distances, axis=1)
        part_distance[:, part_index, :] = np.min(distances, axis=1)
        for frame in range(frame_count):
            for target_index in range(len(CONTACT_TARGET_NAMES)):
                local_index = int(minimum_indices[frame, target_index])
                part_position[frame, part_index, target_index] = keypoint_position[
                    frame, indices[local_index], target_index
                ]
    return part_distance <= thresholds[None, None, :], part_distance, part_position


def compute_human_contacts(
    human_motion_file: Path,
    output_frames: int,
    object_mesh_path: Path | None,
    object_contact_threshold: float,
    terrain_contact_threshold: float,
    wrist_object_radius: float,
) -> dict[str, np.ndarray]:
    """Compute contacts from original SMPL-H tracked joints and resample to robot time."""
    import torch

    source = torch.load(human_motion_file, map_location="cpu", weights_only=False)
    if not isinstance(source, torch.Tensor) or source.ndim != 2 or source.shape[1] < 325:
        raise ValueError(
            f"Expected an InterMimic/OMOMO tensor [T, >=325], got {type(source)} "
            f"with shape {getattr(source, 'shape', None)}"
        )
    source_np = source.detach().cpu().numpy()
    all_human_joints = source_np[:, 162 : 162 + 52 * 3].reshape(-1, 52, 3).astype(np.float32)
    object_pose = source_np[:, 318:325][:, [6, 3, 4, 5, 0, 1, 2]].astype(np.float32)
    all_keypoint_names = list(SMPLH_DEMO_JOINTS)
    keypoint_names = [spec.human_keypoint for spec in G1_CONTACT_POINT_SPECS]
    keypoint_parts = [spec.part for spec in G1_CONTACT_POINT_SPECS]
    keypoint_indices = [all_keypoint_names.index(name) for name in keypoint_names]
    human_joints = all_human_joints[:, keypoint_indices]
    frame_count = human_joints.shape[0]

    keypoint_distance = np.full(
        (frame_count, len(keypoint_names), len(CONTACT_TARGET_NAMES)), np.inf, dtype=np.float32
    )
    keypoint_position = np.zeros(
        (frame_count, len(keypoint_names), len(CONTACT_TARGET_NAMES), 3), dtype=np.float32
    )
    if object_mesh_path is not None:
        object_mesh = trimesh.load(object_mesh_path, force="mesh", process=False)
        if object_mesh.is_empty:
            raise ValueError(f"Object mesh is empty: {object_mesh_path}")
        for frame in range(frame_count):
            object_quat_wxyz = object_pose[frame, :4]
            object_position = object_pose[frame, 4:]
            rotation = Rotation.from_quat(object_quat_wxyz, scalar_first=True).as_matrix()
            joints_object = (human_joints[frame] - object_position) @ rotation
            closest_object, distance, _ = trimesh.proximity.closest_point(
                object_mesh, joints_object
            )
            keypoint_distance[frame, :, 0] = distance.astype(np.float32)
            keypoint_position[frame, :, 0] = (
                closest_object @ rotation.T + object_position
            ).astype(np.float32)

    toe_indices = [all_keypoint_names.index("L_Toe"), all_keypoint_names.index("R_Toe")]
    ground_height = float(np.min(all_human_joints[:, toe_indices, 2]))
    keypoint_distance[:, :, 1] = human_joints[:, :, 2] - ground_height
    keypoint_position[:, :, 1] = human_joints
    keypoint_position[:, :, 1, 2] = ground_height
    thresholds = np.asarray(
        [object_contact_threshold, terrain_contact_threshold], dtype=np.float32
    )
    keypoint_center_distance = keypoint_distance.copy()
    object_target_index = CONTACT_TARGET_NAMES.index("object")
    for wrist_name in ("L_Wrist", "R_Wrist"):
        keypoint_distance[:, keypoint_names.index(wrist_name), object_target_index] -= (
            wrist_object_radius
        )
    keypoint_contact = keypoint_distance <= thresholds[None, None, :]
    part_contact, part_distance, part_position = _aggregate_point_contacts(
        keypoint_distance,
        keypoint_position,
        keypoint_names,
        keypoint_parts,
        thresholds,
    )

    if output_frames != frame_count:
        source_indices = np.rint(np.linspace(0, frame_count - 1, output_frames)).astype(np.int64)
        keypoint_contact = keypoint_contact[source_indices]
        keypoint_distance = keypoint_distance[source_indices]
        keypoint_center_distance = keypoint_center_distance[source_indices]
        keypoint_position = keypoint_position[source_indices]
        part_contact = part_contact[source_indices]
        part_distance = part_distance[source_indices]
        part_position = part_position[source_indices]
    metadata = {
        "format": "ohm.human_motion_contact.v2",
        "human_motion_file": str(human_motion_file),
        "object_mesh_path": None if object_mesh_path is None else str(object_mesh_path),
        "source_frames": frame_count,
        "output_frames": output_frames,
        "ground_height": ground_height,
        "part_names": list(CONTACT_PART_NAMES),
        "keypoint_names": keypoint_names,
        "target_names": list(CONTACT_TARGET_NAMES),
        "object_contact_threshold": object_contact_threshold,
        "terrain_contact_threshold": terrain_contact_threshold,
        "wrist_object_radius": wrist_object_radius,
    }
    return {
        "contact": part_contact,
        "contact_distance": part_distance,
        "contact_position_w": part_position,
        "contact_part_names": np.asarray(CONTACT_PART_NAMES),
        "contact_keypoint": keypoint_contact,
        "contact_keypoint_distance": keypoint_distance,
        "contact_keypoint_center_distance": keypoint_center_distance,
        "contact_keypoint_position_w": keypoint_position,
        "contact_keypoint_names": np.asarray(keypoint_names),
        "contact_target_names": np.asarray(CONTACT_TARGET_NAMES),
        "contact_metadata_json": np.asarray(json.dumps(metadata)),
    }


def _prefixed_contact_data(prefix: str, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"{prefix}_{name}": value for name, value in data.items()}


def infer_human_motion_file(motion_file: Path, project_root: Path) -> Path | None:
    stem = re.sub(r"_mj(?:_w_obj)?$", "", motion_file.stem)
    candidate = project_root / "data/retargeting/demo_data/OMOMO_new" / f"{stem}.pt"
    return candidate if candidate.is_file() else None


def infer_object_mesh(motion_file: Path, project_root: Path) -> Path | None:
    stem = motion_file.stem.lower()
    for object_dir in sorted((project_root / "assets/objects").iterdir()):
        if not object_dir.is_dir() or object_dir.name.lower() not in stem:
            continue
        candidate = object_dir / f"{object_dir.name}.obj"
        if candidate.is_file():
            return candidate
    return None


def infer_scene_xml(motion_file: Path, project_root: Path, has_object: bool) -> Path:
    stem = motion_file.stem.lower()
    if "climb" in stem:
        sequence_match = re.search(r"mocap_climb_seq_\d+", stem)
        if sequence_match:
            candidate = (
                project_root
                / "assets/scenes/climb"
                / sequence_match.group(0)
                / "g1_29dof_spherehand_w_multi_boxes.xml"
            )
            if candidate.is_file():
                return candidate
    if has_object:
        for candidate in sorted((project_root / "assets/robots/g1").glob("g1_29dof_w_*.xml")):
            object_name = candidate.stem.removeprefix("g1_29dof_w_").lower()
            if object_name in stem:
                return candidate
    candidate = project_root / "assets/robots/g1/g1_29dof.xml"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Could not infer a scene XML for {motion_file}")


def save_contacts(
    motion_file: Path,
    output_file: Path,
    contact_data: dict[str, np.ndarray],
) -> None:
    if output_file == motion_file:
        raise ValueError("Contact output must not overwrite the converted motion file")
    payload = dict(contact_data)
    payload["source_motion_file"] = np.asarray(str(motion_file))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_name(f".{output_file.stem}.contact_tmp_{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary_file, **payload)
        os.replace(temporary_file, output_file)
    finally:
        temporary_file.unlink(missing_ok=True)


def infer_contact_output_file(motion_file: Path, project_root: Path) -> Path:
    converted_root = (project_root / "data/retargeting/converted_res").resolve()
    try:
        relative_path = motion_file.relative_to(converted_root)
    except ValueError as exc:
        raise ValueError(
            f"Cannot infer contact_res path for motion outside {converted_root}; "
            "pass --output-file explicitly"
        ) from exc
    return (project_root / "data/retargeting/contact_res" / relative_path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute per-part and per-keypoint object/terrain contacts for an OHM motion"
    )
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--scene-xml", default=None)
    parser.add_argument("--static-object-body", action="append", default=[], help="Fixed MJCF body classified as object instead of terrain; repeatable")
    parser.add_argument("--human-motion-file", default=None)
    parser.add_argument("--object-mesh", default=None)
    parser.add_argument("--no-human-contact", action="store_true", default=False)
    parser.add_argument(
        "--output-file",
        default=None,
        help="Defaults to the mirrored path under data/retargeting/contact_res",
    )
    parser.add_argument("--contact-threshold", type=float, default=0.03)
    parser.add_argument("--object-contact-threshold", type=float, default=None)
    parser.add_argument("--terrain-contact-threshold", type=float, default=None)
    parser.add_argument("--distance-limit", type=float, default=0.25)
    parser.add_argument(
        "--human-wrist-object-radius",
        type=float,
        default=0.04,
        help="Radius subtracted from human wrist-center/object distance (meters)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    motion_file = Path(args.motion_file).resolve()
    with np.load(motion_file, allow_pickle=False) as source:
        motion = {name: np.asarray(source[name]) for name in source.files}
    scene_xml = (
        Path(args.scene_xml).resolve()
        if args.scene_xml
        else infer_scene_xml(motion_file, project_root, "object_pos_w" in motion)
    )
    output_file = (
        Path(args.output_file).resolve()
        if args.output_file
        else infer_contact_output_file(motion_file, project_root)
    )
    object_threshold = args.object_contact_threshold or args.contact_threshold
    terrain_threshold = args.terrain_contact_threshold or args.contact_threshold
    robot_contact_data = compute_contacts(
        motion=motion,
        scene_xml=scene_xml,
        object_contact_threshold=object_threshold,
        terrain_contact_threshold=terrain_threshold,
        distance_limit=args.distance_limit,
        static_object_bodies=tuple(args.static_object_body),
    )
    human_motion_file = (
        Path(args.human_motion_file).resolve()
        if args.human_motion_file
        else infer_human_motion_file(motion_file, project_root)
    )
    object_mesh_path = (
        Path(args.object_mesh).resolve()
        if args.object_mesh
        else infer_object_mesh(motion_file, project_root)
    )
    contact_data = _prefixed_contact_data("robot", robot_contact_data)
    if human_motion_file is not None and not args.no_human_contact:
        human_contact_data = compute_human_contacts(
            human_motion_file=human_motion_file,
            output_frames=int(motion["joint_pos"].shape[0]),
            object_mesh_path=object_mesh_path,
            object_contact_threshold=object_threshold,
            terrain_contact_threshold=terrain_threshold,
            wrist_object_radius=args.human_wrist_object_radius,
        )
        contact_data.update(_prefixed_contact_data("human", human_contact_data))
        contact_data.update(human_contact_data)
        contact_data["contact_source"] = np.asarray("human")
    else:
        contact_data.update(robot_contact_data)
        contact_data["contact_source"] = np.asarray("robot")
    save_contacts(motion_file, output_file, contact_data)

    contacts = contact_data["contact"]
    part_names = contact_data["contact_part_names"].tolist()
    target_names = contact_data["contact_target_names"].tolist()
    print(f"Saved contact annotations to {output_file}")
    print(f"contact shape: {contacts.shape} [frame, part, target]")
    for part_index, part_name in enumerate(part_names):
        rates = ", ".join(
            f"{target_name}={contacts[:, part_index, target_index].mean():.3f}"
            for target_index, target_name in enumerate(target_names)
        )
        print(f"  {part_name}: {rates}")


if __name__ == "__main__":
    main()
