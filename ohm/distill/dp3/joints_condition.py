"""Versioned joint-condition layout shared by processing and online rollouts.

Rows are never shifted here: every base pose, q and qdot belongs to the same
timestamp. Object-PC alignment is a separate contract. Joint values use the
simulator DOF order, radians and radians/second (not action normalization).
"""
from __future__ import annotations

import numpy as np

JOINTS_CONDITION_VERSION = "base_joint_q_qvel_v1"


def actual_condition_from_metadata(metadata) -> bool:
    """Read historical artifacts without exposing a second runtime option."""
    return bool(metadata.get("use_actual_condition", metadata.get("use_actual_object_condition", False)))


def validate_joints_options(with_base: bool, include_vel: bool, include_prev: bool) -> None:
    if not (with_base and include_vel and include_prev):
        raise ValueError(
            "use_joints_condition=True requires with_base/include_vel/include_prev=True "
            "(100D proprio and 65D motion condition)"
        )


def build_joint_motion_condition(channels, metadata, *, actual: bool = False):
    prefix = "robot" if actual else "reference"
    names_key = "body_names" if actual else "tracked_body_names"
    names = list(metadata[names_key])
    if "torso_link" not in names:
        raise ValueError(f"Joint condition requires torso_link in {names_key}")
    torso = names.index("torso_link")
    q = np.asarray(channels[f"{prefix}_joint_pos"], dtype=np.float32)
    qvel = np.asarray(channels[f"{prefix}_joint_vel"], dtype=np.float32)
    pos = np.asarray(channels[f"{prefix}_body_pos_w"], dtype=np.float32)
    quat = np.asarray(channels[f"{prefix}_body_quat_w"], dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != 29 or qvel.shape != q.shape:
        raise ValueError(f"Joint condition requires aligned [T,29] q/qvel: {q.shape}, {qvel.shape}")
    if pos.shape != (len(q), len(names), 3) or quat.shape != (len(q), len(names), 4):
        raise ValueError("Joint condition base poses must align with q/qvel and body names")
    values = np.concatenate([pos[:, torso], quat[:, torso], q, qvel], axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Joint motion condition contains non-finite values")
    return values, {
        "dimension": 65,
        "representation": JOINTS_CONDITION_VERSION,
        "source": "actual" if actual else "reference",
        "slices": {"base": [0, 7], "joint_pos": [7, 36], "joint_vel": [36, 65]},
        "base_body_name": "torso_link",
        "base_frame_convention": "torso_full_v1",
        "pose_coordinate_frames": {"base": "env_local"},
        "coordinate_frame": "mixed",
        "quaternion_convention": "xyzw",
        "joint_coordinate_frame": "joint_local",
        "joint_pos_units": "rad",
        "joint_vel_units": "rad/s",
        "joint_order": "simulator_dof_order",
        "remaining_position_coordinate_frame": "joint_local",
        "timestep_offset": 0,
    }
