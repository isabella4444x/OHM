"""Versioned joint-condition layout shared by processing and online rollouts.

Rows are never shifted here: every base pose, q and qdot belongs to the same
timestamp. Object-PC alignment is a separate contract. Joint values use the
simulator DOF order, radians and radians/second (not action normalization).
"""
from __future__ import annotations

import numpy as np

JOINTS_CONDITION_VERSION = "base_joint_q_qvel_v1"
RELATIVE_JOINTS_VERSION = "reference_position_actual_rotation_v2"


def relative_joint_inputs(obs, cond, future=None, *, reference_anchor_index=0, joints_condition_mode="q_qvel", condition_rotation_anchor="actual", with_key_pose=False, n_obs_steps=2):
    """Convert raw transport tensors to 93D/67D model inputs (NumPy or Torch).

    The selected reference slot anchors position, including extra-future slots.
    OHM deliberately uses dense slot zero, unlike InstinctLab's current-time
    reference_frame. This includes the historical slot when n_obs_steps > 1.
    window_start anchors both to the target window. actual_window_start anchors
    both to actual robot pose at that timestamp, retaining tracking error.
    target_position_actual_window_rotation anchors position to target slot zero
    and rotation to the actual robot at that slot. Old modes stay unchanged
    so checkpoint-owned input semantics remain reproducible.
    Legacy actual mode anchors only rotation to the last proprio observation.
    Optional key poses are already relative to each timestamp's target torso.
    Quaternions are xyzw.
    Raw pose channels are conversion metadata, never proprio encoder inputs.
    """
    import torch

    numpy_input = isinstance(obs["proprio"], np.ndarray)
    def tensor(x):
        return torch.as_tensor(np.array(x, copy=True)) if isinstance(x, np.ndarray) else x
    p = tensor(obs["proprio"])
    dense = tensor(cond["motion_condition"])
    q_only = joints_condition_mode == "q_only"
    key_dim = 28 if with_key_pose else 0
    if p.shape[-1] == 93 and dense.shape[-1] == (38 if q_only else 67) + key_dim:
        return obs, cond, future
    if dense.shape[-1] != 65 + key_dim or p.shape[-1] != 100:
        raise ValueError(f"Relative joints expects raw proprio100 + motion{65 + key_dim}, or converted proprio93 + motion{(38 if q_only else 67) + key_dim}")
    if not 0 <= reference_anchor_index < dense.shape[-2]:
        raise ValueError("Reference anchor must lie inside the dense condition window")
    actual_quat = p[..., -1, 3:7]

    def rotation(q):
        norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        if not torch.isfinite(q).all() or (norm < 1e-8).any():
            raise ValueError("Invalid torso quaternion in relative joint inputs")
        x, y, z, w = (q / norm).unbind(-1)
        return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                            2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                            2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)

    anchor = dense[..., reference_anchor_index:reference_anchor_index + 1, :7]
    anchor_position = anchor[..., :3]
    reference_rotation = rotation(anchor[..., 3:7])
    if condition_rotation_anchor == "actual_window_start":
        # Proprio and visual histories end at the same t. Select actual(s),
        # s = t - (n_obs_steps - 1) * stride, not the oldest proprio slot.
        actual_anchor = p[..., -int(n_obs_steps), :7].unsqueeze(-2)
        anchor_position = actual_anchor[..., :3]
        reference_rotation = rotation(actual_anchor[..., 3:7])
    rotation_anchor = (
        reference_rotation if condition_rotation_anchor in ("window_start", "actual_window_start")
        else rotation(actual_quat).unsqueeze(-3)
    )
    if condition_rotation_anchor == "target_position_actual_window_rotation":
        rotation_anchor = rotation(p[..., -int(n_obs_steps), 3:7]).unsqueeze(-3)
    def convert(values):
        values = tensor(values)
        pos = (reference_rotation.transpose(-1, -2) @ (values[..., :3] - anchor_position).unsqueeze(-1)).squeeze(-1)
        rot = rotation_anchor.transpose(-1, -2) @ rotation(values[..., 3:7])
        # InstinctLab tan/normal: rotated x and z axes, NOT first two rows.
        rot6 = torch.cat((rot[..., :, 0], rot[..., :, 2]), dim=-1)
        joints = values[..., 7:36] if q_only else values[..., 7:65]
        parts = [pos, rot6, joints]
        if with_key_pose:
            parts.append(values[..., 65:93])
        result = torch.cat(parts, dim=-1)
        return result.numpy() if numpy_input else result
    result_obs = {k: v for k, v in obs.items() if k != "actual_base_quaternion"}
    result_obs["proprio"] = obs["proprio"][..., 7:] if p.shape[-1] == 100 else obs["proprio"]
    result_cond = dict(cond, motion_condition=convert(cond["motion_condition"]))
    result_future = None if future is None else dict(future, motion_condition=convert(future["motion_condition"]))
    return result_obs, result_cond, result_future


def actual_condition_from_metadata(metadata) -> bool:
    """Read historical artifacts without exposing a second runtime option."""
    return bool(metadata.get("use_actual_condition", metadata.get("use_actual_object_condition", False)))


def validate_joints_options(with_base: bool, include_vel: bool, include_prev: bool) -> None:
    if not (with_base and include_vel and include_prev):
        raise ValueError(
            "use_joints_condition=True requires with_base/include_vel/include_prev=True "
            "(100D proprio and 65D motion condition)"
        )


def build_joint_motion_condition(channels, metadata, *, actual: bool = False, with_key_pose: bool = False):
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
    if with_key_pose:
        from ohm.distill.dp3.pointcloud_utils import transform_poses_to_base
        endpoints = [names.index(name) for name in (
            "left_wrist_yaw_link", "right_wrist_yaw_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        )]
        key_pos, key_quat = transform_poses_to_base(
            pos[:, endpoints], quat[:, endpoints], pos[:, torso], quat[:, torso]
        )
        values = np.concatenate([values, np.concatenate([key_pos, key_quat], axis=-1).reshape(len(q), 28)], axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("Joint motion condition contains non-finite values")
    return values, {
        "dimension": values.shape[-1],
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
