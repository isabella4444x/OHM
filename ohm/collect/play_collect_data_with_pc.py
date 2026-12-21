"""Play a trained ohm expert and collect rollout data with point clouds.

This entry point intentionally keeps the collection loop explicit instead of using
ohm eval callbacks. Like Vid2Dex, it collects synchronized rounds: every environment
contributes at most one rollout per round, then the whole environment batch is reset
so trajectory augmentation and validation are rerun before the next round.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from loguru import logger
from pydantic.dataclasses import dataclass
from tqdm import tqdm

import ohm.rl.config_values.logger as logger_values
from ohm.rl.agents.base_algo.base_algo import BaseAlgo
from ohm.collect.play_collect_data import CollectionConfig
from ohm.collect.schema import RawRolloutEpisode, RolloutTarWriter
from ohm.collect.object_scale import simulator_object_scales
from ohm.distill.dp3.depth_utils import (
    DEFAULT_DEPTH_CROP,
    DEFAULT_DEPTH_NORMALIZATION_MAX_M,
    DEFAULT_DEPTH_SIZE,
    preprocess_depth_tensor,
)
from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.config_types.video import FixedCameraConfig
from ohm.rl.utils.eval_utils import CheckpointConfig, init_eval_logging, load_checkpoint, load_saved_experiment_config
from ohm.rl.utils.helpers import get_class
from ohm.rl.utils.sim_utils import close_simulation_app, setup_simulation_environment
from ohm.rl.utils.tyro_utils import TYRO_CONIFG

try:
    from pytorch3d.ops import sample_farthest_points
except ImportError:
    sample_farthest_points = None

try:
    from pointnet2_ops import pointnet2_utils
except ImportError:
    pointnet2_utils = None

_WARNED_MISSING_FPS_BACKEND = False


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


@dataclass(frozen=True)
class PointCloudCollectionConfig:
    config: CollectionConfig = CollectionConfig()
    save_ego_camera_sampled_frames: bool = True
    ego_camera_sample_interval: int = 10
    ego_camera_sample_trajectory_index: int = 0
    collect_ego_camera_timeseries: bool = False
    collect_observation_pointcloud: bool = True
    use_depth: bool = False
    depth_storage_source: str = "noised"
    depth_normalization_max_m: float = DEFAULT_DEPTH_NORMALIZATION_MAX_M
    depth_output_size: tuple[int, int] = DEFAULT_DEPTH_SIZE
    depth_crop: tuple[int, int, int, int] = DEFAULT_DEPTH_CROP
    collect_debug_channels: bool = False
    anonymize_source_routing: bool = False
    use_noised_depth_for_observation_pointcloud: bool = False
    include_terrain: bool = False
    num_observation_points: int = 2048
    use_delta_action: bool = False
    min_len_ratio: float = 0.4
    record_video: bool = True
    video_length: int = 150
    video_interval: int = 2000
    video_width: int = 1280
    video_height: int = 720
    video_camera_position: tuple[float, float, float] = (2.5, -2.5, 1.6)
    video_camera_target: tuple[float, float, float] = (0.0, 0.0, 0.8)


@dataclass(frozen=True)
class CollectPointCloudConfig:
    collect: PointCloudCollectionConfig = PointCloudCollectionConfig()


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _add_tensor(channels: dict[str, torch.Tensor], name: str, value: Any, num_envs: int) -> None:
    if not isinstance(value, torch.Tensor):
        value = getattr(value, "tensor_xyzw", value)
    if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == num_envs:
        channels[name] = value


def _safe_getattr(value: Any, name: str) -> Any | None:
    try:
        return getattr(value, name, None)
    except (IndexError, RuntimeError):
        return None


def _env_origins(env: Any) -> torch.Tensor | None:
    scene = getattr(getattr(env, 'simulator', None), 'scene', None)
    origins = getattr(scene, 'env_origins', None)
    return origins if isinstance(origins, torch.Tensor) else None


def _localize_positions(channels: dict[str, torch.Tensor], origins: torch.Tensor | None) -> None:
    if origins is None:
        return
    for name, value in list(channels.items()):
        if not isinstance(value, torch.Tensor) or value.shape[0] != origins.shape[0]:
            continue
        if name == 'robot_root_state' and value.ndim == 2 and value.shape[1] >= 3:
            localized = value.clone()
            localized[:, :3] -= origins
            channels[name] = localized
            continue
        if name == 'object_root_state' and value.ndim == 2 and value.shape[1] >= 3:
            localized = value.clone()
            localized[:, :3] -= origins
            channels[name] = localized
            continue
        if name not in {'ego_pointcloud_world', 'ego_sensor_pos_w'} and not (
            name.endswith('_pos_w') or name.endswith('_pos_relative_w')
        ):
            continue
        if value.shape[-1] != 3:
            continue
        origin = origins
        while origin.ndim < value.ndim:
            origin = origin.unsqueeze(1)
        channels[name] = value - origin


def _motion_command(env: Any) -> Any | None:
    manager = getattr(env, 'command_manager', None)
    return manager.get_state('motion_command') if manager is not None else None


def _action_space_target_delta(env: Any, actions: torch.Tensor) -> torch.Tensor | None:
    """Return the expert target as a normalized current-position delta.

    The expert still runs through the original absolute-action controller::

        expert_q_target = default_dof_pos + action_scales * expert_action

    Distillation with ``use_delta_action=True`` supervises the normalized
    increment consumed by ``JointPositionDeltaActionTerm``::

        bounded_target = clip(expert_q_target, soft_joint_limits)
        delta_action = (bounded_target - current_q) / action_scales

    At student rollout time the delta PD controller reconstructs and clamps the
    target as ``current_q + action_scales * delta_action``.  Keeping the same
    scales as the expert absolute controller prevents one network unit from
    meaning radically different motion across joints.
    """
    action_manager = getattr(env, 'action_manager', None)
    if action_manager is None or not isinstance(actions, torch.Tensor):
        return None

    next_actions = actions
    control_cfg = getattr(getattr(env, 'robot_config', None), 'control', None)
    if getattr(control_cfg, 'clip_actions', False):
        clip_limit = float(getattr(control_cfg, 'action_clip_value'))
        next_actions = torch.clip(next_actions, -clip_limit, clip_limit)

    if hasattr(action_manager, 'iter_terms'):
        parts: list[torch.Tensor] = []
        cursor = 0
        for _, term in action_manager.iter_terms():
            dim = int(getattr(term, 'action_dim'))
            action_scales = getattr(term, 'action_scales', None)
            if not isinstance(action_scales, torch.Tensor):
                return None
            current_q = getattr(getattr(env, 'simulator', None), 'dof_pos', None)
            default_q = getattr(env, 'default_dof_pos', None)
            joint_limits = getattr(env, 'dof_pos_limits', None)
            if (
                not isinstance(current_q, torch.Tensor)
                or not isinstance(default_q, torch.Tensor)
                or not isinstance(joint_limits, torch.Tensor)
            ):
                return None
            action_slice = next_actions[:, cursor : cursor + dim]
            current_q_slice = current_q[:, cursor : cursor + dim]
            default_q_slice = default_q[..., cursor : cursor + dim]
            expert_q_target = default_q_slice + action_slice * action_scales
            lower = joint_limits[cursor : cursor + dim, 0]
            upper = joint_limits[cursor : cursor + dim, 1]
            bounded_target = torch.maximum(torch.minimum(expert_q_target, upper), lower)
            if torch.any(action_scales == 0):
                raise ValueError("Cannot normalize delta action because an action scale is zero")
            parts.append((bounded_target - current_q_slice) / action_scales)
            cursor += dim
        if parts and cursor == next_actions.shape[1]:
            return torch.cat(parts, dim=-1)
    return None


def _collect_observation_terms(env: Any, channels: dict[str, torch.Tensor], group_names: list[str], num_envs: int) -> None:
    manager = getattr(env, 'observation_manager', None)
    if manager is None or not hasattr(manager, '_compute_term'):
        return
    for group_name in group_names:
        group_cfg = manager.cfg.groups.get(group_name)
        if group_cfg is None:
            continue
        for term_name, term_cfg in group_cfg.terms.items():
            value = manager._compute_term(group_name, term_name, term_cfg)
            value = manager._apply_scale(value, term_cfg.scale)
            if term_cfg.clip is not None:
                value = value.clip(term_cfg.clip[0], term_cfg.clip[1])
            _add_tensor(channels, f'observation_{group_name}_{term_name}', value, num_envs)


def _collect_step_channels(
    env: Any,
    algo: BaseAlgo,
    obs: dict[str, torch.Tensor],
    actions: torch.Tensor,
    collect_camera: bool,
    collect_observation_pointcloud: bool,
    use_depth: bool,
    sample_camera_depth: bool,
    depth_storage_source: str,
    depth_normalization_max_m: float,
    depth_output_size: tuple[int, int],
    depth_crop: tuple[int, int, int, int],
    collect_debug_channels: bool,
    anonymize_source_routing: bool,
    use_noised_depth_for_observation_pointcloud: bool,
    use_delta_action: bool,
    num_observation_points: int,
) -> dict[str, np.ndarray]:
    sim = env.simulator
    num_envs = env.num_envs
    channels: dict[str, torch.Tensor] = {}

    origins = _env_origins(env)
    if origins is not None:
        channels['env_origin'] = origins

    if collect_debug_channels:
        for key in ("contact_part_force_matrix_w", "contact_part_force_magnitude"):
            _add_tensor(channels, "debug_" + key, getattr(sim, key, None), num_envs)
        actor_keys = getattr(algo, 'actor_obs_keys', [])
        critic_keys = getattr(algo, 'critic_obs_keys', [])
        actor_parts = [obs[key] for key in actor_keys if key in obs]
        critic_parts = [obs[key] for key in critic_keys if key in obs]
        if actor_parts:
            channels['actor_obs'] = torch.cat(actor_parts, dim=1)
        if critic_parts:
            channels['critic_obs'] = torch.cat(critic_parts, dim=1)
        _collect_observation_terms(
            env,
            channels,
            list(dict.fromkeys([*actor_keys, *critic_keys])),
            num_envs,
        )

    _add_tensor(channels, 'action', actions, num_envs)
    action_manager = getattr(env, 'action_manager', None)
    # Previous action is part of the model input contract, not a debug-only
    # channel.  Keep it for every rollout so dynamic proprio can be rebuilt
    # offline and online with exactly the same t-alignment.
    _add_tensor(channels, 'previous_action', getattr(action_manager, 'action', None), num_envs)
    if use_delta_action:
        _add_tensor(channels, 'target_delta_action', _action_space_target_delta(env, actions), num_envs)
    try:
        object_root_state = sim.get_actor_states(
            ['object'], torch.arange(num_envs, device=env.device, dtype=torch.long)
        )
    except Exception:
        object_root_state = None
    _add_tensor(channels, 'object_root_state', object_root_state, num_envs)
    _add_tensor(channels, 'robot_joint_pos', getattr(sim, 'dof_pos', None), num_envs)
    _add_tensor(channels, 'robot_joint_vel', getattr(sim, 'dof_vel', None), num_envs)
    from ohm.distill.dp3.base_frame import simulator_torso_ang_vel_w
    _add_tensor(channels, 'robot_torso_ang_vel_w', simulator_torso_ang_vel_w(sim), num_envs)
    _add_tensor(channels, 'robot_root_state', getattr(sim, 'robot_root_states', None), num_envs)
    _add_tensor(channels, 'robot_body_pos_w', getattr(sim, '_rigid_body_pos', None), num_envs)
    _add_tensor(channels, 'robot_body_quat_w', getattr(sim, '_rigid_body_rot', None), num_envs)

    motion = _motion_command(env)
    if motion is not None:
        for name in ('body_pos_w', 'body_quat_w', 'root_pos_w', 'root_quat_w'):
            _add_tensor(channels, f'reference_{name}', _safe_getattr(motion, name), num_envs)
        for name in (
            'simulator_object_pos_w', 'simulator_object_quat_w', 'simulator_object_lin_vel_w',
            'object_pos_w', 'object_quat_w', 'object_lin_vel_w',
        ):
            _add_tensor(channels, f'reference_{name}', _safe_getattr(motion, name), num_envs)
        # These channels are part of the distillation contract, not optional
        # debug data.  With trajectory augmentation enabled they contain the
        # IK-consistent joint command that corresponds to the final validated
        # body/object reference.
        for name in ('command', 'joint_pos', 'joint_vel'):
            _add_tensor(channels, f'reference_{name}', _safe_getattr(motion, name), num_envs)
        # Store the sampled transform for every row.  It is constant within an
        # environment's rollout, but keeping it time-aligned lets episode
        # splitting remain lossless and allows replay to reconstruct the exact
        # augmented object reference instead of sampling a new transform.
        for name in _TRAJECTORY_TRANSFORM_FIELDS:
            _add_tensor(channels, name, _safe_getattr(motion, name), num_envs)
        if collect_debug_channels:
            for name in (
                'body_pos_relative_w',
                'body_quat_relative_w', 'body_lin_vel_w', 'body_ang_vel_w',
                'root_lin_vel_w', 'root_ang_vel_w', 'robot_joint_pos', 'robot_joint_vel',
            ):
                _add_tensor(channels, f'reference_{name}', _safe_getattr(motion, name), num_envs)
        if anonymize_source_routing:
            # Used only while splitting/completeness-checking the in-memory rollout;
            # _flush_episode removes this private channel before serialization.
            _add_tensor(channels, '_source_timestep', getattr(motion, 'time_steps', None), num_envs)
        else:
            _add_tensor(channels, 'motion_id', getattr(motion, 'motion_ids', None), num_envs)
            _add_tensor(channels, 'motion_timestep', getattr(motion, 'time_steps', None), num_envs)
        _add_tensor(channels, 'contact', _safe_getattr(motion, 'contact'), num_envs)
        if collect_debug_channels:
            for metric_name, value in getattr(motion, 'metrics', {}).items():
                if metric_name.startswith('motion/error_'):
                    _add_tensor(
                        channels,
                        f"tracking_error_{metric_name.removeprefix('motion/error_')}",
                        value,
                        num_envs,
                    )

    if collect_debug_channels:
        for name, getter in (
            ('ego_pointcloud_sensor', 'get_ego_pointcloud_sensor'),
            ('ego_pointcloud_world', 'get_ego_pointcloud_world'),
            ('ego_pointcloud_mask', 'get_ego_pointcloud_mask'),
            ('ego_sensor_pos_w', 'get_ego_sensor_pos_w'),
            ('ego_sensor_quat_w', 'get_ego_sensor_quat_w'),
        ):
            value = getattr(env, getter, lambda: None)()
            _add_tensor(channels, name, value, num_envs)

    if collect_camera or collect_observation_pointcloud or use_depth or sample_camera_depth:
        camera_obs = getattr(env, 'get_camera_observations', lambda: None)()
        if isinstance(camera_obs, dict):
            # Persist only calibration/pose plus the process-ready depth input.
            # ``mask`` duplicates ``depth_valid``; RGB is unavailable from the
            # current raycaster; semantic labels are not consumed downstream.
            # Avoid serializing the full-resolution camera_obs wholesale.
            camera_names = ['intrinsics', 'camera_pose']
            camera_items = (
                (name, camera_obs.get(name))
                for name in dict.fromkeys(camera_names)
            )
            for name, value in camera_items:
                if name == 'depth_valid':
                    channel_name = 'ego_camera_depth_valid'
                elif name == 'camera_pose':
                    channel_name = 'ego_camera_pose'
                else:
                    channel_name = f'ego_camera_{name}'
                _add_tensor(channels, channel_name, value, num_envs)
            if sample_camera_depth:
                sampled_depth = (
                    camera_obs.get('depth_noised')
                    if depth_storage_source == 'noised'
                    else camera_obs.get('depth')
                )
                sampled_valid = (
                    camera_obs.get('depth_valid')
                    if depth_storage_source == 'noised'
                    else None
                )
                if isinstance(sampled_depth, torch.Tensor):
                    # Match the student validity, clipping, and normalization,
                    # while retaining the native camera raster.
                    sampled_depth = preprocess_depth_tensor(
                        sampled_depth,
                        valid_mask=sampled_valid,
                        normalization_max_m=depth_normalization_max_m,
                        output_size=sampled_depth.shape[-2:],
                        crop=(0, 0, 0, 0),
                    )
                    # Private transient channel: only interval samples reach
                    # PNG export; this channel is excluded from data.tar.
                    _add_tensor(
                        channels,
                        '_ego_camera_normalized_depth_sample',
                        sampled_depth,
                        num_envs,
                    )
            if use_depth:
                selected_depth = (
                    camera_obs.get('depth_noised')
                    if depth_storage_source == 'noised'
                    else camera_obs.get('depth')
                )
                selected_valid = (
                    camera_obs.get('depth_valid')
                    if depth_storage_source == 'noised'
                    else None
                )
                if isinstance(selected_depth, torch.Tensor):
                    depth_image = preprocess_depth_tensor(
                        selected_depth,
                        valid_mask=selected_valid,
                        normalization_max_m=depth_normalization_max_m,
                        output_size=depth_output_size,
                        crop=depth_crop,
                    )
                    _add_tensor(
                        channels,
                        'ego_camera_depth_image',
                        depth_image.to(dtype=torch.float16),
                        num_envs,
                    )
            if collect_observation_pointcloud:
                pointcloud_depth = camera_obs.get('depth')
                if use_noised_depth_for_observation_pointcloud:
                    pointcloud_depth = camera_obs.get('depth_noised', pointcloud_depth)
                obs_pc = _build_observation_pointcloud(
                    depth=pointcloud_depth,
                    intrinsics=camera_obs.get('intrinsics'),
                    depth_valid=camera_obs.get('depth_valid', camera_obs.get('mask')),
                    segmentation_labels=camera_obs.get('segmentation_labels'),
                    num_points_to_sample=num_observation_points,
                )
                _add_tensor(channels, 'observation_pointcloud', obs_pc, num_envs)

    _localize_positions(channels, origins)
    return {name: _numpy(value) for name, value in channels.items()}


def _object_mesh_paths(env: Any) -> list[str]:
    simulator = getattr(env, 'simulator', None)
    getter = getattr(simulator, '_object_mesh_entries', None)
    if not callable(getter):
        return []
    try:
        return [str(path) for path, _ in getter()]
    except Exception:
        logger.exception('Failed to resolve object mesh paths for collect metadata.')
        return []


def _terrain_metadata(env: Any, output_dir: Path) -> tuple[str, list[str]]:
    try:
        state = env.terrain_manager.get_state('locomotion_terrain')
    except Exception:
        return 'unknown', []
    terrain_type = str(getattr(state, 'mesh_type', 'unknown'))
    terrain_cfg = getattr(state, '_cfg', None)
    obj_path = getattr(terrain_cfg, 'obj_file_path', None)
    paths = [str(Path(obj_path).resolve())] if obj_path else []
    terrain_mesh = getattr(state, 'mesh', None)
    if not paths and terrain_mesh is not None and 'plane' not in terrain_type.lower():
        export_path = (output_dir / 'terrain_condition_mesh.obj').resolve()
        terrain_mesh.export(export_path)
        paths = [str(export_path)]
    return terrain_type, paths


def _fallback_sample_points(points_flat: torch.Tensor, valid_mask: torch.Tensor, num_points: int) -> torch.Tensor:
    batch_size = points_flat.shape[0]
    sampled = torch.zeros((batch_size, num_points, 3), device=points_flat.device, dtype=points_flat.dtype)
    for env_id in range(batch_size):
        env_points = points_flat[env_id][valid_mask[env_id]]
        if env_points.numel() == 0:
            continue
        if env_points.shape[0] >= num_points:
            sample_ids = torch.linspace(0, env_points.shape[0] - 1, num_points, device=points_flat.device).round().long()
            sampled[env_id] = env_points[sample_ids]
        else:
            sampled[env_id, : env_points.shape[0]] = env_points
    return sampled


def _build_observation_pointcloud(
    depth: torch.Tensor | None,
    intrinsics: torch.Tensor | None,
    depth_valid: torch.Tensor | None,
    segmentation_labels: torch.Tensor | None,
    num_points_to_sample: int,
) -> torch.Tensor | None:
    """Build one fixed-size point set from every valid ray hit in camera frame.

    The raycaster already targets only the configured object/hand/foot/terrain
    meshes.  Match Vid2Dex by merging those valid hits before FPS instead of
    enforcing a separate quota per semantic class.

    Semantic labels do not affect sampling because the raycaster already limits
    hits to the configured target meshes.
    """
    if depth is None or intrinsics is None:
        return None
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    if depth.ndim != 3:
        return None

    depth = depth.float()
    intrinsics = intrinsics.float()
    points = _unproject_depth_x_forward(depth, intrinsics).view(depth.shape[0], -1, 3)

    # Match Vid2Dex: unprojection validity is always finite AND positive.
    # A provided mask further restricts this baseline; it never makes zero
    # depth from noise/dropout valid again.
    depth_flat = depth.reshape(depth.shape[0], -1)
    depth_mask = torch.isfinite(points).all(dim=-1)
    depth_mask &= torch.isfinite(depth_flat) & (depth_flat > 0.0)
    if depth_valid is not None:
        depth_mask &= depth_valid.reshape(depth.shape[0], -1).bool()

    del segmentation_labels
    return _sample_masked_points(points, depth_mask, int(num_points_to_sample))


def _sample_masked_points(
    points: torch.Tensor,
    valid_mask: torch.Tensor,
    num_points: int,
) -> torch.Tensor:
    if num_points <= 0:
        return torch.zeros((points.shape[0], 0, 3), device=points.device, dtype=points.dtype)

    lengths = valid_mask.sum(dim=1).long()
    max_length = int(lengths.max().item())
    if max_length == 0:
        return torch.zeros((points.shape[0], num_points, 3), device=points.device, dtype=torch.float32)

    # FPS cannot add information when every valid set already fits in the
    # requested output. Compact and zero-pad directly, which is important for
    # low-resolution terrain cameras (for example 64x36 -> 1024 points).
    if max_length <= num_points:
        return _fallback_sample_points(points, valid_mask, num_points)

    if sample_farthest_points is None and pointnet2_utils is None:
        global _WARNED_MISSING_FPS_BACKEND
        if not _WARNED_MISSING_FPS_BACKEND:
            logger.warning(
                "Neither PyTorch3D nor pointnet2_ops is installed; observation point clouds "
                "will use deterministic raster-order subsampling instead of FPS."
            )
            _WARNED_MISSING_FPS_BACKEND = True
        return _fallback_sample_points(points, valid_mask, num_points)

    compact_width = max(max_length, int(num_points))
    sort_idx = torch.argsort((~valid_mask).int(), dim=1, stable=True)[:, :compact_width]
    row_idx = torch.arange(points.shape[0], device=points.device)[:, None]
    padded_points = points[row_idx, sort_idx]
    if sample_farthest_points is not None:
        sampled_points, sampled_indices = sample_farthest_points(
            padded_points,
            lengths=torch.clamp(lengths, min=1),
            K=int(num_points),
        )
        valid_sample_mask = (sampled_indices >= 0) & (sampled_indices < lengths[:, None])
        return torch.where(valid_sample_mask.unsqueeze(-1), sampled_points, torch.zeros_like(sampled_points))

    # pointnet2_ops does not accept per-cloud lengths. Run its CUDA FPS only on
    # clouds with at least K valid points, replacing padded entries by a valid
    # duplicate so padding can never introduce a new farthest location. Short
    # clouds retain all valid points and are zero-padded.
    if not padded_points.is_cuda:
        raise RuntimeError("pointnet2_ops FPS requires CUDA point clouds")
    sampled = torch.zeros(
        (points.shape[0], num_points, 3), device=points.device, dtype=points.dtype
    )
    long_mask = lengths >= num_points
    if bool(long_mask.any()):
        fps_input = padded_points[long_mask].contiguous()
        fps_lengths = lengths[long_mask]
        column_ids = torch.arange(compact_width, device=points.device).unsqueeze(0)
        valid_columns = column_ids < fps_lengths.unsqueeze(1)
        fps_input = torch.where(
            valid_columns.unsqueeze(-1), fps_input, fps_input[:, :1].expand_as(fps_input)
        ).contiguous()
        fps_indices = pointnet2_utils.furthest_point_sample(fps_input, int(num_points))
        sampled[long_mask] = pointnet2_utils.gather_operation(
            fps_input.transpose(1, 2).contiguous(), fps_indices
        ).transpose(1, 2)
    short_mask = ~long_mask
    if bool(short_mask.any()):
        sampled[short_mask] = _fallback_sample_points(
            points[short_mask], valid_mask[short_mask], num_points
        )
    return sampled


def _unproject_depth_x_forward(depth: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Vid2Dex pinhole unprojection converted to OHM's x-forward camera frame.

    Vid2Dex/OpenCV emits [right, down, forward]. OHM stores camera poses in
    IsaacLab's world convention, so this returns [forward, left, up].
    """
    batch_size, height, width = depth.shape
    rows, cols = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing='ij',
    )
    fx = intrinsics[:, 0, 0].view(batch_size, 1, 1).clamp_min(1e-6)
    fy = intrinsics[:, 1, 1].view(batch_size, 1, 1).clamp_min(1e-6)
    cx = intrinsics[:, 0, 2].view(batch_size, 1, 1)
    cy = intrinsics[:, 1, 2].view(batch_size, 1, 1)
    x = depth
    y = (cx - cols.view(1, height, width)) * depth / fx
    z = (cy - rows.view(1, height, width)) * depth / fy
    return torch.stack((x, y, z), dim=-1)


def _depth_normalized_uint16_frames(depth: np.ndarray) -> np.ndarray:
    """Encode camera-resolution normalized depth as full-range uint16 PNGs."""
    if depth.ndim == 4 and depth.shape[1] == 1:
        depth = depth[:, 0]
    elif depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3:
        raise ValueError(f'Normalized sampled depth must be [T,H,W], got {depth.shape}')
    normalized = np.nan_to_num(depth, nan=1.0, posinf=1.0, neginf=0.0)
    return np.rint(np.clip(normalized, 0.0, 1.0) * 65535.0).astype(np.uint16)


def _write_image(path: Path, frame: np.ndarray) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(path, frame)


def _save_sampled_depth_frames(
    output_dir: Path,
    trajectory_index: int,
    depth: np.ndarray,
    frame_indices: list[int],
    episode_length: int,
) -> None:
    sampled_frames = _depth_normalized_uint16_frames(depth)
    trajectory_dir = output_dir / 'ego_depth_sampled_frames' / f'trajectory_{trajectory_index:06d}'
    for source_frame_index, frame in zip(frame_indices, sampled_frames, strict=True):
        _write_image(
            trajectory_dir / f'frame_{source_frame_index:06d}_depth_norm_u16.png', frame
        )
    logger.info(
        'Saved {} camera-resolution normalized uint16 depth frames from trajectory {} '
        '(episode_length={}) to {}',
        len(frame_indices),
        trajectory_index,
        episode_length,
        trajectory_dir,
    )


def _new_buffers(num_envs: int) -> list[dict[str, list[np.ndarray]]]:
    return [defaultdict(list) for _ in range(num_envs)]


def _reset_collection_envs_without_advancing_motion(env: Any) -> dict[str, torch.Tensor]:
    """Reset all envs and rebuild observations without the bootstrap physics step."""
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    env.reset_envs_idx(env_ids)
    refresh_env_ids = env._ensure_long_tensor(env._get_envs_to_refresh())
    if refresh_env_ids.numel() > 0:
        env._refresh_envs_after_reset(refresh_env_ids)
    env._compute_observations()
    env._post_compute_observations_callback()
    env._clip_observations()
    return env.obs_buf_dict


def _append_step_to_buffers(
    buffers: list[dict[str, list[np.ndarray]]],
    pending: dict[str, np.ndarray],
    rewards: np.ndarray,
    dones: np.ndarray,
    terminated: np.ndarray,
    time_outs: np.ndarray,
    motion_ended: np.ndarray,
    active_envs: np.ndarray,
) -> None:
    for env_id, buffer in enumerate(buffers):
        if not active_envs[env_id]:
            continue
        for name, value in pending.items():
            buffer[name].append(value[env_id])
        buffer['reward'].append(np.asarray(rewards[env_id], dtype=np.float32))
        buffer['done'].append(np.asarray(dones[env_id], dtype=np.bool_))
        buffer['terminated'].append(np.asarray(terminated[env_id], dtype=np.bool_))
        buffer['time_out'].append(np.asarray(time_outs[env_id], dtype=np.bool_))
        buffer['motion_end'].append(np.asarray(motion_ended[env_id], dtype=np.bool_))


def _should_stop_collection(collect_cfg: CollectionConfig, episode_count: int, total_steps_collected: int) -> bool:
    if collect_cfg.total_steps is not None and total_steps_collected >= collect_cfg.total_steps:
        return True
    return collect_cfg.max_episodes is not None and episode_count >= collect_cfg.max_episodes


def _flush_episode(
    writer: RolloutTarWriter,
    buffers: list[dict[str, list[np.ndarray]]],
    env_id: int,
    metadata: dict[str, object],
    episode_index: int,
    min_len_ratio: float,
    reason: str,
    output_dir: Path,
    pc_cfg: PointCloudCollectionConfig,
    reference_motion_length: int | None = None,
    reference_motion_end: int | None = None,
    anonymize_source_routing: bool = False,
    object_scales: np.ndarray | None = None,
) -> tuple[int, int, int]:
    buffer = buffers[env_id]
    length = len(buffer.get('action', []))
    motion_steps = buffer.get('motion_timestep', buffer.get('_source_timestep', []))
    episode_motion_start = (
        int(np.asarray(motion_steps[0]).reshape(-1)[0]) if motion_steps else None
    )
    if episode_motion_start is not None and reference_motion_end is not None:
        remaining_motion_length = max(int(reference_motion_end) - episode_motion_start, 1)
    elif reference_motion_length is not None:
        remaining_motion_length = max(int(reference_motion_length), 1)
    else:
        remaining_motion_length = None
    required_length = (
        math.ceil(min_len_ratio * remaining_motion_length)
        if remaining_motion_length is not None
        else None
    )
    qualifies = length > 0 and required_length is not None and length >= required_length

    if qualifies:
        sampled_depth = buffer.get('_ego_camera_normalized_depth_sample', [])
        sampled_frame_indices = buffer.get('_ego_camera_normalized_depth_frame_index', [])
        channels = {
            name: np.stack(values[:length])
            for name, values in buffer.items()
            if values and not name.startswith('_')
        }
        if (
            pc_cfg.save_ego_camera_sampled_frames
            and episode_index == pc_cfg.ego_camera_sample_trajectory_index
            and sampled_depth
        ):
            _save_sampled_depth_frames(
                output_dir,
                episode_index,
                np.stack(sampled_depth),
                [int(np.asarray(index)) for index in sampled_frame_indices],
                length,
            )
        episode_metadata = {
            **metadata,
            'termination_reason': reason,
            'min_len_ratio': min_len_ratio,
            'required_min_length': required_length,
            'completion_ratio': length / remaining_motion_length,
        }
        if object_scales is not None:
            episode_metadata['object_scale'] = np.asarray(object_scales[env_id]).tolist()
            episode_metadata['object_scale_frame'] = 'object_local_xyz_before_pose'
        if anonymize_source_routing:
            episode_metadata.pop('collection_round', None)
            episode_metadata['traj_id'] = episode_index
            episode_metadata['trajectory_identity'] = 'traj_id'
        else:
            episode_metadata.update(
                {
                    'source_env_id': env_id,
                    'episode_index': episode_index,
                    'episode_motion_start_timestep': episode_motion_start,
                    'remaining_motion_length': remaining_motion_length,
                }
            )
            if reference_motion_length is not None:
                episode_metadata['reference_motion_length'] = reference_motion_length
            if reference_motion_end is not None:
                episode_metadata['reference_motion_end_timestep'] = reference_motion_end - 1
        writer.write(RawRolloutEpisode(channels, episode_metadata))
        buffers[env_id] = defaultdict(list)
        return episode_index + 1, length, 0

    if length > 0:
        logger.info(
            'Discarded rollout env={} reason={} length={} required={} remaining_motion_length={} '
            'motion_start={} motion_end={}',
            env_id,
            reason,
            length,
            required_length,
            remaining_motion_length,
            episode_motion_start,
            None if reference_motion_end is None else reference_motion_end - 1,
        )
    buffers[env_id] = defaultdict(list)
    return episode_index, 0, length


def main() -> None:
    init_eval_logging()
    checkpoint_cfg, remaining_args = tyro.cli(CheckpointConfig, return_unknown_args=True, add_help=False)
    collect_wrapper_cfg, remaining_args = tyro.cli(
        CollectPointCloudConfig,
        return_unknown_args=True,
        add_help=False,
        args=remaining_args,
    )
    saved_cfg, saved_wandb_path = load_saved_experiment_config(checkpoint_cfg)
    config = tyro.cli(
        ExperimentConfig,
        default=saved_cfg,
        args=remaining_args,
        description='Override the saved ohm training config while collecting point-cloud rollout data.',
        config=TYRO_CONIFG,
    )

    collect_cfg = collect_wrapper_cfg.collect.config
    pc_cfg = collect_wrapper_cfg.collect
    num_observation_points = int(pc_cfg.num_observation_points)
    if num_observation_points <= 0:
        raise ValueError('--collect.num-observation-points must be positive.')
    if pc_cfg.video_length <= 0 or pc_cfg.video_interval <= 0:
        raise ValueError('Video length and interval must be positive step counts.')
    if pc_cfg.ego_camera_sample_interval <= 0:
        raise ValueError('Ego camera sample interval must be a positive frame count.')
    if not 0.0 <= pc_cfg.min_len_ratio <= 1.0:
        raise ValueError('--collect.min-len-ratio must be in [0, 1].')
    if pc_cfg.ego_camera_sample_trajectory_index < 0:
        raise ValueError('Ego camera sample trajectory index must be non-negative.')
    if pc_cfg.depth_storage_source not in {'raw', 'noised'}:
        raise ValueError('--collect.depth-storage-source must be raw or noised.')
    logger_cfg = logger_values.disabled
    if pc_cfg.record_video:
        logger_cfg = replace(
            logger_cfg,
            video=replace(
                logger_cfg.video,
                enabled=True,
                interval=1,
                continuous=True,
                auto_start=False,
                video_length=pc_cfg.video_length,
                width=pc_cfg.video_width,
                height=pc_cfg.video_height,
                upload_to_wandb=False,
                save_dir=str(Path(collect_cfg.output_dir) / 'videos'),
                camera=FixedCameraConfig(
                    position=list(pc_cfg.video_camera_position),
                    target=list(pc_cfg.video_camera_target),
                ),
            ),
        )
    config = replace(config, logger=logger_cfg)
    if collect_cfg.total_steps is None and collect_cfg.max_episodes is None:
        raise ValueError('Set --collect.config.total-steps or --collect.config.max-episodes for finite collection.')
    if collect_cfg.max_sim_steps is not None and collect_cfg.max_sim_steps <= 0:
        raise ValueError('--collect.config.max-sim-steps must be positive when set.')
    if pc_cfg.depth_normalization_max_m <= 0:
        raise ValueError('--collect.depth-normalization-max-m must be positive.')

    object.__setattr__(config, 'use_pc', True)
    scene_cfg = config.simulator.config.scene
    config = replace(
        config,
        simulator=replace(
            config.simulator,
            config=replace(
                config.simulator.config,
                scene=replace(
                    scene_cfg,
                    ego_pointcloud=replace(
                        scene_cfg.ego_pointcloud,
                        include_terrain=pc_cfg.include_terrain,
                    ),
                ),
            ),
        ),
    )
    ego_pointcloud_cfg = config.simulator.config.scene.ego_pointcloud
    ego_depth_max_distance = float(ego_pointcloud_cfg.max_distance)

    env, device, simulation_app = setup_simulation_environment(config, allow_pc=True, device=__import__("os").environ.get("OHM_COLLECT_DEVICE"))
    writer: RolloutTarWriter | None = None
    pbar_step = None
    pbar_collect = None
    try:
        algo_class = get_class(config.algo._target_)
        algo: BaseAlgo = algo_class(device=device, env=env, config=config.algo.config, log_dir=None, multi_gpu_cfg=None)
        algo.setup()
        algo.attach_checkpoint_metadata(saved_cfg, saved_wandb_path)
        assert checkpoint_cfg.checkpoint is not None
        algo.load(str(load_checkpoint(checkpoint_cfg.checkpoint, str(Path(collect_cfg.output_dir)))))
        algo._eval_mode()
        algo.eval_callbacks = []
        algo.eval_policy = algo.get_inference_policy()

        output_dir = Path(collect_cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        writer = RolloutTarWriter(
            output_dir,
            traj_id_only=pc_cfg.anonymize_source_routing,
        )
        buffers = _new_buffers(env.num_envs)
        sim = env.simulator
        motion = _motion_command(env)
        metadata: dict[str, object] = {
            'format': (
                'ohm.raw_rollout.v3'
                if pc_cfg.anonymize_source_routing
                else 'ohm.raw_rollout.v2'
            ),
            'dt': float(env.dt),
            'num_envs': int(env.num_envs),
            'position_frame': 'env_local',
            'actor_obs_keys': list(getattr(algo, 'actor_obs_keys', [])),
            'critic_obs_keys': list(getattr(algo, 'critic_obs_keys', [])),
            'dof_names': list(getattr(sim, 'dof_names', [])),
            'body_names': list(getattr(sim, 'body_names', getattr(sim, '_body_list', []))),
            'total_steps_target': collect_cfg.total_steps,
            'use_depth': pc_cfg.use_depth,
            'depth_max_distance_m': ego_depth_max_distance,
            'depth_normalization_max_m': (
                float(pc_cfg.depth_normalization_max_m) if pc_cfg.use_depth else None
            ),
            'depth_coordinate_frame': (
                'ego_camera_projective_x_forward' if pc_cfg.use_depth else None
            ),
            'depth_storage': (
                f'process_ready_{pc_cfg.depth_storage_source}_depth_image_float16'
                if pc_cfg.use_depth else 'disabled'
            ),
            'depth_storage_source': pc_cfg.depth_storage_source if pc_cfg.use_depth else 'disabled',
            'depth_output_size': list(pc_cfg.depth_output_size) if pc_cfg.use_depth else None,
            'depth_crop': list(pc_cfg.depth_crop) if pc_cfg.use_depth else None,
            'sampled_depth_storage': (
                f'camera_resolution_{pc_cfg.depth_storage_source}_normalized_uint16_png'
                if pc_cfg.save_ego_camera_sampled_frames
                else 'disabled'
            ),
            'sampled_depth_normalization_max_m': (
                float(pc_cfg.depth_normalization_max_m)
                if pc_cfg.save_ego_camera_sampled_frames
                else None
            ),
            'sampled_depth_resolution': (
                'native_camera' if pc_cfg.save_ego_camera_sampled_frames else None
            ),
            'include_terrain': pc_cfg.include_terrain,
            'include_robot_all': bool(ego_pointcloud_cfg.include_robot_all),
            'include_hands': bool(ego_pointcloud_cfg.include_hands),
            'include_foots': bool(ego_pointcloud_cfg.include_foots),
            'robot_mesh_mode': (
                'all'
                if ego_pointcloud_cfg.include_robot_all
                else '+'.join(
                    name
                    for name, enabled in (
                        ('hands', ego_pointcloud_cfg.include_hands),
                        ('foots', ego_pointcloud_cfg.include_foots),
                    )
                    if enabled
                ) or 'none'
            ),
            'robot_mesh_prim_paths': [
                path
                for path, _ in (
                    ego_pointcloud_cfg.robot_mesh_prim_paths
                    if ego_pointcloud_cfg.include_robot_all
                    else [
                        *(
                            ego_pointcloud_cfg.hand_mesh_prim_paths
                            if ego_pointcloud_cfg.include_hands
                            else []
                        ),
                        *(
                            ego_pointcloud_cfg.foot_mesh_prim_paths
                            if ego_pointcloud_cfg.include_foots
                            else []
                        ),
                    ]
                )
            ],
            'raycaster_semantic_labels': {
                'terrain': 1,
                'robot_all': 2,
                'object': 3,
                'hands': 4,
                'foots': 5,
            },
            'num_observation_points': num_observation_points,
            'observation_pointcloud_sampling': 'merged_valid_hits_fps',
            'pointcloud_coordinate_frames': {
                'observation_pointcloud': 'ego_camera',
            },
            'use_delta_action': pc_cfg.use_delta_action,
            'action_type': (
                'joint_position_delta_action' if pc_cfg.use_delta_action else 'absolute_action'
            ),
            'action_units': 'normalized_delta_action' if pc_cfg.use_delta_action else 'normalized_absolute_target',
            'delta_action_reference': 'current_robot_joint_position' if pc_cfg.use_delta_action else None,
            'delta_action_scaling': 'expert_absolute_action_scales' if pc_cfg.use_delta_action else None,
            'delta_target_joint_limit': 'soft' if pc_cfg.use_delta_action else None,
            'collect_debug_channels': pc_cfg.collect_debug_channels,
            'min_len_ratio': pc_cfg.min_len_ratio,
            'observation_pointcloud_layout': ['merged_valid_ray_hits'],
            'observation_pointcloud_depth_source': (
                'noised' if pc_cfg.use_noised_depth_for_observation_pointcloud else 'raw'
            ),
            'channel_groups': {
                'expert': ['action', *(['target_delta_action'] if pc_cfg.use_delta_action else [])],
                'rollout': (
                    ['reward', 'done']
                    if pc_cfg.anonymize_source_routing
                    else ['reward', 'done', 'motion_id', 'motion_timestep']
                ),
                'observation': [
                    'observation_pointcloud',
                    *(['ego_camera_depth_image'] if pc_cfg.use_depth else []),
                ],
                'robot': ['robot_*'],
                'reference': ['reference_*'],
                'debug': (
                    ['actor_obs', 'critic_obs', 'observation_*', 'previous_action',
                     'tracking_error_*', 'ego_pointcloud_*', 'ego_sensor_*']
                    if pc_cfg.collect_debug_channels else []
                ),
                'camera': [
                    'ego_camera_intrinsics',
                    'ego_camera_pose',
                    'observation_pointcloud',
                    *(['ego_camera_depth_image'] if pc_cfg.use_depth else []),
                ],
                'termination': ['done', 'terminated', 'time_out', 'motion_end', 'tracking_error_*'],
            },
        }
        metadata['object_mesh_paths'] = _object_mesh_paths(env)
        object_scales = simulator_object_scales(env)
        metadata['randomize_object_scale'] = bool(config.simulator.config.randomize_object_scale)
        joint_control_term = (
            env.action_manager.get_term('joint_control')
            if hasattr(env.action_manager, 'get_term')
            else None
        )
        action_scales = getattr(joint_control_term, 'action_scales', None)
        if isinstance(action_scales, torch.Tensor):
            metadata['expert_absolute_action_scales'] = _numpy(action_scales).tolist()
        default_dof_pos = getattr(env, 'default_dof_pos', None)
        if isinstance(default_dof_pos, torch.Tensor):
            default_row = default_dof_pos[0] if default_dof_pos.ndim > 1 else default_dof_pos
            metadata['expert_default_dof_pos'] = _numpy(default_row).tolist()
        metadata['expert_dof_pos_lower_limits'] = list(config.robot.dof_pos_lower_limit_list)
        metadata['expert_dof_pos_upper_limits'] = list(config.robot.dof_pos_upper_limit_list)
        metadata['expert_soft_dof_pos_limit'] = float(config.robot.soft_dof_pos_limit)
        terrain_type, terrain_mesh_paths = _terrain_metadata(env, output_dir)
        metadata['terrain_type'] = terrain_type
        metadata['terrain_mesh_paths'] = terrain_mesh_paths
        if motion is not None:
            metadata['tracked_body_names'] = list(motion.motion_cfg.body_names_to_track)
            metadata['contact_part_names'] = list(getattr(motion.motion, 'contact_part_names', []))
            metadata['contact_target_names'] = list(getattr(motion.motion, 'contact_target_names', []))
            metadata['start_at_timestep_zero_prob'] = float(
                motion.motion_cfg.start_at_timestep_zero_prob
            )
            randomize_trajectory = bool(motion.motion_cfg.randomize_trajectory)
            validate_trajectory = bool(motion.motion_cfg.validate_trajectory)
            metadata.update(
                {
                    'randomize_trajectory': randomize_trajectory,
                    'validate_trajectory': validate_trajectory,
                    'trajectory_reference_source': (
                        'validated_augmented_reference'
                        if randomize_trajectory and validate_trajectory
                        else 'augmented_reference_without_validation'
                        if randomize_trajectory
                        else 'source_motion_reference'
                    ),
                    'trajectory_validation_completed': bool(
                        getattr(motion, '_trajectory_validation_completed', False)
                    ),
                    'trajectory_validation_stats': dict(
                        getattr(motion, 'trajectory_validation_stats', {})
                    ),
                    'trajectory_transform_fields': list(_TRAJECTORY_TRANSFORM_FIELDS),
                    'trajectory_augmentation': {
                        'global_rotation_range_rad': float(
                            motion.motion_cfg.trajectory_global_rotation_range
                        ),
                        'global_translation_range_m': list(
                            motion.motion_cfg.trajectory_global_translation_range
                        ),
                        'interaction_rotation_range_rad': float(
                            motion.motion_cfg.trajectory_rotation_range
                        ),
                        'interaction_translation_range_m': list(
                            motion.motion_cfg.trajectory_translation_range
                        ),
                        'root_rotation_range_rad': float(
                            motion.motion_cfg.trajectory_root_rotation_range
                        ),
                        'root_translation_range_m': list(
                            motion.motion_cfg.trajectory_root_translation_range
                        ),
                        'ankle_rotation_range_rad': float(
                            motion.motion_cfg.trajectory_ankle_rotation_range
                        ),
                        'ankle_translation_range_m': list(
                            motion.motion_cfg.trajectory_ankle_translation_range
                        ),
                    },
                    'trajectory_validation': {
                        'position_threshold_m': float(
                            motion.motion_cfg.trajectory_validation_threshold
                        ),
                        'projection_threshold_m': float(
                            motion.motion_cfg.trajectory_validation_projection_threshold
                        ),
                        'orientation_threshold_rad': float(
                            motion.motion_cfg.trajectory_validation_orientation_threshold
                        ),
                        'projection_orientation_threshold_rad': float(
                            motion.motion_cfg.trajectory_validation_projection_orientation_threshold
                        ),
                        'original_reference_fraction': float(
                            motion.motion_cfg.trajectory_original_reference_fraction
                        ),
                        'max_attempts': int(
                            motion.motion_cfg.trajectory_max_validation_attempts
                        ),
                        'ik_iterations': int(
                            motion.motion_cfg.trajectory_validation_ik_iterations
                        ),
                        'ik_damping': float(
                            motion.motion_cfg.trajectory_validation_ik_damping
                        ),
                        'orientation_weight': float(
                            motion.motion_cfg.trajectory_validation_orientation_weight
                        ),
                        'posture_gain': float(
                            motion.motion_cfg.trajectory_validation_posture_gain
                        ),
                    },
                }
            )

        logger.info('Collecting expert rollouts with point clouds into {}', output_dir)
        actor_state = algo._create_actor_state()
        env.reset_all()
        obs = _reset_collection_envs_without_advancing_motion(env)
        camera_obs_check = getattr(env, 'get_camera_observations', lambda: None)()
        if not isinstance(camera_obs_check, dict):
            raise RuntimeError(
                f'PC collection selected {type(env).__name__}, but no camera observations are available.'
            )
        required_camera_channels = {'depth', 'depth_valid', 'intrinsics', 'camera_pose'}
        missing_camera_channels = sorted(required_camera_channels - set(camera_obs_check))
        if missing_camera_channels:
            raise RuntimeError(f'PC camera is missing required channels: {missing_camera_channels}')
        if pc_cfg.use_depth and pc_cfg.depth_storage_source == 'noised':
            if not isinstance(camera_obs_check.get('depth_noised'), torch.Tensor):
                raise RuntimeError(
                    'depth_storage_source=noised requires the camera depth_noised channel.'
                )
        depth_check = camera_obs_check['depth']
        if depth_check.shape[0] != env.num_envs:
            raise RuntimeError(
                f'PC camera batch mismatch: depth batch={depth_check.shape[0]}, num_envs={env.num_envs}'
            )
        segmentation_check = camera_obs_check.get('segmentation_labels')
        segmentation_labels = (
            torch.unique(segmentation_check).detach().cpu().tolist()
            if isinstance(segmentation_check, torch.Tensor)
            else []
        )
        termination_terms = list(getattr(getattr(env, 'termination_manager', None), 'cfg', {}).terms) \
            if hasattr(getattr(getattr(env, 'termination_manager', None), 'cfg', None), 'terms') else []
        logger.info(
            'PC env check: env={}, simulator={}, depth_shape={}, labels={}, termination_terms={}',
            type(env).__name__,
            type(env.simulator).__name__,
            tuple(depth_check.shape),
            segmentation_labels,
            termination_terms,
        )
        init_actions = torch.zeros(env.num_envs, algo.num_act, device=device)
        actor_state.update({'obs': obs, 'actions': init_actions})
        episode_count = 0
        total_steps_collected = 0
        discarded_episode_count = 0
        discarded_steps = 0
        sim_steps = 0
        collection_round = 0
        completed_rounds = 0
        round_summaries: list[dict[str, object]] = []
        exited_no_candidates = False
        round_finished = np.zeros(env.num_envs, dtype=bool)
        round_end_reasons = [''] * env.num_envs
        round_reference_lengths = np.full(env.num_envs, -1, dtype=np.int64)
        round_reference_ends = np.full(env.num_envs, -1, dtype=np.int64)

        def motion_snapshot():
            motion_command = _motion_command(env)
            if motion_command is None:
                return None
            motion_ids = motion_command.motion_ids
            starts = motion_command.motion.motion_start_idx[motion_ids]
            ends = motion_command.motion.motion_end_idx[motion_ids]
            return motion_command.time_steps.clone(), ends.clone(), (ends - starts).clone()

        initial_motion = motion_snapshot()
        if initial_motion is None:
            max_sequence_length = int(env.max_episode_length)
            env_sequence_lengths = torch.full(
                (env.num_envs,), max_sequence_length, dtype=torch.long, device=device
            )
        else:
            env_sequence_lengths = initial_motion[2]
            max_sequence_length = int(env_sequence_lengths.max().item())

        num_rounds: int | None = None
        if collect_cfg.max_sim_steps is not None:
            max_steps_limit = collect_cfg.max_sim_steps
        elif collect_cfg.total_steps is not None:
            steps_per_round = 0.5 * float(env_sequence_lengths.sum().item())
            num_rounds = math.ceil(collect_cfg.total_steps / steps_per_round) if steps_per_round > 0 else 1
            max_steps_limit = max(1, num_rounds * max_sequence_length)
        else:
            assert collect_cfg.max_episodes is not None
            num_rounds = math.ceil(collect_cfg.max_episodes / max(env.num_envs, 1))
            max_steps_limit = max(1, num_rounds * max_sequence_length)

        logger.info(
            'Collection limits: target_steps={}, max_episodes={}, estimated_rounds={}, '
            'max_sim_steps={}, motion_lengths={}',
            collect_cfg.total_steps,
            collect_cfg.max_episodes,
            num_rounds,
            max_steps_limit,
            env_sequence_lengths.tolist(),
        )
        pbar_step = tqdm(total=max_steps_limit, desc='Sim steps', unit='step')
        pbar_collect = tqdm(total=collect_cfg.total_steps, desc='Collected steps', unit='step')
        video_recorder = getattr(env.simulator, 'video_recorder', None)

        while sim_steps < max_steps_limit and (simulation_app is None or simulation_app.is_running()):
            if _should_stop_collection(collect_cfg, episode_count, total_steps_collected):
                break

            active_envs = ~round_finished
            try:
                if (
                    pc_cfg.record_video
                    and video_recorder is not None
                    and sim_steps % pc_cfg.video_interval == 0
                    and not video_recorder.is_recording
                ):
                    video_recorder.start_recording(episode_id=sim_steps)

                pre_step_motion = motion_snapshot()
                actor_state['step'] = sim_steps
                actor_state = algo._pre_eval_env_step(actor_state)
                sample_camera_depth = (
                    pc_cfg.save_ego_camera_sampled_frames
                    and any(
                        active_envs[env_id]
                        and len(buffers[env_id].get('action', []))
                        % pc_cfg.ego_camera_sample_interval
                        == 0
                        for env_id in range(env.num_envs)
                    )
                )
                pending = _collect_step_channels(
                    env,
                    algo,
                    actor_state['obs'],
                    actor_state['actions'],
                    collect_camera=pc_cfg.collect_ego_camera_timeseries,
                    collect_observation_pointcloud=pc_cfg.collect_observation_pointcloud,
                    use_depth=pc_cfg.use_depth,
                    sample_camera_depth=sample_camera_depth,
                    depth_storage_source=pc_cfg.depth_storage_source,
                    depth_normalization_max_m=pc_cfg.depth_normalization_max_m,
                    depth_output_size=pc_cfg.depth_output_size,
                    depth_crop=pc_cfg.depth_crop,
                    collect_debug_channels=pc_cfg.collect_debug_channels,
                    anonymize_source_routing=pc_cfg.anonymize_source_routing,
                    use_noised_depth_for_observation_pointcloud=pc_cfg.use_noised_depth_for_observation_pointcloud,
                    use_delta_action=pc_cfg.use_delta_action,
                    num_observation_points=num_observation_points,
                )
                normalized_depth_sample = pending.pop(
                    '_ego_camera_normalized_depth_sample', None
                )
                if normalized_depth_sample is not None:
                    for env_id in range(env.num_envs):
                        if not active_envs[env_id]:
                            continue
                        frame_index = len(buffers[env_id].get('action', []))
                        if frame_index % pc_cfg.ego_camera_sample_interval != 0:
                            continue
                        buffers[env_id]['_ego_camera_normalized_depth_sample'].append(
                            normalized_depth_sample[env_id]
                        )
                        buffers[env_id]['_ego_camera_normalized_depth_frame_index'].append(
                            np.asarray(frame_index, dtype=np.int64)
                        )
                actor_state = algo.env_step(actor_state)
                actor_state = algo._post_eval_env_step(actor_state)
            except Exception:
                logger.exception('Collection loop failed at sim step {}', sim_steps)
                raise

            rewards = actor_state.get('rewards')
            dones = actor_state.get('dones')
            extras = actor_state.get('extras', {})

            rewards_np = _numpy(rewards).reshape(env.num_envs) if isinstance(rewards, torch.Tensor) else np.zeros(env.num_envs)
            done_np = _numpy(dones).reshape(env.num_envs).astype(bool) if isinstance(dones, torch.Tensor) else np.zeros(env.num_envs, bool)
            time_outs = extras.get('time_outs') if isinstance(extras, dict) else None
            timeout_np = _numpy(time_outs).reshape(env.num_envs).astype(bool) if isinstance(time_outs, torch.Tensor) else np.zeros(env.num_envs, bool)
            terminated_np = done_np & ~timeout_np

            motion_end_np = np.zeros(env.num_envs, dtype=bool)
            reference_lengths_np = np.full(env.num_envs, max_sequence_length, dtype=np.int64)
            reference_ends_np = np.full(env.num_envs, -1, dtype=np.int64)
            if pre_step_motion is not None:
                pre_time_steps, pre_motion_ends, reference_lengths = pre_step_motion
                motion_end_np = _numpy(pre_time_steps + 1 >= pre_motion_ends).reshape(env.num_envs).astype(bool)
                reference_lengths_np = _numpy(reference_lengths).reshape(env.num_envs).astype(np.int64)
                reference_ends_np = _numpy(pre_motion_ends).reshape(env.num_envs).astype(np.int64)

            rollout_done_np = done_np | motion_end_np

            _append_step_to_buffers(
                buffers,
                pending,
                rewards_np,
                rollout_done_np,
                terminated_np,
                timeout_np,
                motion_end_np,
                active_envs,
            )

            newly_finished_envs = np.nonzero(rollout_done_np & active_envs)[0]
            for env_id in newly_finished_envs.tolist():
                round_finished[env_id] = True
                round_end_reasons[env_id] = (
                    'terminated'
                    if terminated_np[env_id]
                    else 'time_out'
                    if timeout_np[env_id]
                    else 'motion_end'
                    if motion_end_np[env_id]
                    else 'done'
                )
                round_reference_lengths[env_id] = reference_lengths_np[env_id]
                round_reference_ends[env_id] = reference_ends_np[env_id]

            sim_steps += 1
            pbar_step.update(1)

            if not bool(round_finished.all()):
                continue

            round_metadata = {
                **metadata,
                'collection_round': collection_round,
                'trajectory_validation_stats': (
                    dict(getattr(motion, 'trajectory_validation_stats', {}))
                    if motion is not None
                    else {}
                ),
            }
            candidate_order = sorted(
                range(env.num_envs),
                key=lambda env_id: -len(buffers[env_id].get('action', [])),
            )
            round_episode_count_before = episode_count
            round_steps_before = total_steps_collected
            round_discarded_before = discarded_episode_count
            for env_id in candidate_order:
                if _should_stop_collection(collect_cfg, episode_count, total_steps_collected):
                    break
                episode_count, added_steps, rejected_steps = _flush_episode(
                    writer,
                    buffers,
                    env_id,
                    round_metadata,
                    episode_count,
                    pc_cfg.min_len_ratio,
                    reason=round_end_reasons[env_id] or 'done',
                    object_scales=object_scales,
                    output_dir=output_dir,
                    pc_cfg=pc_cfg,
                    reference_motion_length=(
                        int(round_reference_lengths[env_id])
                        if round_reference_lengths[env_id] >= 0
                        else None
                    ),
                    reference_motion_end=(
                        int(round_reference_ends[env_id])
                        if round_reference_ends[env_id] >= 0
                        else None
                    ),
                    anonymize_source_routing=pc_cfg.anonymize_source_routing,
                )
                total_steps_collected += added_steps
                if rejected_steps:
                    discarded_episode_count += 1
                    discarded_steps += rejected_steps
                if added_steps:
                    pbar_collect.update(added_steps)

            round_saved_episodes = episode_count - round_episode_count_before
            round_saved_steps = total_steps_collected - round_steps_before
            completed_rounds += 1
            round_summaries.append(
                {
                    'round': collection_round,
                    'saved_trajectories': round_saved_episodes,
                    'saved_steps': round_saved_steps,
                    'discarded_trajectories': (
                        discarded_episode_count - round_discarded_before
                    ),
                    'sim_step_end': sim_steps,
                    'trajectory_validation_stats': round_metadata[
                        'trajectory_validation_stats'
                    ],
                }
            )
            logger.info(
                'Collection round {} complete: saved {} trajectories / {} steps; '
                'total={}/{}',
                collection_round,
                round_saved_episodes,
                round_saved_steps,
                total_steps_collected,
                collect_cfg.total_steps,
            )
            if round_saved_episodes == 0:
                exited_no_candidates = True
                logger.warning(
                    'Collection round {} produced no rollout meeting min_len_ratio={}; '
                    'stopping instead of looping forever.',
                    collection_round,
                    pc_cfg.min_len_ratio,
                )
                break
            if _should_stop_collection(collect_cfg, episode_count, total_steps_collected):
                break
            if (
                collect_cfg.max_sim_steps is not None
                and sim_steps >= max_steps_limit
            ):
                break

            collection_round += 1
            round_finished.fill(False)
            round_end_reasons = [''] * env.num_envs
            round_reference_lengths.fill(-1)
            round_reference_ends.fill(-1)

            if collect_cfg.max_sim_steps is None:
                next_round_limit = sim_steps + max_sequence_length
                if next_round_limit > max_steps_limit:
                    max_steps_limit = next_round_limit
                    pbar_step.total = max_steps_limit
                    pbar_step.refresh()
                    logger.info(
                        'Extending implicit sim-step limit to {} for collection round {}',
                        max_steps_limit,
                        collection_round,
                    )

            if motion is not None and hasattr(motion, 'prepare_new_trajectory_batch'):
                motion.prepare_new_trajectory_batch()
            env.reset_all()
            obs = _reset_collection_envs_without_advancing_motion(env)
            actor_state = algo._create_actor_state()
            actor_state.update(
                {
                    'obs': obs,
                    'actions': torch.zeros(
                        env.num_envs, algo.num_act, device=device
                    ),
                }
            )
            logger.info(
                'Started collection round {} with a newly sampled trajectory batch; '
                'validation_stats={}',
                collection_round,
                (
                    dict(getattr(motion, 'trajectory_validation_stats', {}))
                    if motion is not None
                    else {}
                ),
            )

        pbar_step.close()
        pbar_collect.close()

        if collect_cfg.save_partial_episodes:
            final_motion = motion_snapshot()
            if final_motion is not None:
                _, final_motion_ends, final_motion_lengths = final_motion
                final_motion_ends_np = _numpy(final_motion_ends).reshape(env.num_envs).astype(np.int64)
                final_motion_lengths_np = _numpy(final_motion_lengths).reshape(env.num_envs).astype(np.int64)
            else:
                final_motion_ends_np = np.full(env.num_envs, -1, dtype=np.int64)
                final_motion_lengths_np = np.full(env.num_envs, -1, dtype=np.int64)
            for env_id in range(env.num_envs):
                if _should_stop_collection(collect_cfg, episode_count, total_steps_collected):
                    break
                episode_count, added_steps, rejected_steps = _flush_episode(
                    writer,
                    buffers,
                    env_id,
                    {
                        **metadata,
                        'collection_round': collection_round,
                        'trajectory_validation_stats': (
                            dict(getattr(motion, 'trajectory_validation_stats', {}))
                            if motion is not None
                            else {}
                        ),
                    },
                    episode_count,
                    pc_cfg.min_len_ratio,
                    reason=round_end_reasons[env_id] or 'partial',
                    object_scales=object_scales,
                    output_dir=output_dir,
                    pc_cfg=pc_cfg,
                    reference_motion_length=(
                        int(round_reference_lengths[env_id])
                        if round_reference_lengths[env_id] >= 0
                        else int(final_motion_lengths_np[env_id])
                        if final_motion_lengths_np[env_id] >= 0
                        else None
                    ),
                    reference_motion_end=(
                        int(round_reference_ends[env_id])
                        if round_reference_ends[env_id] >= 0
                        else int(final_motion_ends_np[env_id])
                        if final_motion_ends_np[env_id] >= 0
                        else None
                    ),
                    anonymize_source_routing=pc_cfg.anonymize_source_routing,
                )
                total_steps_collected += added_steps
                if rejected_steps:
                    discarded_episode_count += 1
                    discarded_steps += rejected_steps
                if added_steps:
                    pbar_collect.update(added_steps)

        success = (
            collect_cfg.total_steps is None or total_steps_collected >= collect_cfg.total_steps
        ) and (collect_cfg.max_episodes is None or episode_count >= collect_cfg.max_episodes)
        failure_reason = (
            None
            if success
            else 'no_candidates'
            if exited_no_candidates
            else 'max_steps_exceeded'
        )

        writer.close({
            **metadata,
            'trajectory_identity': (
                'traj_id' if pc_cfg.anonymize_source_routing else 'trajectory_id'
            ),
            'min_len_ratio': pc_cfg.min_len_ratio,
            'num_trajectories': episode_count,
            'total_steps_collected': total_steps_collected,
            'discarded_trajectories': discarded_episode_count,
            'discarded_steps': discarded_steps,
            'sim_steps': sim_steps,
            'max_steps_limit': max_steps_limit,
            'collection_rounds_completed': completed_rounds,
            'collection_round_summaries': round_summaries,
            'success': success,
            'failure_reason': failure_reason,
            'video_length': pc_cfg.video_length,
            'video_interval': pc_cfg.video_interval,
        })
        if not success:
            logger.warning(
                'Collection stopped at max_sim_steps={} with {}/{} collected steps.',
                max_steps_limit,
                total_steps_collected,
                collect_cfg.total_steps,
            )
        logger.info(
            'Saved {} trajectories / {} steps; discarded {} trajectories / {} steps; output={}',
            episode_count,
            total_steps_collected,
            discarded_episode_count,
            discarded_steps,
            output_dir / 'data.tar',
        )
    finally:
        if pbar_step is not None:
            pbar_step.close()
        if pbar_collect is not None:
            pbar_collect.close()
        video_recorder = getattr(locals().get('env', None), 'simulator', None)
        video_recorder = getattr(video_recorder, 'video_recorder', None)
        if video_recorder is not None:
            video_recorder.cleanup()
        if writer is not None:
            try:
                writer.abort()
            except Exception:
                logger.exception('Failed to discard incomplete rollout archive')
        if simulation_app:
            close_simulation_app(simulation_app)


if __name__ == '__main__':
    main()
