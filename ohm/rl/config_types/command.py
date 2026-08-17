"""Configuration types for the command manager."""

from __future__ import annotations

from dataclasses import field
from typing import Any

from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class CommandTermCfg:
    """Configuration for a single command hook."""

    func: str
    """Import path for the command hook (function or callable class)."""

    params: dict[str, Any] = field(default_factory=dict)
    """Additional parameters forwarded to the hook."""


@dataclass(frozen=True)
class CommandManagerCfg:
    """Configuration for the command manager."""

    params: dict[str, Any] = field(default_factory=dict)
    """Global parameters shared across command hooks."""

    setup_terms: dict[str, CommandTermCfg] = field(default_factory=dict)
    """Hooks invoked during environment setup."""

    reset_terms: dict[str, CommandTermCfg] = field(default_factory=dict)
    """Hooks invoked on environment reset."""

    step_terms: dict[str, CommandTermCfg] = field(default_factory=dict)


########################################################################################################################
# Motion command configuration
########################################################################################################################
@dataclass(frozen=True)
class NoiseToInitialPoseConfig:
    """Initial pose of the robot and object to those in the motion file."""

    overall_noise_scale: float = 0.0
    """Overall noise scale for the initial pose."""

    dof_pos: float = 0.0
    """Noise scale for the initial dof position."""

    root_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for root position x, y, z."""

    root_rot: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for root rotation roll, pitch, yaw."""

    root_lin_vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for root linear velocity vx, vy, vz."""

    root_ang_vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for root angular velocity wx, wy, wz."""

    object_pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for object position x, y, z."""

    object_rot: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """noise scale for object rotation roll, pitch, yaw."""

    randomize_robot_initial_pose: bool = False
    """Use truncated Gaussian root-position and yaw augmentation."""

    robot_position_noise: list[float] = field(default_factory=lambda: [0.01, 0.01, 0.01])
    """Root-position Gaussian standard deviation in x, y, z (meters)."""

    robot_position_noise_limit: list[float] = field(default_factory=lambda: [0.03, 0.03, 0.03])
    """Absolute root-position noise limits; negative values disable clipping."""

    robot_rotation_noise: float = 0.03
    """Yaw Gaussian standard deviation in radians."""

    robot_rotation_noise_limit: float = 0.1
    """Absolute yaw-noise limit; a negative value disables clipping."""


@dataclass(frozen=True)
class MotionConfig:
    """Motion related configuration for Whole Body Tracking.

    NOTE:
    - Motion file is assumed to be in the format of:
      - joint_pos: (T, J + 7), ordered as root xyz, root wxyz, then joints
      - joint_vel: (T, J + 6), ordered as root linear/angular velocity, then joints

      - body_pos_w: (T, B, 3)
      - body_quat_w: (T, B, 4) # wxyz -> xyzw
      - body_lin_vel_w: (T, B, 3)
      - body_ang_vel_w: (T, B, 3)
      - joint_names: (J,)
      - body_names: (B,)

      If object is present in the motion file, it is assumed to be in the format of:
      - object_pos_w: (T, 3)
      - object_quat_w: (T, 4)
      - object_lin_vel_w: (T, 3)
      - object_ang_vel_w: (T, 3)

      If the motion clip assumes a terrain, the terrain has to be specified in ohm.rl/config/terrain/terrain_wbt.yaml
    """

    motion_file: str
    """Motion file (.npz) that contains motion_clips to track. """

    body_name_ref: list[str]
    """Body name of the reference frame (in general, torso_link). """
    body_names_to_track: list[str]
    """Key body names to track, used for reward/termination computation."""

    motion_files: list[str] = field(default_factory=list)
    """Ordered motion-file list for multi-sequence training.

    When non-empty, this takes precedence over ``motion_dir`` and ``motion_file``.
    Use it with ``WholeBodyTrackingManagerMulti`` to keep an even, fixed
    environment-to-motion assignment.
    """

    contact_files: list[str] = field(default_factory=list)
    """Optional contact-file list aligned one-to-one with ``motion_files``."""

    motion_dir: str = ""
    """Directory (or comma-separated directories) of .npz motion files.
    When non-empty, takes precedence over motion_file."""

    contact_file: str = ""
    """Optional contact-only NPZ aligned frame-by-frame with ``motion_file``."""

    use_vis_traj: bool = True
    """Whether to visualize the reference hand and ankle trajectories."""

    use_vis_condition_pc: bool = False
    """Overlay actual hindsight and expected reference object PCs in pointcloud replay."""

    vis_condition_pc_point_radius: float = 0.006
    """Sphere radius used by the condition-PC comparison overlay."""

    randomize_trajectory: bool = False
    """Apply hierarchical planar transforms to the reference trajectory."""

    trajectory_global_rotation_range: float = 0.05
    """Maximum shared whole-scene yaw rotation sampled per environment, in radians."""

    trajectory_global_translation_range: list[float] = field(default_factory=lambda: [0.02, 0.02, 0.0])
    """Maximum shared whole-scene translation sampled per environment in x, y, z, in meters."""

    trajectory_rotation_range: float = 0.1
    """Maximum additional object/wrist interaction yaw, in radians."""

    trajectory_translation_range: list[float] = field(default_factory=lambda: [0.04, 0.04, 0.0])
    """Maximum additional object/wrist interaction translation in x, y, z, in meters."""

    trajectory_root_rotation_range: float = 0.015
    """Maximum root-only residual yaw rotation sampled per environment, in radians."""

    trajectory_root_translation_range: list[float] = field(default_factory=lambda: [0.005, 0.005, 0.0])
    """Maximum root-only residual translation sampled per environment in x, y, z, in meters."""

    trajectory_ankle_rotation_range: float = 0.015
    """Maximum residual yaw rotation shared by both ankle targets, in radians."""

    trajectory_ankle_translation_range: list[float] = field(default_factory=lambda: [0.005, 0.005, 0.0])
    """Maximum residual translation shared by both ankle targets in x, y, z, in meters."""

    validate_trajectory: bool = False
    """Validate augmented endpoint targets with batched kinematic IK before training."""

    trajectory_validation_threshold: float = 0.08
    """Maximum allowed wrist/ankle IK position error during trajectory validation, in meters."""

    trajectory_validation_projection_threshold: float = 0.05
    """Endpoint position error above which a frame is repaired with IK, in meters."""

    trajectory_max_validation_attempts: int = 3
    """Maximum number of sampled augmentation candidates validated before valid-copy fallback."""

    trajectory_validation_ik_iterations: int = 8
    """Number of damped-least-squares IK iterations used for each validation frame."""

    trajectory_validation_ik_damping: float = 0.05
    """Damping coefficient used by trajectory-validation IK."""

    trajectory_validation_orientation_threshold: float = 0.2
    """Maximum allowed wrist/ankle orientation error after IK, in radians."""

    trajectory_validation_projection_orientation_threshold: float = 0.15
    """Endpoint orientation error above which a frame is repaired with IK, in radians."""

    trajectory_validation_orientation_weight: float = 0.25
    """Relative orientation-task weight in trajectory-validation IK."""

    trajectory_validation_posture_gain: float = 0.1
    """Null-space bias toward the original retargeted joint posture."""

    trajectory_original_reference_fraction: float = 0.05
    """Fraction of environments reserved as exact, unaugmented source references."""

    # motion sampling related
    use_adaptive_timesteps_sampler: bool = False
    """During training, whether to prioritize training on motion segments where the robot fails often."""

    start_at_timestep_zero_prob: float = 0.0
    """Probability of starting at timestep zero."""

    freeze_at_timestep_zero_prob: float = 0.0
    """When starting at timestep 0, probability of freezing motion counter at 0 (not advancing).
    This makes the robot practice holding the initial pose. Only applies when episode starts at timestep 0.
    Sampled independently each policy step; expected wait is roughly 1 / (1 - p) steps before unfreezing."""

    enable_default_pose_prepend: bool = False
    """If True, pre-append interpolated frames from default pose to the motion's first pose.
    This provides a smooth transition trajectory that the policy can track."""

    default_pose_prepend_duration_s: float = 2.0
    """Duration in seconds of the pre-appended interpolation phase.
    Only used if enable_default_pose_prepend is True."""

    enable_default_pose_append: bool = False
    """If True, post-append interpolated frames from the motion's last pose back to default pose.
    This provides a smooth return trajectory that the policy can track."""

    default_pose_append_duration_s: float = 2.0
    """Duration in seconds of the post-appended interpolation phase.
    Only used if enable_default_pose_append is True."""

    # noise related
    noise_to_initial_pose: NoiseToInitialPoseConfig = field(default_factory=NoiseToInitialPoseConfig)
