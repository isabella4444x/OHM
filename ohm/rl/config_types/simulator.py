from __future__ import annotations

from dataclasses import field
from enum import Enum
from pathlib import Path
from typing import Any

import tyro
from pydantic import model_validator
from pydantic.dataclasses import dataclass
from typing_extensions import Annotated

from ohm.rl.config_types.viewer import ViewerConfig


@dataclass(frozen=True)
class ResetManagerConfig:
    """Configuration for the reset event manager."""

    events: list[Any] = field(default_factory=list)
    """List of reset event configurations to be managed."""


@dataclass(frozen=True)
class PhysxConfig:
    """Low-level PhysX solver settings."""

    solver_type: int
    """Solver type identifier passed to PhysX."""

    num_position_iterations: int
    """Number of position iterations per solver step."""

    num_velocity_iterations: int
    """Number of velocity iterations per solver step."""

    num_threads: int = 4
    """Worker thread count used by PhysX."""

    enable_dof_force_sensors: bool = False
    """Whether to enable force sensors on individual DOFs."""

    bounce_threshold_velocity: float = 0.5
    """Velocity threshold below which bounce responses are suppressed."""


@dataclass(frozen=True)
class MujocoXMLFilterCfg:
    """Configuration for filtering MuJoCo MJCF/XML robot files.

    This configuration controls how robot MJCF files are processed and filtered
    when loaded into the MuJoCo simulator. It allows removal of specific elements
    that may conflict with the simulation environment or cause issues.
    """

    enable: bool = False
    """Whether to enable XML filtering."""

    remove_lights: bool = True
    """Whether to remove <light> elements from the MJCF file."""

    remove_ground: bool = True
    """Whether to remove ground/floor/plane geometries from the MJCF file.
    Assumes these are top-level worldbody geoms."""

    ground_names: list[str] = field(default_factory=lambda: ["floor", "ground", "plane"])
    """List of geometry names to identify and remove as ground elements."""


@dataclass(frozen=True)
class SimEngineConfig:
    """Top-level simulation engine settings."""

    fps: int
    """Target simulation frames per second."""

    control_decimation: int
    """Number of physics steps between agent control updates."""

    substeps: int
    """Number of substeps per physics frame."""

    physx: PhysxConfig
    """PhysX solver configuration."""

    render_mode: str = "human"
    """Rendering mode requested from the simulator."""

    render_interval: int = 1
    """Number of physics frames between rendered frames."""

    max_episode_length_s: float = 20.0
    """Maximum episode length in seconds."""





@dataclass(frozen=True)
class IsaacGymPhysicsConfig:
    """Compatibility placeholder; IsaacGym backend is not wired in this OHM RL subset."""

    pass


@dataclass(frozen=True)
class IsaacSimPhysicsConfig:
    """Rigid-body material properties for the IsaacSim simulator.

    Provides 1:1 mapping to IsaacLab RigidBodyMaterialCfg for physics simulation.
    See PhysicsConfig for common physics parameter descriptions.
    """

    static_friction: float = 1.0
    """Static friction coefficient. Defaults to 1.0."""

    dynamic_friction: float = 1.0
    """Dynamic friction coefficient. Defaults to 1.0."""

    restitution: float = 0.0
    """Bounce coefficient. Defaults to 0.0."""

    friction_combine_mode: str = "multiply"
    """Friction combination mode. Options: "multiply", "max", "min", "average". Defaults to "multiply"."""

    restitution_combine_mode: str = "multiply"
    """Restitution combination mode. Options: "multiply", "max", "min", "average". Defaults to "multiply"."""


@dataclass(frozen=True)
class PhysicsConfig:
    """Unified physics configuration shared across simulators.

    Provides a unified interface for physics properties that can be used across
    different simulators, with simulator-specific sections for detailed control.
    """

    # Essential properties (supported by both simulators)
    kinematic_enabled: bool = False
    """Whether to enable kinematic behavior (static vs dynamic). Defaults to False."""

    mass: float | None = None
    """Direct mass override (highest priority). Defaults to None."""

    density: float | None = None
    """Density for mass calculation (medium priority). Defaults to None."""

    # Damping (both simulators support this!)
    linear_damping: float = 0.1
    """Linear velocity damping coefficient. Defaults to 0.1."""

    angular_damping: float = 0.1
    """Angular velocity damping coefficient. Defaults to 0.1."""

    max_linear_velocity: float = 1000.0
    """Maximum linear velocity limit. Defaults to 1000.0."""

    max_angular_velocity: float = 1000.0
    """Maximum angular velocity limit. Defaults to 1000.0."""

    isaacgym: IsaacGymPhysicsConfig | None = None
    """IsaacGym-specific physics configuration. Defaults to None."""

    isaacsim: IsaacSimPhysicsConfig | None = None
    """IsaacSim-specific physics configuration. Defaults to None."""


@dataclass(frozen=True)
class URDFSettings:
    """URDF-specific loader settings."""

    transform_root_link: str | None = None
    """Root link name for applying transforms. Defaults to None."""


@dataclass(frozen=True)
class ObjectPatternConfig:
    """Configuration for object patterns in scene files."""

    physics: PhysicsConfig | None = None
    """Physics configuration to apply to matching objects. Defaults to None."""


@dataclass(frozen=True)
class SceneFileConfig:
    """Individual scene file configuration.

    Configuration for loading scene files (USD/URDF) with transforms, filtering,
    and object-specific settings.
    """

    usd_path: str | None = None
    """Path to USD scene file. Defaults to None."""

    urdf_path: str | None = None
    """Path to URDF scene file. Defaults to None."""

    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Position offset [x, y, z]. Defaults to [0.0, 0.0, 0.0]."""

    orientation: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # [w,x,y,z]
    """Orientation quaternion [w, x, y, z]. Defaults to [1.0, 0.0, 0.0, 0.0]."""

    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    """Scale factors [x, y, z]. Defaults to [1.0, 1.0, 1.0]."""

    include_patterns: list[str] = field(default_factory=lambda: ["*"])
    """Patterns for including objects. Defaults to ["*"]."""

    exclude_patterns: list[str] = field(default_factory=list)
    """Patterns for excluding objects. Defaults to empty list."""

    object_configs: dict[str, ObjectPatternConfig] | None = None  # FIX: was Any
    """Object-specific configurations by pattern. Defaults to None."""

    asset_root: str | None = None
    """Root directory for resolving relative paths. Defaults to None."""

    urdf_settings: URDFSettings | None = None
    """URDF-specific settings. Defaults to None."""

    @model_validator(mode="after")
    def validate_urdf_transform_requirements(self) -> SceneFileConfig:
        """Require transform_root_link when URDF transform is applied"""
        if self.urdf_path:  # Only validate for URDF files
            has_transform = self.position != [0.0, 0.0, 0.0] or self.orientation != [1.0, 0.0, 0.0, 0.0]

            if has_transform:
                if not self.urdf_settings or not self.urdf_settings.transform_root_link:
                    raise ValueError(
                        f"URDF scene file '{self.urdf_path}' has position/orientation transform "
                        f"but missing required 'urdf_settings.transform_root_link'. "
                        f"Please specify which link to apply the transform to."
                    )
        return self

    def get_asset_path(self, format_type: str, fallback_root: str | None = None) -> str:
        """Get full path to asset file for specified format.

        Parameters
        ----------
        format_type : str
            Asset format type ('usd' or 'urdf').
        fallback_root : str, optional
            Fallback root directory if asset_root is not set.

        Returns
        -------
        str
            Full path to the asset file.

        Raises
        ------
        ValueError
            If the specified format is not configured for this source.
        """
        format_map = {
            "usd": self.usd_path,
            "urdf": self.urdf_path,
        }

        if format_type not in format_map or format_map[format_type] is None:
            raise ValueError(f"Asset format '{format_type}' not configured for this source")

        asset_path = format_map[format_type]
        assert asset_path is not None
        root_path = self.asset_root if self.asset_root is not None else fallback_root

        if not Path(asset_path).is_absolute():
            if not root_path:
                raise ValueError(f"Root path is required for relative path: {asset_path}")
            return str(Path(root_path) / asset_path)

        return asset_path

    def has_format(self, format_type: str, fallback_root: str | None = None) -> bool:
        """Check if format is configured and file exists.

        Parameters
        ----------
        format_type : str
            Asset format type ('usd' or 'urdf').
        fallback_root : str, optional
            Fallback root directory if asset_root is not set.

        Returns
        -------
        bool
            True if format is configured and file exists, False otherwise.
        """
        try:
            full_path = self.get_asset_path(format_type, fallback_root)
            return Path(full_path).exists()
        except ValueError:
            return False


@dataclass(frozen=True)
class RigidObjectConfig:
    """Configuration for individual rigid objects."""

    name: str
    """Name identifier for the rigid object."""

    urdf_path: str | None = None
    """Path to URDF file for the object. Defaults to None."""

    usd_path: str | None = None
    """Path to USD file for the object. Defaults to None."""

    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Position [x, y, z] of the object. Defaults to [0.0, 0.0, 0.0]."""

    orientation: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # [w,x,y,z]
    """Orientation quaternion [w, x, y, z] of the object. Defaults to [1.0, 0.0, 0.0, 0.0]."""

    physics: PhysicsConfig | None = None  # FIX: was Any
    """Physics configuration for the object. Defaults to None."""


@dataclass(frozen=True)
class CameraExtrinsicsRandomizationConfig:
    """Per-environment camera-mount perturbations sampled on environment reset."""

    enabled: bool = False
    """Whether to randomize the camera extrinsics independently in each environment."""

    position_noise_range: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.01])
    """Symmetric camera-local XYZ translation ranges in meters."""

    rotation_noise_range: list[float] = field(default_factory=lambda: [0.05, 0.1, 0.05])
    """Symmetric roll/pitch/yaw ranges in radians."""


@dataclass(frozen=True)
class EgoPointCloudConfig:
    """Configuration for a robot-mounted ego point-cloud sensor."""

    enabled: bool = False
    """Whether to enable the ego point-cloud sensor."""

    use_d435_camera: bool = False
    """Use the preserved ``d435_link`` camera profile and its dedicated robot URDF.

    When disabled, the WBT point-cloud environment keeps the original
    ``torso_link`` camera mount, URDF, raster size, and depth range.
    """

    camera_enabled: bool = False
    """Whether to enable the GPU tensor ray-caster camera observation."""

    camera_width: int = 0
    """Ray-caster camera image width; 0 lets the PC environment choose its default."""

    camera_height: int = 0
    """Ray-caster camera image height; 0 lets the PC environment choose its default."""

    camera_depth_annotator: str = "distance_to_image_plane"
    """Depth channel emitted by the ray-caster camera."""

    camera_depth_noise_enabled: bool = False
    """Also emit a noised depth image while keeping the raw metric depth."""

    camera_depth_noise_std_m: float = 0.0
    """Gaussian standard deviation in meters for the optional noised depth."""

    camera_depth_dropout_probability: float = 0.0
    """Independent valid-pixel dropout probability for the noised depth."""

    extrinsics_randomization: CameraExtrinsicsRandomizationConfig = field(
        default_factory=CameraExtrinsicsRandomizationConfig
    )
    """Optional GR00T-style camera extrinsic randomization, disabled by default."""

    attachment_body_names: list[str] = field(
        default_factory=lambda: [
            "head_link",
            "head",
            "Head",
            "head_yaw_link",
            "head_pitch_link",
            "torso_link",
            "torso",
            "Trunk",
            "pelvis",
        ]
    )
    """Body names to try in order when mounting the sensor."""

    offset_pos: list[float] = field(default_factory=lambda: [0.12, 0.0, 0.18])
    """Sensor offset [x, y, z] in the attachment body frame."""

    offset_quat_wxyz: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    """Sensor orientation offset quaternion in [w, x, y, z] format."""

    attach_yaw_only: bool = False
    """Whether to ignore roll/pitch of the attachment body when casting rays."""

    horizontal_fov_deg: float = 120.0
    """Horizontal field of view in degrees."""

    vertical_fov_deg: float = 90.0
    """Vertical field of view in degrees."""

    horizontal_resolution_deg: float = 4.0
    """Horizontal angular resolution in degrees."""

    vertical_resolution_deg: float = 6.0
    """Vertical angular resolution in degrees."""

    min_distance: float = 0.0
    """Minimum valid ray-cast distance in meters."""

    max_distance: float = 8.0
    """Maximum ray-cast distance in meters."""

    include_terrain: bool = True
    """Whether to include terrain/ground geometry in the point cloud."""

    include_robot_all: bool = True
    """Whether camera depth and its derived observation point cloud include all G1 robot meshes.

    When enabled, ``include_hands`` and ``include_foots`` are ignored. When
    disabled, those two switches select the partial robot mesh groups instead.
    Rigid objects remain independently controlled by ``include_rigid_objects``.
    """

    include_hands: bool = True
    """Whether to include hand/arm meshes when ``include_robot_all`` is disabled."""

    include_foots: bool = True
    """Whether to include foot/leg meshes when ``include_robot_all`` is disabled."""

    robot_mesh_prim_paths: Annotated[list[tuple[str, int | None]], tyro.conf.Suppress] = field(default_factory=list)
    """Live G1 mesh prims included when ``include_robot_all`` is enabled."""

    hand_mesh_prim_paths: Annotated[list[tuple[str, int | None]], tyro.conf.Suppress] = field(default_factory=list)
    """Live robot mesh prims assigned the hand/arm segmentation label."""

    foot_mesh_prim_paths: Annotated[list[tuple[str, int | None]], tyro.conf.Suppress] = field(default_factory=list)
    """Live robot mesh prims assigned the foot/leg segmentation label."""

    include_scene_files: bool = True
    """Whether to include loaded scene-file geometry in the point cloud."""

    include_rigid_objects: bool = True
    """Whether to include per-environment rigid objects in the point cloud."""

    debug_vis: bool = False
    """Whether to show IsaacLab debug visualization for the sensor."""



@dataclass(frozen=True)
class SceneConfig:
    """Composition of scene assets for the simulator."""

    replicate_physics: bool = True
    """Whether to reuse physics properties across duplicated assets."""

    asset_root: str | None = None
    """Optional root directory for relative asset paths."""

    scene_files: Annotated[list[SceneFileConfig] | None, tyro.conf.Suppress] = None
    """List of scene files (USD/URDF) to load. Set programmatically, not via CLI."""

    rigid_objects: Annotated[list[RigidObjectConfig] | None, tyro.conf.Suppress] = None
    """Standalone rigid objects to instantiate. Set programmatically, not via CLI."""

    env_spacing: float = 20.0
    """Distance between parallel environments in the grid layout."""

    ego_pointcloud: EgoPointCloudConfig = field(default_factory=lambda: EgoPointCloudConfig())
    """Optional robot-mounted ego point-cloud sensor configuration."""


@dataclass(frozen=True)
class VirtualGantryCfg:
    """Configuration parameters for virtual gantry system."""

    enabled: bool = False
    """Whether to enable the virtual gantry system."""

    attachment_body_names: list[str] = field(
        default_factory=lambda: ["Trunk", "torso_link", "torso", "base_link", "pelvis", "base"]
    )
    """List of body names to try for attachment (in preference order)."""

    stiffness: float = 200.0
    """Spring stiffness coefficient for elastic band force calculation."""

    damping: float = 100.0
    """Damping coefficient for velocity-based force damping."""

    height: float = 3.0
    """Default height for gantry anchor point in world coordinates."""

    point: list[float] | None = None
    """3D position of gantry anchor point [x, y, z]. If None, defaults to [0, 0, height]."""

    length: float = 0.0
    """Rest length of the elastic band (zero force distance)."""

    apply_force: float = 0.0
    """Additional force magnitude to apply (for manual force adjustment)."""

    apply_force_sign: int = -1
    """Sign multiplier for apply_force direction (-1 or 1)."""


@dataclass(frozen=True)
class BridgeConfig:
    """Configuration for robot SDK bridge integration.

    This configuration matches the parameters used in ohm.play's BaseSimulator
    for robot SDK communication and control.
    """

    enabled: bool = False
    """Whether to enable the bridge."""

    # Core bridge settings (from ohm.play BaseSimulator)
    use_joystick: bool = False
    """Whether to enable joystick/wireless controller support."""

    joystick_device: int = 0
    """Joystick device ID (Linux only)."""

    joystick_type: str = "xbox"
    """Type of joystick controller."""

    # SDK connection settings
    domain_id: int = 0
    """Domain ID for robot communication."""

    interface: str | None = None
    """Network interface for robot communication. Auto-detected if None."""

    # Rate limiting
    rate_limit_dt: float | None = None
    """Rate limiting timestep. If None, uses simulation timestep."""

    # ROS settings
    use_ros: bool = False
    """Whether to use ROS for communication."""




class MujocoBackend(str, Enum):
    """Compatibility enum retained for legacy randomization/config code."""

    CLASSIC = "classic"
    WARP = "warp"


@dataclass(frozen=True)
class MujocoWarpConfig:
    """Compatibility placeholder; OHM RL currently only wires IsaacSim."""

    pass


@dataclass(frozen=True)
class SimulatorInitConfig:
    """Top-level simulator initialisation configuration."""

    name: str
    """Name of the simulator backend (e.g. ``isaacgym``)."""

    sim: SimEngineConfig
    """Simulation engine configuration settings."""

    debug_viz: bool = True
    """Enable debug visualization (gantry lines, etc.)."""

    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    """Interactive viewer camera configuration.

    Configures camera tracking for the interactive viewer with advanced features:
    - Multiple camera modes (Fixed, Spherical, Cartesian)
    - Camera smoothing for stable viewing
    - Robot tracking with configurable body attachment

    Example:
        viewer=ViewerConfig(
            enabled=True,
            camera=SphericalCameraConfig(
                distance=3.0,
                azimuth=45.0,
                elevation=30.0,
            ),
        )
    """

    scene: SceneConfig = field(default_factory=SceneConfig)
    """Scene composition and asset configuration."""

    reset_manager: ResetManagerConfig = field(default_factory=ResetManagerConfig)
    """Reset event manager configuration."""

    contact_sensor_history_length: int = 3
    """Number of frames of contact data retained for sensors."""

    use_contact_match: bool = False
    """Create per-link sensors used by reference contact rewards and diagnostics."""

    sitting_randomization_manifest: str | None = None
    """Validated paired stool/reference bank; env i uses bank entry i modulo bank size."""

    randomize_object_scale: bool = False
    """Apply independent per-environment XYZ object scaling before PhysX starts."""

    object_scale_range: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "x": (0.9, 1.1),
            "y": (0.9, 1.1),
            "z": (0.9, 1.1),
        }
    )
    """Per-axis object scale factors relative to the authored object size."""

    object_scale_excluded_links: list[str] = field(default_factory=list)
    """Terrain rigid-body link names left at their authored scale (e.g. floor slabs)."""

    terrain_scale_anchor_bottom: bool = False
    """Scale terrain geometry about its local bounding-box bottom center."""

    contact_sensor_force_threshold: float = 1.0
    """Fallback force threshold in newtons for targets without an explicit threshold."""

    contact_sensor_force_thresholds: dict[str, float] = field(
        default_factory=lambda: {"object": 1.0, "terrain": 1.0}
    )
    """Per-target force thresholds used to convert online force magnitudes to contacts."""

    robot_mjcf_filter: MujocoXMLFilterCfg = field(default_factory=MujocoXMLFilterCfg)
    """MuJoCo-specific XML filtering configuration for robot MJCF files."""

    mujoco_backend: MujocoBackend = MujocoBackend.CLASSIC
    """MuJoCo physics backend selection.

    Determines which MuJoCo backend to use for physics simulation:
    - 'classic': CPU-based single environment (backward compatible, default)
    - 'warp': GPU-accelerated multi-environment with mujoco_warp

    This setting only applies when using the MuJoCo simulator (name='mujoco').
    For other simulators (isaacgym, isaacsim), this field is ignored.

    Command line usage:
        --simulator.config.mujoco-backend=warp
        --simulator.config.mujoco-backend=classic

    Or use the syntactic sugar configs:
        simulator:mujoco   (uses classic backend)
        simulator:mjwarp   (uses warp backend)
    """

    mujoco_warp: MujocoWarpConfig = field(default_factory=MujocoWarpConfig)
    """MuJoCo Warp backend memory allocation configuration.

    Controls GPU memory allocation for the Warp backend. Only used when
    mujoco_backend='warp'. Allows tuning contact and constraint capacity
    for different scenarios.

    Command line usage:
        --simulator.config.mujoco-warp.nconmax-per-env=128
        --simulator.config.mujoco-warp.njmax-per-env=1024
    """

    bridge: BridgeConfig = field(default_factory=BridgeConfig)
    """Robot SDK bridge configuration."""

    virtual_gantry: VirtualGantryCfg = field(default_factory=VirtualGantryCfg)
    """Virtual gantry system configuration."""


@dataclass(frozen=True)
class SimulatorConfig:
    """Wrapper for simulator instantiation."""

    _target_: str
    """Fully-qualified simulator factory target."""

    _recursive_: bool
    """Recursive instantiation flag."""

    config: SimulatorInitConfig
    """Structured simulator configuration passed to the factory."""
