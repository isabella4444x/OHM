from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch
from torchvision.utils import save_image

from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager


@dataclass(frozen=True)
class EgoRayCasterCameraSettings:
    robot_urdf_file: str | None = None
    attachment_body_name: str = 'torso_link'
    # Legacy OHM camera: fixed URDF links are collapsed by Isaac Sim, so mount
    # on the surviving torso rigid body with the calibrated optical offset.
    prim_path: str = '/World/envs/env_.*/Robot/torso_link'
    mesh_prim_paths: list[tuple[str, int | None]] = field(
        default_factory=lambda: [('/World/envs/env_.*/Object/.*', 3)]
    )
    # Keep this list aligned with InstinctLab's G1_29DOF_LINKS.  The depth=1
    # traversal selects each link's visual mesh children without adding the
    # D435 mount itself as camera-visible geometry.
    robot_mesh_prim_paths: list[tuple[str, int | None]] = field(
        default_factory=lambda: [
            ('/World/envs/env_.*/Robot/torso_link', 1),
            ('/World/envs/env_.*/Robot/left_shoulder_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_shoulder_roll_link', 1),
            ('/World/envs/env_.*/Robot/left_shoulder_yaw_link', 1),
            ('/World/envs/env_.*/Robot/left_elbow_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_roll_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_yaw_link', 1),
            ('/World/envs/env_.*/Robot/right_shoulder_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_shoulder_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_shoulder_yaw_link', 1),
            ('/World/envs/env_.*/Robot/right_elbow_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_yaw_link', 1),
            ('/World/envs/env_.*/Robot/waist_yaw_link', 1),
            ('/World/envs/env_.*/Robot/waist_roll_link', 1),
            ('/World/envs/env_.*/Robot/pelvis', 1),
            ('/World/envs/env_.*/Robot/left_hip_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_hip_roll_link', 1),
            ('/World/envs/env_.*/Robot/left_hip_yaw_link', 1),
            ('/World/envs/env_.*/Robot/left_knee_link', 1),
            ('/World/envs/env_.*/Robot/left_ankle_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_ankle_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_hip_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_hip_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_hip_yaw_link', 1),
            ('/World/envs/env_.*/Robot/right_knee_link', 1),
            ('/World/envs/env_.*/Robot/right_ankle_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_ankle_roll_link', 1),
        ]
    )
    hand_mesh_prim_paths: list[tuple[str, int | None]] = field(
        default_factory=lambda: [
            ('/World/envs/env_.*/Robot/left_elbow_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_roll_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_wrist_yaw_link', 1),
            ('/World/envs/env_.*/Robot/right_elbow_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_wrist_yaw_link', 1),
        ]
    )
    foot_mesh_prim_paths: list[tuple[str, int | None]] = field(
        default_factory=lambda: [
            ('/World/envs/env_.*/Robot/left_knee_link', 1),
            ('/World/envs/env_.*/Robot/left_ankle_pitch_link', 1),
            ('/World/envs/env_.*/Robot/left_ankle_roll_link', 1),
            ('/World/envs/env_.*/Robot/right_knee_link', 1),
            ('/World/envs/env_.*/Robot/right_ankle_pitch_link', 1),
            ('/World/envs/env_.*/Robot/right_ankle_roll_link', 1),
        ]
    )
    offset_pos: tuple[float, float, float] = (0.0487988662, 0.01, 0.4378029938)
    offset_quat_wxyz: tuple[float, float, float, float] = (
        0.9135367613,
        0.0043633093,
        0.4067366431,
        0.0,
    )
    attach_yaw_only: bool = False
    horizontal_fov_deg: float = 87.0
    vertical_fov_deg: float = 58.0
    # Use a lightweight 16:9 raster for the 87 x 58 degree camera model. It
    # retains enough candidates for 2048-point FPS while the depth branch is
    # ultimately reduced to 18 x 32.
    height: int = 120
    width: int = 213
    depth_annotator: str = 'distance_to_image_plane'
    min_distance: float = 0.1
    max_distance: float = 2.5
    debug_vis: bool = False


class WholeBodyTrackingPointCloudManager(WholeBodyTrackingManager):
    legacy_ego_camera_settings = EgoRayCasterCameraSettings()
    d435_ego_camera_settings = replace(
        legacy_ego_camera_settings,
        # Preserve the expert's physical articulation. An empty imported D435
        # link acquires simulator inertia and changes tracking dynamics.
        # Apply the exact d435_joint transform as a sensor offset instead.
        robot_urdf_file=None,
        attachment_body_name='torso_link',
        prim_path='/World/envs/env_.*/Robot/torso_link',
        offset_pos=(0.0576235, 0.01753, 0.41987),
        offset_quat_wxyz=(0.9149596678498247, 0.0, 0.40354529635239006, 0.0),
        height=120,
        width=213,
        max_distance=5.0,
    )
    # Compatibility alias for callers that inspect the original class setting.
    ego_camera_settings = legacy_ego_camera_settings

    def __init__(self, tyro_config, *, device):
        existing_ego_cfg = tyro_config.simulator.config.scene.ego_pointcloud
        self.use_d435_camera = bool(existing_ego_cfg.use_d435_camera)
        camera_cfg = (
            self.d435_ego_camera_settings
            if self.use_d435_camera
            else self.legacy_ego_camera_settings
        )
        self.ego_camera_settings = camera_cfg
        if camera_cfg.robot_urdf_file is not None:
            object.__setattr__(
                tyro_config,
                'robot',
                replace(
                    tyro_config.robot,
                    asset=replace(
                        tyro_config.robot.asset,
                        urdf_file=camera_cfg.robot_urdf_file,
                    ),
                ),
            )
        # The new extrinsic perturbation belongs to the d435 profile. Keeping
        # it disabled in legacy mode makes use_d435_camera=False behaviorally
        # identical to the original point-cloud camera.
        extrinsics_cfg = existing_ego_cfg.extrinsics_randomization
        if not self.use_d435_camera and extrinsics_cfg.enabled:
            extrinsics_cfg = replace(extrinsics_cfg, enabled=False)
        mesh_prim_paths = list(camera_cfg.mesh_prim_paths)
        if existing_ego_cfg.include_robot_all:
            mesh_prim_paths.extend(camera_cfg.robot_mesh_prim_paths)
        else:
            if existing_ego_cfg.include_hands:
                mesh_prim_paths.extend(camera_cfg.hand_mesh_prim_paths)
            if existing_ego_cfg.include_foots:
                mesh_prim_paths.extend(camera_cfg.foot_mesh_prim_paths)
        self.ego_camera_prim_path = camera_cfg.prim_path
        self.ego_camera_mesh_prim_paths = mesh_prim_paths
        self.ego_camera_min_distance = camera_cfg.min_distance
        pointcloud_scene = replace(
            tyro_config.simulator.config.scene,
            ego_pointcloud=replace(
                tyro_config.simulator.config.scene.ego_pointcloud,
                enabled=True,
                camera_enabled=True,
                attachment_body_names=[camera_cfg.attachment_body_name],
                offset_pos=list(camera_cfg.offset_pos),
                offset_quat_wxyz=list(camera_cfg.offset_quat_wxyz),
                attach_yaw_only=camera_cfg.attach_yaw_only,
                horizontal_fov_deg=camera_cfg.horizontal_fov_deg,
                vertical_fov_deg=camera_cfg.vertical_fov_deg,
                min_distance=camera_cfg.min_distance,
                max_distance=camera_cfg.max_distance,
                include_terrain=existing_ego_cfg.include_terrain,
                include_robot_all=existing_ego_cfg.include_robot_all,
                robot_mesh_prim_paths=list(camera_cfg.robot_mesh_prim_paths),
                hand_mesh_prim_paths=list(camera_cfg.hand_mesh_prim_paths),
                foot_mesh_prim_paths=list(camera_cfg.foot_mesh_prim_paths),
                include_rigid_objects=True,
                debug_vis=camera_cfg.debug_vis,
                camera_width=existing_ego_cfg.camera_width or camera_cfg.width,
                camera_height=existing_ego_cfg.camera_height or camera_cfg.height,
                camera_depth_annotator=camera_cfg.depth_annotator,
                extrinsics_randomization=extrinsics_cfg,
            ),
        )
        pointcloud_simulator_init = replace(tyro_config.simulator.config, scene=pointcloud_scene)
        object.__setattr__(
            tyro_config,
            'simulator',
            replace(
                tyro_config.simulator,
                _target_='ohm.rl.simulator.isaacsim.isaacsim_pointcloud.IsaacSim',
                config=pointcloud_simulator_init,
            ),
        )
        super().__init__(tyro_config, device=device)
        motion_term = getattr(getattr(tyro_config, "command", None), "setup_terms", {}).get(
            "motion_command"
        )
        motion_cfg = getattr(motion_term, "params", {}).get("motion_config") if motion_term else None
        self._condition_pc_visualization_enabled = bool(
            getattr(motion_cfg, "use_vis_condition_pc", False)
        )
        self._condition_pc_point_radius = float(
            getattr(motion_cfg, "vis_condition_pc_point_radius", 0.006)
        )
        self._condition_pc_visualizer = None
        self._condition_pc_actual = None
        self._condition_pc_expected = None
        if self._condition_pc_visualization_enabled:
            self._setup_condition_pointcloud_visualizer()

    def _reset_buffers_callback(self, env_ids, target_buf=None):
        super()._reset_buffers_callback(env_ids, target_buf)
        randomize_camera = getattr(
            self.simulator, 'randomize_ego_camera_extrinsics', None
        )
        if callable(randomize_camera):
            randomize_camera(env_ids)

    def _setup_condition_pointcloud_visualizer(self) -> None:
        """Create a red(actual)/cyan(reference) object-PC overlay."""
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/ConditionPointCloudComparison",
            markers={
                "actual_hindsight": sim_utils.SphereCfg(
                    radius=self._condition_pc_point_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.05, 0.05)
                    ),
                ),
                "expected_reference": sim_utils.SphereCfg(
                    radius=self._condition_pc_point_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.05, 1.0, 1.0)
                    ),
                ),
            },
        )
        self._condition_pc_visualizer = VisualizationMarkers(cfg)

    def install_condition_pointcloud_comparison(
        self,
        actual_hindsight_points_env: torch.Tensor,
        expected_reference_points_env: torch.Tensor,
        env_id: int | None = 0,
    ) -> None:
        """Install replay point-cloud sequences for the optional overlay.

        Inputs are env-local XYZ arrays with shape ``[T,N,3]`` or ``[N,3]``;
        a batch ``[B,T,N,3]`` may be supplied when ``env_id`` is ``None``.
        They are intentionally not fed to the policy and do not alter reward.
        """
        if self._condition_pc_visualizer is None:
            return
        actual = torch.as_tensor(actual_hindsight_points_env, device=self.device, dtype=torch.float32)
        expected = torch.as_tensor(expected_reference_points_env, device=self.device, dtype=torch.float32)
        if actual.ndim not in (3, 4) or expected.ndim not in (3, 4):
            raise ValueError("Condition-PC overlay expects [T,N,3] or [B,T,N,3] arrays")
        if env_id is not None and actual.ndim == 4:
            actual = actual[int(env_id)]
        if env_id is not None and expected.ndim == 4:
            expected = expected[int(env_id)]
        self._condition_pc_actual = actual
        self._condition_pc_expected = expected
        self.update_condition_pointcloud_comparison(0, env_id=env_id)

    def update_condition_pointcloud_comparison(
        self, frame_idx: int, *, env_id: int | None = 0
    ) -> None:
        if self._condition_pc_visualizer is None:
            return
        actual = self._condition_pc_actual
        expected = self._condition_pc_expected
        if actual is None or expected is None:
            return
        if actual.ndim == 3:
            actual = actual[min(max(int(frame_idx), 0), actual.shape[0] - 1)]
        if expected.ndim == 3:
            expected = expected[min(max(int(frame_idx), 0), expected.shape[0] - 1)]
        if actual.ndim == 4:
            actual = actual[:, min(max(int(frame_idx), 0), actual.shape[1] - 1)]
        if expected.ndim == 4:
            expected = expected[:, min(max(int(frame_idx), 0), expected.shape[1] - 1)]
        points = torch.cat((actual.reshape(-1, 3), expected.reshape(-1, 3)), dim=0)
        marker_indices = torch.cat(
            (
                torch.zeros(actual.reshape(-1, 3).shape[0], device=self.device, dtype=torch.long),
                torch.ones(expected.reshape(-1, 3).shape[0], device=self.device, dtype=torch.long),
            )
        )
        origins = getattr(getattr(self.simulator, "scene", None), "env_origins", None)
        if origins is not None:
            if env_id is None and actual.ndim == 2:
                points = points + origins[0]
            elif env_id is not None:
                points = points + origins[int(env_id)]
        self._condition_pc_visualizer.visualize(points, marker_indices=marker_indices)

    def hide_condition_pointcloud_comparison(self) -> None:
        if self._condition_pc_visualizer is not None:
            self._condition_pc_visualizer.set_visibility(False)

    def get_ego_pointcloud_world(self):
        return getattr(self.simulator, 'get_ego_pointcloud_world', lambda: None)()

    def get_ego_pointcloud_sensor(self):
        return getattr(self.simulator, 'get_ego_pointcloud_sensor', lambda: None)()

    def get_ego_pointcloud_mask(self):
        return getattr(self.simulator, 'get_ego_pointcloud_mask', lambda: None)()

    def get_ego_sensor_pos_w(self):
        return getattr(self.simulator, 'get_ego_sensor_pos_w', lambda: None)()

    def get_ego_sensor_quat_w(self):
        return getattr(self.simulator, 'get_ego_sensor_quat_w', lambda: None)()

    def get_ego_camera_rgb(self):
        return getattr(self.simulator, 'get_ego_camera_rgb', lambda: None)()

    def get_ego_camera_depth(self):
        return getattr(self.simulator, 'get_ego_camera_depth', lambda: None)()

    def get_ego_camera_mask(self):
        return getattr(self.simulator, 'get_ego_camera_mask', lambda: None)()

    def get_ego_camera_segmentation_labels(self):
        return getattr(self.simulator, 'get_ego_camera_segmentation_labels', lambda: None)()

    def get_ego_camera_intrinsics(self):
        return getattr(self.simulator, 'get_ego_camera_intrinsics', lambda: None)()

    def get_ego_camera_pose(self):
        return getattr(self.simulator, 'get_ego_camera_pose', lambda: None)()

    def get_camera_observations(self):
        """Return Vid2Dex-style ego camera observations for data collection."""
        depth_and_labels_getter = getattr(self.simulator, 'get_ego_camera_depth_and_segmentation_labels', None)
        if callable(depth_and_labels_getter):
            depth, segmentation_labels = depth_and_labels_getter()
        else:
            depth = self.get_ego_camera_depth()
            segmentation_labels = self.get_ego_camera_segmentation_labels()
        intrinsics = self.get_ego_camera_intrinsics()
        camera_pose = self.get_ego_camera_pose()
        if depth is None or intrinsics is None or camera_pose is None:
            return None

        mask = torch.isfinite(depth) & (depth > 0.0)
        # save_image(torch.nan_to_num(depth[0], nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(0), '/root/OHM/depth_img.png', normalize=True)

        camera_obs = {
            'depth': depth,
            'depth_valid': mask,
            'mask': mask,
            'intrinsics': intrinsics,
            'camera_pose': camera_pose,
        }
        noised_depth = getattr(self.simulator, 'get_ego_camera_depth_noised', lambda: None)()
        if noised_depth is not None:
            camera_obs['depth_noised'] = noised_depth
        rgb = self.get_ego_camera_rgb()
        if rgb is not None:
            # save_image(rgb[0, ..., :3].permute(2, 0, 1).float().div(255.0 if rgb.dtype == torch.uint8 else 1.0).clamp(0.0, 1.0), '/root/OHM/rgb_img.png')
            camera_obs['rgb'] = rgb
        if segmentation_labels is not None:
            camera_obs['segmentation_labels'] = segmentation_labels
        return camera_obs
