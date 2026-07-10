from __future__ import annotations

from dataclasses import dataclass, field, replace

import torch

from ohm.rl.envs.wbt.wbt_manager import WholeBodyTrackingManager


@dataclass(frozen=True)
class EgoRayCasterCameraSettings:
    # Fixed URDF links are collapsed by Isaac Sim. Mount on the surviving
    # torso rigid body and use the mid360/head geometry as a calibrated offset.
    prim_path: str = '/World/envs/env_.*/Robot/torso_link'
    mesh_prim_paths: list[tuple[str, int | None]] = field(
        default_factory=lambda: [('/World/envs/env_.*/Object/.*', 3)]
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
    # InstinctLab G1 nominal head-camera pose, expressed in torso_link.
    offset_pos: tuple[float, float, float] = (0.0487988662, 0.01, 0.4378029938)
    # Approximately roll=0.5 deg, pitch=48 deg. Positive pitch points the
    # camera's +X optical axis down toward manipulated objects and terrain.
    offset_quat_wxyz: tuple[float, float, float, float] = (0.9135367613, 0.0043633093, 0.4067366431, 0.0)
    attach_yaw_only: bool = False
    # Wider G1 perception FOV from InstinctLab, with the Vid2Dex L515 raster.
    horizontal_fov_deg: float = 87.0
    vertical_fov_deg: float = 58.0
    height: int = 640
    width: int = 480
    depth_annotator: str = 'distance_to_image_plane'
    min_distance: float = 0.1
    max_distance: float = 2.5
    debug_vis: bool = False


class WholeBodyTrackingPointCloudManager(WholeBodyTrackingManager):
    ego_camera_settings = EgoRayCasterCameraSettings()

    def __init__(self, tyro_config, *, device):
        camera_cfg = self.ego_camera_settings
        existing_ego_cfg = tyro_config.simulator.config.scene.ego_pointcloud
        mesh_prim_paths = list(camera_cfg.mesh_prim_paths)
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
                attachment_body_names=['torso_link'],
                offset_pos=list(camera_cfg.offset_pos),
                offset_quat_wxyz=list(camera_cfg.offset_quat_wxyz),
                attach_yaw_only=camera_cfg.attach_yaw_only,
                horizontal_fov_deg=camera_cfg.horizontal_fov_deg,
                vertical_fov_deg=camera_cfg.vertical_fov_deg,
                min_distance=camera_cfg.min_distance,
                max_distance=camera_cfg.max_distance,
                include_terrain=existing_ego_cfg.include_terrain,
                hand_mesh_prim_paths=list(camera_cfg.hand_mesh_prim_paths),
                foot_mesh_prim_paths=list(camera_cfg.foot_mesh_prim_paths),
                include_rigid_objects=True,
                debug_vis=camera_cfg.debug_vis,
                camera_width=existing_ego_cfg.camera_width or camera_cfg.width,
                camera_height=existing_ego_cfg.camera_height or camera_cfg.height,
                camera_depth_annotator=camera_cfg.depth_annotator,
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
            camera_obs['rgb'] = rgb
        if segmentation_labels is not None:
            camera_obs['segmentation_labels'] = segmentation_labels
        return camera_obs
