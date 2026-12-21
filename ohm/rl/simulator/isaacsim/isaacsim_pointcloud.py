from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import math

import numpy as np
import torch
import isaacsim.core.utils.prims as prim_utils
import isaaclab.utils.math as math_utils
import trimesh
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from loguru import logger

from ohm.rl.utils.module_utils import get_assets_root
from ohm.rl.utils.path import resolve_data_file_path
from ohm.rl.sensors.noisy_camera import NoisyGroupedRayCasterCamera, NoisyGroupedRayCasterCameraCfg
from ohm.rl.utils.noise import DepthArtifactNoiseCfg, DepthNormalizationCfg, RangeBasedGaussianNoiseCfg
from ohm.rl.simulator.isaacsim.isaacsim import IsaacSim as BaseIsaacSim


class IsaacSim(BaseIsaacSim):
    def __init__(self, tyro_config, terrain_manager, device: str):
        self._ego_pointcloud_max_distance = None
        self._ego_pointcloud_body_name = None
        self._ego_pointcloud_offset_pos = None
        self._ego_pointcloud_offset_quat = None
        self._ego_pointcloud_local_points = None
        self._ego_camera_mesh = None
        self._ego_camera_mesh_paths = []
        self._ego_camera_intersector = None
        self._ego_camera = None
        self._ego_camera_uses_gpu_tensor = False
        self._ego_camera_ray_dirs_sensor = None
        self._ego_camera_intrinsics = None
        super().__init__(tyro_config, terrain_manager, device)

    def _setup_scene(self) -> None:
        super()._setup_scene()
        self._maybe_setup_ego_pointcloud()
        self._maybe_setup_ego_raycaster_camera()

    def _maybe_setup_ego_raycaster_camera(self) -> None:
        cfg = self.simulator_config.scene.ego_pointcloud
        if not cfg.enabled or not cfg.camera_enabled:
            return
        mesh_entries = self._build_raycaster_mesh_paths()
        if not mesh_entries:
            logger.warning('Ego ray-caster camera requested but no object mesh paths were found.')
            return
        self._init_ego_raycaster_camera_gpu(mesh_entries)

    def _init_ego_raycaster_camera_gpu(self, mesh_entries: list[tuple[str, int | None, int]]) -> None:
        cfg = self.simulator_config.scene.ego_pointcloud
        body_name, fixed_link_pos, fixed_link_quat = self._resolve_pointcloud_attachment(cfg.attachment_body_names)
        cfg_offset_pos = torch.tensor(cfg.offset_pos, device=self.device, dtype=torch.float32)
        cfg_offset_quat = torch.tensor(cfg.offset_quat_wxyz, device=self.device, dtype=torch.float32)
        self._ego_pointcloud_body_name = body_name
        self._ego_pointcloud_max_distance = cfg.max_distance
        self._ego_pointcloud_offset_pos = fixed_link_pos + math_utils.quat_apply(fixed_link_quat.unsqueeze(0), cfg_offset_pos.unsqueeze(0))[0]
        self._ego_pointcloud_offset_quat = math_utils.quat_mul(fixed_link_quat.unsqueeze(0), cfg_offset_quat.unsqueeze(0))[0]

        mesh_prim_paths = []
        mesh_semantic_labels = {}
        seen_mesh_directives: set[str] = set()
        object_mesh_scales = self._object_mesh_scales()
        for source, depth, semantic_label in mesh_entries:
            if source.startswith(('@plane:', '/World/')):
                directive = source
            else:
                source_path = Path(source).resolve()
                scale = object_mesh_scales.get(source_path, (1.0, 1.0, 1.0))
                directive = f'@obj:{source_path}|scale={scale[0]},{scale[1]},{scale[2]}'
            if directive in seen_mesh_directives:
                continue
            seen_mesh_directives.add(directive)
            mesh_prim_paths.append((directive, depth))
            mesh_semantic_labels[directive] = semantic_label
            if directive.startswith('@obj:'):
                source_path, _, scale_text = directive.removeprefix('@obj:').partition('|scale=')
                source_mesh = trimesh.load(source_path, force='mesh', process=False)
                if scale_text:
                    source_mesh.vertices = np.asarray(source_mesh.vertices) * np.asarray([float(value) for value in scale_text.split(',')])
                logger.info(
                    'Raycaster object semantic={} uses complete mesh: vertices={}, faces={}, bounds={}, watertight={}',
                    semantic_label,
                    len(source_mesh.vertices),
                    len(source_mesh.faces),
                    source_mesh.bounds.tolist(),
                    source_mesh.is_watertight,
                )
        noise_pipeline = {
            'normalize': DepthNormalizationCfg(
                depth_range=(0.0, float(cfg.max_distance)),
                normalize=False,
            ),
        }
        if cfg.camera_depth_noise_enabled and cfg.camera_depth_noise_std_m > 0.0:
            noise_pipeline['range_gaussian'] = RangeBasedGaussianNoiseCfg(
                min_value=0.0,
                max_value=float(cfg.max_distance),
                noise_std=float(cfg.camera_depth_noise_std_m),
            )
        if cfg.camera_depth_noise_enabled and cfg.camera_depth_dropout_probability > 0.0:
            noise_pipeline['dropout_artifacts'] = DepthArtifactNoiseCfg(
                artifacts_prob=float(cfg.camera_depth_dropout_probability),
                noise_value=0.0,
            )
        camera_cfg = NoisyGroupedRayCasterCameraCfg(
            prim_path=f'/World/envs/env_.*/Robot/{body_name}',
            mesh_prim_paths=mesh_prim_paths,
            mesh_semantic_labels=mesh_semantic_labels,
            offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                pos=tuple(float(v) for v in self._ego_pointcloud_offset_pos.detach().cpu().tolist()),
                rot=tuple(float(v) for v in self._ego_pointcloud_offset_quat.detach().cpu().tolist()),
                convention='world',
            ),
            attach_yaw_only=False,
            pattern_cfg=PinholeCameraPatternCfg(
                focal_length=1.0,
                horizontal_aperture=2 * math.tan(math.radians(cfg.horizontal_fov_deg) / 2),
                vertical_aperture=2 * math.tan(math.radians(cfg.vertical_fov_deg) / 2),
                height=int(cfg.camera_height),
                width=int(cfg.camera_width),
            ),
            data_types=[cfg.camera_depth_annotator],
            noise_pipeline=noise_pipeline,
            extrinsics_randomization_enabled=bool(cfg.extrinsics_randomization.enabled),
            extrinsics_position_noise_range=tuple(
                float(value) for value in cfg.extrinsics_randomization.position_noise_range
            ),
            extrinsics_rotation_noise_range=tuple(
                float(value) for value in cfg.extrinsics_randomization.rotation_noise_range
            ),
            update_period=0,
            debug_vis=cfg.debug_vis,
            depth_clipping_behavior='none',
            min_distance=float(cfg.min_distance),
            max_distance=float(cfg.max_distance),
        )
        self._ego_camera = NoisyGroupedRayCasterCamera(camera_cfg)
        self.scene.sensors['ego_camera'] = self._ego_camera
        self._ego_camera_uses_gpu_tensor = True
        logger.info(
            'Created noisy GPU tensor ego ray-caster camera on {} with {} mesh files at {}x{} ({}) '
            'range=[{}, {}]m extrinsics_randomization={}',
            body_name,
            len(mesh_prim_paths),
            cfg.camera_width,
            cfg.camera_height,
            cfg.camera_depth_annotator,
            cfg.min_distance,
            cfg.max_distance,
            cfg.extrinsics_randomization.enabled,
        )

    def randomize_ego_camera_extrinsics(self, env_ids=None) -> None:
        """Resample camera-local extrinsics for reset environments when enabled."""
        if self._ego_camera is None:
            return
        randomize = getattr(self._ego_camera, 'randomize_extrinsics', None)
        if callable(randomize):
            randomize(env_ids)

    def _init_ego_raycaster_camera(self, mesh_entries: list[tuple[Path, int | None]]) -> None:
        cfg = self.simulator_config.scene.ego_pointcloud
        body_name, fixed_link_pos, fixed_link_quat = self._resolve_pointcloud_attachment(cfg.attachment_body_names)
        self._ego_pointcloud_body_name = body_name
        self._ego_pointcloud_max_distance = cfg.max_distance
        cfg_offset_pos = torch.tensor(cfg.offset_pos, device=self.device, dtype=torch.float32)
        cfg_offset_quat = torch.tensor(cfg.offset_quat_wxyz, device=self.device, dtype=torch.float32)
        self._ego_pointcloud_offset_pos = fixed_link_pos + math_utils.quat_apply(fixed_link_quat.unsqueeze(0), cfg_offset_pos.unsqueeze(0))[0]
        self._ego_pointcloud_offset_quat = math_utils.quat_mul(fixed_link_quat.unsqueeze(0), cfg_offset_quat.unsqueeze(0))[0]
        mesh_paths = [path for path, _ in mesh_entries]
        self._ego_camera_mesh_paths = mesh_paths
        meshes = [trimesh.load(path, force='mesh', process=False) for path in mesh_paths]
        if any(mesh.is_empty for mesh in meshes):
            empty_paths = [str(path) for path, mesh in zip(mesh_paths, meshes, strict=True) if mesh.is_empty]
            raise RuntimeError(f'Empty mesh files in ego ray-caster camera setup: {empty_paths}')
        self._ego_camera_mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        self._ego_camera_intersector = trimesh.ray.ray_triangle.RayMeshIntersector(self._ego_camera_mesh)
        self._ego_camera_ray_dirs_sensor, self._ego_camera_intrinsics = self._build_ego_camera_model(cfg)
        logger.info(
            'Created ego mesh ray-caster camera on {} with {} mesh files at {}x{} ({})',
            body_name,
            len(mesh_paths),
            cfg.camera_width,
            cfg.camera_height,
            cfg.camera_depth_annotator,
        )
        logger.debug('Ego ray-caster mesh paths: {}', [str(path) for path in mesh_paths])

    def _build_ego_camera_model(self, cfg):
        height = int(cfg.camera_height)
        width = int(cfg.camera_width)
        tan_h = math.tan(math.radians(cfg.horizontal_fov_deg) * 0.5)
        tan_v = math.tan(math.radians(cfg.vertical_fov_deg) * 0.5)
        xs = np.ones((height, width), dtype=np.float32)
        ys = np.linspace(tan_h, -tan_h, width, dtype=np.float32)[None, :].repeat(height, axis=0)
        zs = np.linspace(tan_v, -tan_v, height, dtype=np.float32)[:, None].repeat(width, axis=1)
        dirs = np.stack([xs, ys, zs], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        intrinsics = torch.zeros((self.training_config.num_envs, 3, 3), device=self.device, dtype=torch.float32)
        intrinsics[:, 0, 0] = width / (2.0 * tan_h)
        intrinsics[:, 1, 1] = height / (2.0 * tan_v)
        intrinsics[:, 0, 2] = width / 2.0
        intrinsics[:, 1, 2] = height / 2.0
        intrinsics[:, 2, 2] = 1.0
        return torch.tensor(dirs.reshape(-1, 3), device=self.device, dtype=torch.float32), intrinsics

    def _resolve_pointcloud_attachment(self, candidates: list[str]) -> tuple[str, torch.Tensor, torch.Tensor]:
        zero_pos = torch.zeros(3, device=self.device, dtype=torch.float32)
        identity_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        available = list(getattr(self.robot_config, 'body_names', []))
        use_d435_camera = bool(
            getattr(self.simulator_config.scene.ego_pointcloud, 'use_d435_camera', False)
        )
        for body_name in candidates:
            if body_name in available:
                return body_name, zero_pos, identity_quat

            # Camera-only fixed bodies are deliberately excluded from OHM's
            # policy/reward body ordering. During scene setup their USD prims
            # already exist, while the articulation PhysX view does not.
            if use_d435_camera:
                direct_prim = prim_utils.get_prim_at_path(
                    f'/World/envs/env_0/Robot/{body_name}'
                )
                if direct_prim.IsValid():
                    logger.info('Ego sensor attached directly to preserved body {}.', body_name)
                    return body_name, zero_pos, identity_quat

            fixed_parent = self._find_fixed_parent_link_pose(body_name)
            if fixed_parent is None:
                continue
            parent_name, parent_to_child_pos, parent_to_child_quat = fixed_parent
            if parent_name in available:
                logger.info(
                    'Ego sensor requested fixed link {}; using rigid body {} with URDF fixed offset.',
                    body_name,
                    parent_name,
                )
                return parent_name, parent_to_child_pos, parent_to_child_quat
        raise ValueError(f'Could not resolve ego pointcloud attachment body from {candidates}; available={available}')

    def _robot_urdf_path(self) -> Path | None:
        asset = getattr(self.robot_config, 'asset', None)
        if asset is None:
            return None
        asset_root = asset.asset_root
        if asset_root.startswith('@assets'):
            asset_root = asset_root.replace('@assets', get_assets_root())
        elif asset_root.startswith('@ohm'):
            asset_root = asset_root.replace('@ohm', get_assets_root())
        elif asset_root.startswith('@holosoma'):
            asset_root = asset_root.replace('@holosoma', get_assets_root())
        urdf_path = Path(asset_root) / asset.urdf_file
        return urdf_path if urdf_path.exists() else None

    def _find_fixed_parent_link_pose(self, child_link_name: str) -> tuple[str, torch.Tensor, torch.Tensor] | None:
        urdf_path = self._robot_urdf_path()
        if urdf_path is None:
            return None
        root = ET.parse(urdf_path).getroot()
        for joint in root.findall('joint'):
            if joint.attrib.get('type') != 'fixed':
                continue
            child = joint.find('child')
            if child is None or child.attrib.get('link') != child_link_name:
                continue
            parent = joint.find('parent')
            if parent is None:
                return None
            origin = joint.find('origin')
            xyz = [0.0, 0.0, 0.0]
            rpy = [0.0, 0.0, 0.0]
            if origin is not None:
                xyz = [float(value) for value in origin.attrib.get('xyz', '0 0 0').split()]
                rpy = [float(value) for value in origin.attrib.get('rpy', '0 0 0').split()]
            pos = torch.tensor(xyz, device=self.device, dtype=torch.float32)
            quat = self._quat_from_rpy(rpy)
            return parent.attrib['link'], pos, quat
        return None

    def _quat_from_rpy(self, rpy: list[float]) -> torch.Tensor:
        roll, pitch, yaw = rpy
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        return torch.tensor(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            device=self.device,
            dtype=torch.float32,
        )

    def _object_mesh_entries(self) -> list[tuple[Path, int | None]]:
        object_urdf = self.robot_config.object.object_urdf_path
        if not object_urdf:
            return []
        urdf_path = Path(resolve_data_file_path(object_urdf))
        if not urdf_path.exists():
            return []
        mesh_entries: list[tuple[Path, int | None]] = []
        seen_mesh_paths: set[Path] = set()
        root = ET.parse(urdf_path).getroot()
        for mesh_elem in root.findall('.//mesh'):
            filename = mesh_elem.attrib.get('filename')
            if not filename:
                continue
            mesh_path = Path(filename)
            if not mesh_path.is_absolute():
                mesh_path = urdf_path.parent / mesh_path
            mesh_path = mesh_path.resolve()
            if mesh_path.exists() and mesh_path not in seen_mesh_paths:
                seen_mesh_paths.add(mesh_path)
                mesh_entries.append((mesh_path, 3))
        if not mesh_entries and root.get("name") == "four_leg_stool":
            import tempfile
            parts = []
            for visual in root.findall("./link/visual"):
                box = visual.find("geometry/box")
                if box is None:
                    raise ValueError("Expected a stool box")
                origin = visual.find("origin")
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                tf = trimesh.transformations.euler_matrix(*rpy)
                tf[:3, 3] = xyz
                parts.append(trimesh.creation.box(extents=np.fromstring(box.get("size"),sep=" "),transform=tf))
            if len(parts) != 5:
                raise ValueError("Expected seat and four stool legs")
            if not hasattr(self, "_stool_mesh_dir"):
                self._stool_mesh_dir = tempfile.TemporaryDirectory(prefix="ohm_stool_pc_")
            path = Path(self._stool_mesh_dir.name) / "stool.obj"
            if not path.exists():
                trimesh.util.concatenate(parts).export(str(path))
            mesh_entries.append((path,3))
        return mesh_entries

    def _object_mesh_scales(self) -> dict[Path, tuple[float, float, float]]:
        object_urdf = self.robot_config.object.object_urdf_path
        if not object_urdf:
            return {}
        urdf_path = Path(resolve_data_file_path(object_urdf))
        if not urdf_path.is_file():
            return {}
        scales: dict[Path, tuple[float, float, float]] = {}
        for mesh_elem in ET.parse(urdf_path).getroot().findall('.//mesh'):
            filename = mesh_elem.attrib.get('filename')
            if not filename:
                continue
            path = Path(filename)
            if not path.is_absolute():
                path = urdf_path.parent / path
            scale = tuple(float(value) for value in mesh_elem.attrib.get('scale', '1 1 1').split())
            if len(scale) != 3 or any(value <= 0 for value in scale):
                raise ValueError(f'Invalid URDF mesh scale for {path}: {scale}')
            resolved = path.resolve()
            if resolved in scales and scales[resolved] != scale:
                raise ValueError(f'Conflicting URDF mesh scales for {resolved}')
            scales[resolved] = scale
        return scales

    def _terrain_raycaster_mesh_entries(self) -> list[tuple[str, int | None, int]]:
        cfg = self.simulator_config.scene.ego_pointcloud
        if not cfg.include_terrain:
            return []
        terrain_state = self.terrain_manager.get_state('locomotion_terrain')
        mesh_type = str(terrain_state.mesh_type).lower()
        if mesh_type.endswith('plane'):
            return [('@plane:ground', None, 1)]
        return [('/World/ground/.*', 6, 1)]

    def _build_raycaster_mesh_paths(self) -> list[tuple[str, int | None, int]]:
        cfg = self.simulator_config.scene.ego_pointcloud
        mesh_entries = list(self._terrain_raycaster_mesh_entries())
        if cfg.include_robot_all:
            robot_paths = cfg.robot_mesh_prim_paths
            if not robot_paths:
                raise RuntimeError(
                    'include_robot_all=True requires robot_mesh_prim_paths from the PC environment.'
                )
            # Label 2 is the complete robot. Partial mode retains the existing
            # hand=4 and foot=5 labels for dataset inspection.
            mesh_entries.extend((path, depth, 2) for path, depth in robot_paths)
        else:
            if cfg.include_hands:
                hand_paths = cfg.hand_mesh_prim_paths or [
                    ('/World/envs/env_.*/Robot/left_wrist_yaw_link', 1),
                    ('/World/envs/env_.*/Robot/right_wrist_yaw_link', 1),
                ]
                mesh_entries.extend((path, depth, 4) for path, depth in hand_paths)
            if cfg.include_foots:
                foot_paths = cfg.foot_mesh_prim_paths or [
                    ('/World/envs/env_.*/Robot/left_ankle_roll_link', 1),
                    ('/World/envs/env_.*/Robot/right_ankle_roll_link', 1),
                ]
                mesh_entries.extend((path, depth, 5) for path, depth in foot_paths)
        if cfg.include_rigid_objects:
            mesh_entries.extend((str(path), depth, 3) for path, depth in self._object_mesh_entries())
        return mesh_entries

    def _object_mesh_paths(self) -> list[Path]:
        return [path for path, _ in self._object_mesh_entries()]

    def _maybe_setup_ego_pointcloud(self) -> None:
        cfg = self.simulator_config.scene.ego_pointcloud
        if not cfg.enabled:
            return
        object_mesh_paths = self._object_mesh_paths()
        if not object_mesh_paths:
            return
        body_name, fixed_link_pos, fixed_link_quat = self._resolve_pointcloud_attachment(cfg.attachment_body_names)
        self._ego_pointcloud_body_name = body_name
        self._ego_pointcloud_max_distance = cfg.max_distance
        cfg_offset_pos = torch.tensor(cfg.offset_pos, device=self.device, dtype=torch.float32)
        cfg_offset_quat = torch.tensor(cfg.offset_quat_wxyz, device=self.device, dtype=torch.float32)
        self._ego_pointcloud_offset_pos = fixed_link_pos + math_utils.quat_apply(fixed_link_quat.unsqueeze(0), cfg_offset_pos.unsqueeze(0))[0]
        self._ego_pointcloud_offset_quat = math_utils.quat_mul(fixed_link_quat.unsqueeze(0), cfg_offset_quat.unsqueeze(0))[0]
        vertical_channels = max(1, int(round(cfg.vertical_fov_deg / max(cfg.vertical_resolution_deg, 1e-3))) + 1)
        horizontal_channels = max(1, int(round(cfg.horizontal_fov_deg / max(cfg.horizontal_resolution_deg, 1e-3))) + 1)
        num_points = vertical_channels * horizontal_channels
        mesh = trimesh.load(object_mesh_paths[0], force='mesh', process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        if vertices.size == 0:
            raise RuntimeError(f'No vertices found in object mesh: {object_mesh_paths[0]}')
        indices = np.linspace(0, len(vertices) - 1, num_points, dtype=np.int64)
        local_points = vertices[indices]
        local_points *= np.asarray(self._object_mesh_scales().get(object_mesh_paths[0].resolve(), (1.0, 1.0, 1.0)), dtype=np.float32)
        self._ego_pointcloud_local_points = torch.tensor(local_points, device=self.device, dtype=torch.float32)

    def _get_ego_sensor_pose_w(self):
        use_d435_camera = bool(
            getattr(self.simulator_config.scene.ego_pointcloud, 'use_d435_camera', False)
        )
        if self._ego_camera is not None and use_d435_camera:
            camera_data = self._ego_camera.data
            return camera_data.pos_w, camera_data.quat_w_world
        if self._ego_pointcloud_body_name is None or self._ego_pointcloud_offset_pos is None:
            return None, None
        body_names = list(getattr(self, 'body_names', getattr(self, '_body_list', [])))
        body_idx = body_names.index(self._ego_pointcloud_body_name)
        parent_pos_w = self._rigid_body_pos[:, body_idx].clone()
        parent_quat_xyzw = self._rigid_body_rot[:, body_idx].clone()
        parent_quat_w = parent_quat_xyzw[:, [3, 0, 1, 2]]
        offset_pos = self._ego_pointcloud_offset_pos.unsqueeze(0).expand(parent_pos_w.shape[0], -1)
        offset_quat = self._ego_pointcloud_offset_quat.unsqueeze(0).expand(parent_quat_w.shape[0], -1)
        sensor_pos_w = parent_pos_w + math_utils.quat_apply(parent_quat_w, offset_pos)
        sensor_quat_w = math_utils.quat_mul(parent_quat_w, offset_quat)
        return sensor_pos_w, sensor_quat_w

    def get_ego_camera_rgb(self):
        return None

    def get_ego_camera_intrinsics(self):
        if self._ego_camera is not None:
            return self._ego_camera.data.intrinsic_matrices.clone()
        return self._ego_camera_intrinsics

    def get_ego_camera_pose(self):
        if self._ego_camera is not None:
            camera_pos = self._ego_camera.data.pos_w
            origins = getattr(self.scene, 'env_origins', None)
            if isinstance(origins, torch.Tensor):
                camera_pos = camera_pos - origins
            camera_quat_xyzw = self._ego_camera.data.quat_w_world[:, [1, 2, 3, 0]]
            return torch.cat([camera_pos.clone(), camera_quat_xyzw.clone()], dim=-1)
        sensor_pos_w, sensor_quat_wxyz = self._get_ego_sensor_pose_w()
        if sensor_pos_w is None or sensor_quat_wxyz is None:
            return None
        origins = getattr(self.scene, 'env_origins', None)
        if isinstance(origins, torch.Tensor):
            sensor_pos = sensor_pos_w - origins
        else:
            sensor_pos = sensor_pos_w
        sensor_quat_xyzw = sensor_quat_wxyz[:, [1, 2, 3, 0]]
        return torch.cat([sensor_pos, sensor_quat_xyzw], dim=-1)

    def get_ego_camera_depth(self):
        if self._ego_camera is not None:
            cfg = self.simulator_config.scene.ego_pointcloud
            return self._ego_camera.data.output[cfg.camera_depth_annotator].squeeze(-1).clone()
        depth, _ = self._compute_ego_camera_depth_and_labels()
        return depth

    def get_ego_camera_depth_noised(self):
        if self._ego_camera is None:
            return None
        cfg = self.simulator_config.scene.ego_pointcloud
        channel = f'{cfg.camera_depth_annotator}_noised'
        depth = self._ego_camera.data.output.get(channel)
        return depth.squeeze(-1).clone() if depth is not None else None

    def get_ego_camera_depth_and_segmentation_labels(self):
        if self._ego_camera is not None:
            depth = self.get_ego_camera_depth()
            labels = self._ego_camera.semantic_labels.view_as(depth).clone()
            return depth, labels
        return self._compute_ego_camera_depth_and_labels()

    def _compute_ego_camera_depth_and_labels(self):
        if self._ego_camera_intersector is None or self._ego_camera_ray_dirs_sensor is None:
            return None, None
        cfg = self.simulator_config.scene.ego_pointcloud
        if getattr(self, '_sim_step_counter', 0) == 0:
            depth = torch.zeros(
                self.num_envs,
                int(cfg.camera_height),
                int(cfg.camera_width),
                device=self.device,
                dtype=torch.float32,
            )
            labels = torch.zeros_like(depth, dtype=torch.long)
            return depth, labels
        sensor_pos_w, sensor_quat_w = self._get_ego_sensor_pose_w()
        if sensor_pos_w is None or sensor_quat_w is None or not hasattr(self, '_object'):
            return None, None
        object_state = self._object.data.root_state_w
        object_pos_w = object_state[:, :3]
        object_quat_w = object_state[:, 3:7]
        object_quat_inv = math_utils.quat_inv(object_quat_w)

        depths = []
        labels = []
        ray_dirs_sensor = self._ego_camera_ray_dirs_sensor
        use_image_plane_depth = cfg.camera_depth_annotator == 'distance_to_image_plane'
        for env_id in range(self.num_envs):
            ray_dirs_w = math_utils.quat_apply(
                sensor_quat_w[env_id].unsqueeze(0).expand(ray_dirs_sensor.shape[0], -1), ray_dirs_sensor
            )
            ray_origins_w = sensor_pos_w[env_id].unsqueeze(0).expand_as(ray_dirs_w)
            ray_dirs_w_np = ray_dirs_w.detach().cpu().numpy()
            ray_origins_w_np = ray_origins_w.detach().cpu().numpy()
            object_quat_inv_env = object_quat_inv[env_id].unsqueeze(0).expand(ray_dirs_sensor.shape[0], -1)
            ray_origins_obj = math_utils.quat_apply(
                object_quat_inv_env, ray_origins_w - object_pos_w[env_id]
            )
            ray_dirs_obj = math_utils.quat_apply(object_quat_inv_env, ray_dirs_w)

            ray_origins_np = ray_origins_obj.detach().cpu().numpy()
            ray_dirs_np = ray_dirs_obj.detach().cpu().numpy()
            locations, index_ray, _ = self._ego_camera_intersector.intersects_location(
                ray_origins_np,
                ray_dirs_np,
                multiple_hits=False,
            )
            depth = np.zeros(ray_dirs_np.shape[0], dtype=np.float32)
            label = np.zeros(ray_dirs_np.shape[0], dtype=np.int64)
            if len(index_ray) > 0:
                ray_distance = np.linalg.norm(locations - ray_origins_np[index_ray], axis=-1).astype(np.float32)
                hit_depth = ray_distance * ray_dirs_sensor[index_ray, 0].detach().cpu().numpy() if use_image_plane_depth else ray_distance
                valid = (ray_distance <= float(cfg.max_distance)) & (hit_depth > 0.0)
                depth[index_ray[valid]] = hit_depth[valid]
                label[index_ray[valid]] = 3

            if cfg.include_terrain:
                denom = ray_dirs_w_np[:, 2]
                terrain_distance = -ray_origins_w_np[:, 2] / np.where(np.abs(denom) > 1e-6, denom, np.nan)
                terrain_valid = np.isfinite(terrain_distance) & (denom < -1e-6) & (terrain_distance > 0.0) & (terrain_distance <= float(cfg.max_distance))
                terrain_depth = terrain_distance * ray_dirs_sensor[:, 0].detach().cpu().numpy() if use_image_plane_depth else terrain_distance
                terrain_valid &= terrain_depth > 0.0
                closer = terrain_valid & ((depth <= 0.0) | (terrain_depth < depth))
                depth[closer] = terrain_depth[closer].astype(np.float32)
                label[closer] = 1
            depths.append(depth.reshape(int(cfg.camera_height), int(cfg.camera_width)))
            labels.append(label.reshape(int(cfg.camera_height), int(cfg.camera_width)))
        return (
            torch.tensor(np.stack(depths, axis=0), device=self.device, dtype=torch.float32),
            torch.tensor(np.stack(labels, axis=0), device=self.device, dtype=torch.long),
        )

    def get_ego_camera_mask(self):
        depth = self.get_ego_camera_depth()
        if depth is None:
            return None
        return torch.isfinite(depth) & (depth > 0.0)

    def get_ego_camera_segmentation_labels(self):
        if self._ego_camera is not None:
            depth = self.get_ego_camera_depth()
            if depth is None:
                return None
            return self._ego_camera.semantic_labels.view_as(depth).clone()
        _, labels = self._compute_ego_camera_depth_and_labels()
        if labels is None:
            return None
        return labels

    def _get_object_pointcloud_world(self):
        if self._ego_pointcloud_local_points is None or not hasattr(self, '_object'):
            return None
        root_state = self._object.data.root_state_w
        obj_pos_w = root_state[:, :3]
        obj_quat_w = root_state[:, 3:7]
        points = self._ego_pointcloud_local_points.unsqueeze(0).expand(obj_pos_w.shape[0], -1, -1)
        quat = obj_quat_w.unsqueeze(1).expand(-1, points.shape[1], -1).reshape(-1, 4)
        points_w = math_utils.quat_apply(quat, points.reshape(-1, 3)).view_as(points)
        return points_w + obj_pos_w.unsqueeze(1)

    def get_ego_pointcloud_world(self):
        hits = self._get_object_pointcloud_world()
        if hits is None:
            return None
        mask = self.get_ego_pointcloud_mask()
        hits[~mask] = 0.0
        return hits

    def get_ego_pointcloud_mask(self):
        hits = self._get_object_pointcloud_world()
        if hits is None:
            return None
        sensor_pos_w, _ = self._get_ego_sensor_pose_w()
        if sensor_pos_w is None:
            return None
        max_dist = float(self._ego_pointcloud_max_distance)
        return torch.linalg.norm(hits - sensor_pos_w.unsqueeze(1), dim=-1) <= max_dist

    def get_ego_sensor_pos_w(self):
        sensor_pos_w, _ = self._get_ego_sensor_pose_w()
        return sensor_pos_w

    def get_ego_sensor_quat_w(self):
        _, sensor_quat_wxyz = self._get_ego_sensor_pose_w()
        if sensor_quat_wxyz is None:
            return None
        return sensor_quat_wxyz[:, [1, 2, 3, 0]]

    def get_ego_pointcloud_sensor(self):
        if self._ego_pointcloud_local_points is None:
            return None
        hits_w = self.get_ego_pointcloud_world()
        pos_w, quat_w = self._get_ego_sensor_pose_w()
        if pos_w is None or quat_w is None:
            return None
        rel = hits_w - pos_w.unsqueeze(1)
        quat_inv = math_utils.quat_inv(quat_w)
        quat_inv = quat_inv.unsqueeze(1).expand(-1, rel.shape[1], -1).reshape(-1, 4)
        rel_flat = rel.reshape(-1, 3)
        pts_sensor = math_utils.quat_apply(quat_inv, rel_flat).view_as(rel)
        mask = self.get_ego_pointcloud_mask()
        pts_sensor[~mask] = 0.0
        return pts_sensor
