from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import ClassVar, Literal

import omni.physics.tensors.impl.api as physx
import torch
from isaacsim.core.prims import XFormPrim
from isaaclab.sensors.camera import CameraData
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.utils import configclass
import isaaclab.utils.math as math_utils

from .grouped_ray_caster import GroupedRayCaster, GroupedRayCasterCfg, raycast_mesh_grouped


@configclass
class GroupedRayCasterCameraCfg(GroupedRayCasterCfg):
    class_type: type = None

    @configclass
    class OffsetCfg:
        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        convention: Literal["opengl", "ros", "world"] = "ros"

    offset: OffsetCfg = OffsetCfg()
    data_types: list[str] = ["distance_to_image_plane"]
    depth_clipping_behavior: Literal["max", "zero", "none"] = "none"
    pattern_cfg: PinholeCameraPatternCfg = MISSING

    def __post_init__(self):
        self.attach_yaw_only = False


class GroupedRayCasterCamera(GroupedRayCaster):
    cfg: GroupedRayCasterCameraCfg

    UNSUPPORTED_TYPES: ClassVar[set[str]] = {
        "rgb",
        "instance_id_segmentation",
        "instance_id_segmentation_fast",
        "instance_segmentation",
        "instance_segmentation_fast",
        "semantic_segmentation",
        "skeleton_data",
        "motion_vectors",
        "bounding_box_2d_tight",
        "bounding_box_2d_tight_fast",
        "bounding_box_2d_loose",
        "bounding_box_2d_loose_fast",
        "bounding_box_3d",
        "bounding_box_3d_fast",
    }

    def __init__(self, cfg: GroupedRayCasterCameraCfg):
        self._check_supported_data_types(cfg)
        GroupedRayCasterCameraCfg.class_type = GroupedRayCasterCamera
        super().__init__(cfg)
        self._data = CameraData()

    @property
    def data(self) -> CameraData:
        self._update_outdated_buffers()
        return self._data

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.cfg.pattern_cfg.height, self.cfg.pattern_cfg.width

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        pos_w, quat_w = self._compute_camera_world_poses(env_ids)
        self._data.pos_w[env_ids] = pos_w
        self._data.quat_w_world[env_ids] = quat_w

    def _initialize_rays_impl(self):
        self._ALL_INDICES = torch.arange(self._view.count, device=self._device, dtype=torch.long)
        self._create_buffers()
        self._compute_intrinsic_matrices()
        self.ray_starts, self.ray_directions = self.cfg.pattern_cfg.func(
            self.cfg.pattern_cfg, self._data.intrinsic_matrices, self._device
        )
        self.num_rays = self.ray_directions.shape[1]
        self.ray_hits_w = torch.zeros(self._view.count, self.num_rays, 3, device=self._device)
        self.ray_hit_mesh_ids = torch.full(
            (self._view.count, self.num_rays), -1, dtype=torch.int32, device=self._device
        )
        self.semantic_labels = torch.zeros(
            (self._view.count, self.num_rays), dtype=torch.long, device=self._device
        )
        quat_w = math_utils.convert_camera_frame_orientation_convention(
            torch.tensor([self.cfg.offset.rot], device=self._device), origin=self.cfg.offset.convention, target="world"
        )
        self._offset_quat = quat_w.repeat(self._view.count, 1)
        self._offset_pos = torch.tensor(list(self.cfg.offset.pos), device=self._device).repeat(self._view.count, 1)
        self._create_ray_collision_groups()

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        self._update_mesh_transforms(env_ids)
        pos_w, quat_w = self._compute_camera_world_poses(env_ids)
        self._data.pos_w[env_ids] = pos_w
        self._data.quat_w_world[env_ids] = quat_w

        ray_starts_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
        ray_starts_w += pos_w.unsqueeze(1)
        ray_directions_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids])

        ray_hits_w, ray_hit_mesh_ids = raycast_mesh_grouped(
            mesh_prototypes=self.meshes,
            mesh_prototype_ids=self.mesh_prototype_ids_pyt,
            mesh_transforms=self.mesh_transforms_pyt,
            mesh_inv_transforms=self.mesh_inv_transforms_pyt,
            ray_group_ids=self._ray_collision_groups[env_ids],
            mesh_ids_for_group=self._mesh_ids_for_group,
            mesh_ids_slice_for_group=self._mesh_ids_slice_for_group,
            ray_starts=ray_starts_w,
            ray_directions=ray_directions_w,
            max_dist=self.cfg.max_distance,
            min_dist=self.cfg.min_distance,
            return_mesh_ids=True,
        )
        self.ray_hits_w[env_ids] = ray_hits_w
        self.ray_hit_mesh_ids[env_ids] = ray_hit_mesh_ids
        semantic_labels = torch.zeros_like(ray_hit_mesh_ids, dtype=torch.long)
        valid_hit = ray_hit_mesh_ids >= 0
        semantic_labels[valid_hit] = self.mesh_semantic_labels_pyt[ray_hit_mesh_ids[valid_hit].long()]
        self.semantic_labels[env_ids] = semantic_labels
        miss_mask = torch.all(ray_hits_w == self.cfg.max_distance, dim=-1)
        ray_depth = torch.linalg.norm(ray_hits_w - ray_starts_w, dim=-1)
        ray_depth[miss_mask] = float("inf")

        if "distance_to_camera" in self.cfg.data_types:
            distance_to_camera = ray_depth.clone()
            self._clip_depth_(distance_to_camera)
            self._data.output["distance_to_camera"][env_ids] = distance_to_camera.view(-1, *self.image_shape, 1)

        if "distance_to_image_plane" in self.cfg.data_types:
            hit_vec_sensor = math_utils.quat_apply(
                math_utils.quat_inv(quat_w).repeat(1, self.num_rays), ray_hits_w - ray_starts_w
            )
            distance_to_image_plane = hit_vec_sensor[:, :, 0]
            distance_to_image_plane[miss_mask] = float("nan")
            self._clip_depth_(distance_to_image_plane)
            self._data.output["distance_to_image_plane"][env_ids] = distance_to_image_plane.view(-1, *self.image_shape, 1)

    def _clip_depth_(self, depth: torch.Tensor) -> None:
        if self.cfg.depth_clipping_behavior == "max":
            depth[:] = torch.nan_to_num(depth, nan=self.cfg.max_distance, posinf=self.cfg.max_distance)
            depth.clamp_(max=self.cfg.max_distance)
        elif self.cfg.depth_clipping_behavior == "zero":
            invalid = ~torch.isfinite(depth) | (depth > self.cfg.max_distance)
            depth[invalid] = 0.0

    def _create_buffers(self):
        self.drift = torch.zeros(self._view.count, 3, device=self._device)
        self.ray_cast_drift = torch.zeros(self._view.count, 3, device=self._device)
        self._data.pos_w = torch.zeros((self._view.count, 3), device=self._device)
        self._data.quat_w_world = torch.zeros((self._view.count, 4), device=self._device)
        self._data.intrinsic_matrices = torch.zeros((self._view.count, 3, 3), device=self._device)
        self._data.intrinsic_matrices[:, 2, 2] = 1.0
        self._data.image_shape = self.image_shape
        self._data.output = {}
        self._data.info = [{name: None for name in self.cfg.data_types}] * self._view.count
        for name in self.cfg.data_types:
            if name not in {"distance_to_image_plane", "distance_to_camera"}:
                raise ValueError(f"Unsupported ray-caster camera data type: {name}")
            self._data.output[name] = torch.zeros((self._view.count, *self.image_shape, 1), device=self._device)

    def _compute_intrinsic_matrices(self):
        pattern_cfg = self.cfg.pattern_cfg
        if pattern_cfg.vertical_aperture is None:
            pattern_cfg.vertical_aperture = pattern_cfg.horizontal_aperture * pattern_cfg.height / pattern_cfg.width
        f_x = pattern_cfg.width * pattern_cfg.focal_length / pattern_cfg.horizontal_aperture
        f_y = pattern_cfg.height * pattern_cfg.focal_length / pattern_cfg.vertical_aperture
        c_x = pattern_cfg.horizontal_aperture_offset * f_x + pattern_cfg.width / 2
        c_y = pattern_cfg.vertical_aperture_offset * f_y + pattern_cfg.height / 2
        self._data.intrinsic_matrices[:, 0, 0] = f_x
        self._data.intrinsic_matrices[:, 0, 2] = c_x
        self._data.intrinsic_matrices[:, 1, 1] = f_y
        self._data.intrinsic_matrices[:, 1, 2] = c_y

    def _compute_view_world_poses(self, env_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self._view, XFormPrim):
            pos_w, quat_w = self._view.get_world_poses(env_ids)
        elif isinstance(self._view, physx.ArticulationView):
            pos_w, quat_w = self._view.get_root_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = math_utils.convert_quat(quat_w, to="wxyz")
        elif isinstance(self._view, physx.RigidBodyView):
            pos_w, quat_w = self._view.get_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = math_utils.convert_quat(quat_w, to="wxyz")
        else:
            raise RuntimeError(f"Unsupported view type: {type(self._view)}")
        return pos_w.clone(), quat_w.clone()

    def _compute_camera_world_poses(self, env_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        pos_w, quat_w = self._compute_view_world_poses(env_ids)
        pos_w += math_utils.quat_apply(quat_w, self._offset_pos[env_ids])
        quat_w = math_utils.quat_mul(quat_w, self._offset_quat[env_ids])
        return pos_w, quat_w

    def _check_supported_data_types(self, cfg: GroupedRayCasterCameraCfg):
        unsupported = set(cfg.data_types) & self.UNSUPPORTED_TYPES
        if unsupported:
            raise ValueError(f"GroupedRayCasterCamera does not support data types: {unsupported}")
