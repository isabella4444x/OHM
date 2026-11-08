from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaacsim.core.utils.prims as prim_utils
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import omni.log
import trimesh
import omni.physics.tensors.impl.api as physx
import torch
import warp as wp
from isaacsim.core.prims import XFormPrim
from isaaclab.sensors.ray_caster import RayCaster, RayCasterCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass
from isaaclab.utils.warp import convert_to_warp_mesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics

wp.config.quiet = True
wp.init()


@wp.kernel(enable_backward=False)
def _raycast_mesh_kernel_grouped_transformed(
    mesh_prototype_ids: wp.array(dtype=wp.uint64),
    mesh_transforms: wp.array(dtype=wp.transform),
    mesh_inv_transforms: wp.array(dtype=wp.transform),
    ray_collision_groups: wp.array(dtype=wp.int32),
    mesh_ids_for_group: wp.array(dtype=wp.int32),
    mesh_ids_slice_for_group: wp.array(dtype=wp.int32),
    ray_starts: wp.array(dtype=wp.vec3),
    ray_directions: wp.array(dtype=wp.vec3),
    ray_hits: wp.array(dtype=wp.vec3),
    ray_hit_mesh_ids: wp.array(dtype=wp.int32),
    max_dist: float = 1.0e6,
    min_dist: float = 0.0,
):
    tid = wp.tid()
    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    n = wp.vec3()
    f = int(0)

    ray_distance_buf = float(max_dist)
    ray_collision_group = int(ray_collision_groups[tid])
    start = ray_starts[tid]
    direction = ray_directions[tid]

    for idx in range(mesh_ids_slice_for_group[ray_collision_group], mesh_ids_slice_for_group[ray_collision_group + 1]):
        mesh_idx = int(mesh_ids_for_group[idx])
        mesh_prototype = mesh_prototype_ids[mesh_idx]
        mesh_transform = mesh_transforms[mesh_idx]
        mesh_inv_transform = mesh_inv_transforms[mesh_idx]
        start_local = wp.transform_point(mesh_inv_transform, start)
        direction_local = wp.transform_vector(mesh_inv_transform, direction)
        hit_success = wp.mesh_query_ray(mesh_prototype, start_local, direction_local, ray_distance_buf, t, u, v, sign, n, f)
        if hit_success and t < ray_distance_buf and t > min_dist:
            ray_hits[tid] = start + direction * t
            ray_hit_mesh_ids[tid] = mesh_idx
            ray_distance_buf = t


def raycast_mesh_grouped(
    mesh_prototypes: dict[str, list[wp.Mesh]],
    mesh_prototype_ids: torch.Tensor,
    mesh_transforms: torch.Tensor,
    mesh_inv_transforms: torch.Tensor,
    ray_group_ids: torch.Tensor,
    mesh_ids_for_group: torch.Tensor,
    mesh_ids_slice_for_group: torch.Tensor,
    ray_starts: torch.Tensor,
    ray_directions: torch.Tensor,
    max_dist: float = 1.0e6,
    min_dist: float = 0.0,
    return_distance: bool = False,
    return_mesh_ids: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    shape = ray_starts.shape
    device = ray_starts.device
    meshes = next((m for m in mesh_prototypes.values() if m), None)
    if meshes is None:
        raise RuntimeError('No warp meshes available for grouped ray casting.')
    torch_device = wp.device_to_torch(meshes[0].device)

    ray_starts = ray_starts.to(torch_device).view(-1, 3).contiguous()
    ray_directions = ray_directions.to(torch_device).view(-1, 3).contiguous()
    ray_group_ids = ray_group_ids.to(torch_device).view(-1).contiguous()
    mesh_ids_for_group = mesh_ids_for_group.to(torch_device).contiguous()
    mesh_ids_slice_for_group = mesh_ids_slice_for_group.to(torch_device).view(-1).contiguous()
    mesh_prototype_ids = mesh_prototype_ids.to(torch_device).contiguous()
    mesh_transforms = mesh_transforms.to(torch_device).contiguous()
    mesh_inv_transforms = mesh_inv_transforms.to(torch_device).contiguous()
    num_rays = ray_starts.shape[0]
    ray_hits = torch.full((num_rays, 3), max_dist, device=torch_device).contiguous()
    ray_hit_mesh_ids = torch.full((num_rays,), -1, dtype=torch.int32, device=torch_device).contiguous()
    ray_distance = torch.full((num_rays,), float('inf'), device=torch_device).contiguous()

    if num_rays == 0:
        hits = ray_hits.to(device).view(shape)
        if return_distance and return_mesh_ids:
            return hits, ray_distance.to(device).view(shape[:-1]), ray_hit_mesh_ids.to(device).view(shape[:-1])
        if return_distance:
            return hits, ray_distance.to(device).view(shape[:-1])
        if return_mesh_ids:
            return hits, ray_hit_mesh_ids.to(device).view(shape[:-1])
        return hits

    max_group = int(ray_group_ids.max().item())
    min_group = int(ray_group_ids.min().item())
    if min_group < 0 or max_group + 1 >= mesh_ids_slice_for_group.numel():
        raise RuntimeError(
            'Invalid ray collision groups for grouped ray casting: '
            f'min={min_group}, max={max_group}, slice_count={mesh_ids_slice_for_group.numel()}'
        )
    if mesh_ids_for_group.numel() > 0:
        max_mesh_idx = int(mesh_ids_for_group.max().item())
        min_mesh_idx = int(mesh_ids_for_group.min().item())
        if min_mesh_idx < 0 or max_mesh_idx >= mesh_prototype_ids.numel():
            raise RuntimeError(
                'Invalid mesh ids for grouped ray casting: '
                f'min={min_mesh_idx}, max={max_mesh_idx}, mesh_count={mesh_prototype_ids.numel()}'
            )
    if mesh_transforms.shape != mesh_inv_transforms.shape or mesh_transforms.shape[-1] != 7:
        raise RuntimeError(
            'Grouped ray casting expects mesh transforms in px,py,pz,qx,qy,qz,qw format; '
            f'got transforms={tuple(mesh_transforms.shape)} inv={tuple(mesh_inv_transforms.shape)}'
        )

    wp.launch(
        kernel=_raycast_mesh_kernel_grouped_transformed,
        dim=num_rays,
        inputs=[
            wp.from_torch(mesh_prototype_ids, dtype=wp.uint64),
            wp.from_torch(mesh_transforms, dtype=wp.transform),
            wp.from_torch(mesh_inv_transforms, dtype=wp.transform),
            wp.from_torch(ray_group_ids, dtype=wp.int32),
            wp.from_torch(mesh_ids_for_group, dtype=wp.int32),
            wp.from_torch(mesh_ids_slice_for_group, dtype=wp.int32),
            wp.from_torch(ray_starts, dtype=wp.vec3),
            wp.from_torch(ray_directions, dtype=wp.vec3),
            wp.from_torch(ray_hits, dtype=wp.vec3),
            wp.from_torch(ray_hit_mesh_ids, dtype=wp.int32),
            max_dist,
            min_dist,
        ],
        device=meshes[0].device,
    )
    wp.synchronize()
    hits = ray_hits.to(device).view(shape)
    mesh_ids = ray_hit_mesh_ids.to(device).view(shape[:-1])
    if return_distance and return_mesh_ids:
        distances = torch.linalg.norm(hits - ray_starts.to(device).view(shape), dim=-1)
        distances[torch.all(hits == max_dist, dim=-1)] = float('inf')
        return hits, distances, mesh_ids
    if return_distance:
        distances = torch.linalg.norm(hits - ray_starts.to(device).view(shape), dim=-1)
        distances[torch.all(hits == max_dist, dim=-1)] = float('inf')
        return hits, distances
    if return_mesh_ids:
        return hits, mesh_ids
    return hits


@configclass
class GroupedRayCasterCfg(RayCasterCfg):
    class_type: type = None
    mesh_prim_paths: list[tuple[str, int | None]] = MISSING
    min_distance: float = 0.0
    aux_mesh_and_link_names: dict[str, str | None] = {}
    mesh_semantic_labels: dict[str, int] = {}


class GroupedRayCaster(RayCaster):
    cfg: GroupedRayCasterCfg

    def __init__(self, cfg: GroupedRayCasterCfg):
        GroupedRayCasterCfg.class_type = GroupedRayCaster
        super().__init__(cfg)
        self.meshes: dict[str, list[wp.Mesh]] = {}
        self.mesh_prototype_ids: list[int] = []
        self.mesh_collision_groups: list[int] = []
        self.mesh_semantic_labels: list[int] = []
        self.rigid_body_mesh_transform_segments: dict[str, slice] = {}
        self.rigid_body_views: dict[str, physx.RigidBodyView] = {}

    def _get_rigid_body_view(self, env_prim_path_expr: str, matched_leaf_names: list[str]) -> physx.RigidBodyView | None:
        parent_prim_paths = sim_utils.find_matching_prim_paths(env_prim_path_expr)
        if not parent_prim_paths:
            return None

        body_names = []
        for potential_body_name in matched_leaf_names:
            prim = prim_utils.get_prim_at_path(parent_prim_paths[0] + "/" + potential_body_name)
            if prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                body_names.append(prim.GetPath().pathString.rsplit("/", 1)[-1])

        if not body_names:
            parent_prim = prim_utils.get_prim_at_path(parent_prim_paths[0])
            if parent_prim.IsValid() and parent_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return self._physics_sim_view.create_rigid_body_view(env_prim_path_expr.replace(".*", "*"))

            for child in parent_prim.GetChildren():
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    body_names.append(child.GetPath().pathString.rsplit("/", 1)[-1])

        if body_names:
            body_names_regex = r"(" + "|".join(sorted(set(body_names))) + r")"
            body_names_regex = f"{env_prim_path_expr}/{body_names_regex}"
            body_names_glob = body_names_regex.replace(".*", "*")
            return self._physics_sim_view.create_rigid_body_view(body_names_glob)
        return None

    def _get_collision_groups_by_env_str(self, rigid_body_view: physx.RigidBodyView, env_name_pattern: str = r'/World/envs/env_\d+') -> list[int]:
        collision_groups = []
        for prim_path in rigid_body_view.prim_paths:
            match = re.search(env_name_pattern, prim_path)
            collision_groups.append(int(match.group(0).split('_')[-1]) if match else -1)
        return collision_groups

    def _get_merged_mesh_from_xform_prim(self, xform_prim_path: str):
        points, indices = [], []
        indices_offset = 0
        xform_leaf = xform_prim_path.split('/')[-1]
        aux_names = [None, xform_leaf, *self.cfg.aux_mesh_and_link_names.keys()]
        for prim_leaf_name in aux_names:
            if prim_leaf_name is None:
                mesh_prim_path = '/'.join([xform_prim_path, 'visuals'])
            else:
                mesh_prim_path = '/'.join([xform_prim_path, 'visuals', prim_leaf_name, 'mesh'])
            root_prim = prim_utils.get_prim_at_path(mesh_prim_path)
            if not root_prim.IsValid():
                continue
            for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
                if prim.GetTypeName() != 'Mesh':
                    continue
                mesh = UsdGeom.Mesh(prim)
                points_attr = mesh.GetPointsAttr()
                indices_attr = mesh.GetFaceVertexIndicesAttr()
                if not points_attr.IsDefined() or not indices_attr.IsDefined():
                    continue
                local_points = points_attr.Get()
                local_indices = indices_attr.Get()
                if local_points is None or local_indices is None:
                    continue
                local_points = np.asarray(local_points, dtype=np.float32)
                local_indices = np.asarray(local_indices, dtype=np.int32)
                if local_points.size == 0:
                    continue
                local_transform = Gf.Matrix4d(1.0)
                fixed_link_name = self.cfg.aux_mesh_and_link_names.get(prim_leaf_name, None)
                if fixed_link_name is not None:
                    fixed_link_prim = prim_utils.get_prim_at_path('/'.join([xform_prim_path, fixed_link_name]))
                    if fixed_link_prim.IsValid():
                        xformable = UsdGeom.Xformable(fixed_link_prim)
                        for op in xformable.GetOrderedXformOps():
                            local_transform = local_transform * op.GetOpTransform(Usd.TimeCode.Default())
                transformed_points = np.array([
                    local_transform.Transform(Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])))[:3]
                    for p in local_points
                ], dtype=np.float32)
                points.append(transformed_points)
                indices.append(local_indices + indices_offset)
                indices_offset += len(transformed_points)
        if not points:
            return None, None
        return np.concatenate(points, axis=0), np.concatenate(indices, axis=0)

    def _get_object_mesh_from_xform_prim(self, xform_prim_path: str):
        points, indices = [], []
        indices_offset = 0
        xform_leaf = xform_prim_path.split('/')[-1]
        aux_names = [None, xform_leaf, *self.cfg.aux_mesh_and_link_names.keys()]
        for prim_leaf_name in aux_names:
            if prim_leaf_name is None:
                mesh_prim_path = '/'.join([xform_prim_path, 'visuals'])
            else:
                mesh_prim_path = '/'.join([xform_prim_path, 'visuals', prim_leaf_name, 'mesh'])
            root_prim = prim_utils.get_prim_at_path(mesh_prim_path)
            if not root_prim.IsValid():
                continue
            for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
                if prim.GetTypeName() != 'Mesh':
                    continue
                mesh = UsdGeom.Mesh(prim)
                points_attr = mesh.GetPointsAttr()
                indices_attr = mesh.GetFaceVertexIndicesAttr()
                if not points_attr.IsDefined() or not indices_attr.IsDefined():
                    continue
                local_points = points_attr.Get()
                local_indices = indices_attr.Get()
                if local_points is None or local_indices is None:
                    continue
                local_points = np.asarray(local_points, dtype=np.float32)
                local_indices = np.asarray(local_indices, dtype=np.int32)
                if local_points.size == 0:
                    continue
                local_transform = Gf.Matrix4d(1.0)
                fixed_link_name = self.cfg.aux_mesh_and_link_names.get(prim_leaf_name, None)
                if fixed_link_name is not None:
                    fixed_link_prim = prim_utils.get_prim_at_path('/'.join([xform_prim_path, fixed_link_name]))
                    if fixed_link_prim.IsValid():
                        xformable = UsdGeom.Xformable(fixed_link_prim)
                        for op in xformable.GetOrderedXformOps():
                            local_transform = local_transform * op.GetOpTransform(Usd.TimeCode.Default())
                transformed_points = np.array([
                    local_transform.Transform(Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])))[:3] for p in local_points
                ], dtype=np.float32)
                points.append(transformed_points)
                indices.append(local_indices + indices_offset)
                indices_offset += len(transformed_points)
        if not points:
            return None, None
        return np.concatenate(points, axis=0), np.concatenate(indices, axis=0)

    def _initialize_direct_obj_mesh(self, mesh_directive: str) -> None:
        mesh_path, separator, scale_text = mesh_directive.removeprefix('@obj:').partition('|scale=')
        scale = np.ones(3, dtype=np.float32)
        if separator:
            scale = np.fromstring(scale_text, sep=',', dtype=np.float32)
            if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError(f'Invalid direct object mesh scale: {mesh_directive}')
        loaded = trimesh.load(mesh_path, force='mesh', process=False)
        if loaded.vertices.size == 0 or loaded.faces.size == 0:
            raise RuntimeError(f'No vertices/faces found in object mesh: {mesh_path}')
        points = np.asarray(loaded.vertices, dtype=np.float32) * scale
        indices = np.asarray(loaded.faces, dtype=np.int32).reshape(-1)
        wp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
        self.meshes[mesh_directive] = [wp_mesh]
        rigid_body_view = self._get_rigid_body_view('/World/envs/env_.*/Object', ['baseLink'])
        if rigid_body_view is None:
            rigid_body_view = self._get_rigid_body_view('/World/envs/env_.*/Object/baseLink', [])
        if rigid_body_view is None:
            self.mesh_prototype_ids.append(wp_mesh.id)
            self.mesh_collision_groups.append(-1)
            omni.log.warn(f'Loaded {mesh_path} as a static ray-cast mesh; Object rigid body was not found.')
            return
        self.mesh_prototype_ids.extend([wp_mesh.id] * rigid_body_view.count)
        self.rigid_body_mesh_transform_segments[mesh_directive] = slice(
            len(self.mesh_prototype_ids) - rigid_body_view.count, len(self.mesh_prototype_ids)
        )
        self.rigid_body_views[mesh_directive] = rigid_body_view
        self.mesh_collision_groups.extend(self._get_collision_groups_by_env_str(rigid_body_view))
        omni.log.info(
            'Loaded complete direct object ray-cast mesh: '
            f'{mesh_path}; scale={scale.tolist()}, vertices={len(loaded.vertices)}, faces={len(loaded.faces)}, '
            f'bounds={np.stack((points.min(axis=0), points.max(axis=0))).tolist()}, watertight={loaded.is_watertight}'
        )

    def _initialize_static_plane_mesh(self, mesh_directive: str) -> None:
        plane = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
        wp_mesh = convert_to_warp_mesh(plane.vertices, plane.faces, device=self.device)
        self.meshes[mesh_directive] = [wp_mesh]
        self.mesh_prototype_ids.append(wp_mesh.id)
        self.mesh_collision_groups.append(-1)

    def _initialize_warp_meshes(self):
        from isaaclab.terrains.trimesh.utils import make_plane
        for mesh_prim_path_regex, depth in self.cfg.mesh_prim_paths:
            mesh_start = len(self.mesh_prototype_ids)
            if mesh_prim_path_regex.startswith('@plane:'):
                self._initialize_static_plane_mesh(mesh_prim_path_regex)
                mesh_count = len(self.mesh_prototype_ids) - mesh_start
                self.mesh_semantic_labels.extend(
                    [int(self.cfg.mesh_semantic_labels.get(mesh_prim_path_regex, 0))] * mesh_count
                )
                continue
            if mesh_prim_path_regex.startswith('@obj:'):
                self._initialize_direct_obj_mesh(mesh_prim_path_regex)
                mesh_count = len(self.mesh_prototype_ids) - mesh_start
                self.mesh_semantic_labels.extend(
                    [int(self.cfg.mesh_semantic_labels.get(mesh_prim_path_regex, 0))] * mesh_count
                )
                continue
            env_prim_path_expr, leaf_pattern = mesh_prim_path_regex.rsplit('/', 1)
            matched_mesh_prim_paths = sim_utils.find_matching_prim_paths(env_prim_path_expr)
            assert len(matched_mesh_prim_paths) >= 1, f'No matching mesh prim paths found for {env_prim_path_expr}.'
            mesh_prims = sim_utils.get_all_matching_child_prims(
                matched_mesh_prim_paths[0],
                lambda prim: (
                    (prim.GetTypeName() in ('Plane', 'Mesh', 'Xform'))
                    and re.search('/'.join([matched_mesh_prim_paths[0], leaf_pattern]), prim.GetPath().pathString) is not None
                ),
                depth=depth,
            )
            wp_meshes = []
            wp_mesh_names = []
            wp_mesh_ids = []
            for mesh_prim in mesh_prims:
                mesh_name = mesh_prim.GetPath().pathString.rsplit('/', 1)[-1]
                if mesh_prim.GetTypeName() == 'Xform':
                    xform_prim_path = mesh_prim.GetPath().pathString
                    if '/Object' in xform_prim_path:
                        points, indices = self._get_object_mesh_from_xform_prim(xform_prim_path)
                    else:
                        points, indices = self._get_merged_mesh_from_xform_prim(xform_prim_path)
                    if points is None:
                        continue
                    wp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
                elif mesh_prim.GetTypeName() == 'Mesh':
                    mesh = UsdGeom.Mesh(mesh_prim)
                    points = np.asarray(mesh.GetPointsAttr().Get())
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                    wp_mesh = convert_to_warp_mesh(points, indices, device=self.device)
                elif mesh_prim.GetTypeName() == 'Plane':
                    mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
                    wp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
                else:
                    continue
                wp_mesh_names.append(mesh_name)
                wp_meshes.append(wp_mesh)
                wp_mesh_ids.append(wp_mesh.id)
            self.meshes[mesh_prim_path_regex] = wp_meshes
            rigid_body_view = self._get_rigid_body_view(env_prim_path_expr, wp_mesh_names)
            if not wp_mesh_ids:
                raise RuntimeError(
                    f'No usable mesh geometry found for ray-caster path {mesh_prim_path_regex}; '
                    f'matched prims={[prim.GetPath().pathString for prim in mesh_prims]}'
                )
            if rigid_body_view is None:
                self.mesh_prototype_ids.extend(wp_mesh_ids)
                self.mesh_collision_groups.extend([-1] * len(wp_mesh_ids))
            else:
                assert rigid_body_view.count % len(wp_mesh_ids) == 0
                self.mesh_prototype_ids.extend(wp_mesh_ids * (rigid_body_view.count // len(wp_mesh_ids)))
                self.rigid_body_mesh_transform_segments[mesh_prim_path_regex] = slice(
                    len(self.mesh_prototype_ids) - rigid_body_view.count, len(self.mesh_prototype_ids)
                )
                self.rigid_body_views[mesh_prim_path_regex] = rigid_body_view
                self.mesh_collision_groups.extend(self._get_collision_groups_by_env_str(rigid_body_view))
            mesh_count = len(self.mesh_prototype_ids) - mesh_start
            self.mesh_semantic_labels.extend(
                [int(self.cfg.mesh_semantic_labels.get(mesh_prim_path_regex, 0))] * mesh_count
            )
        if len(self.mesh_prototype_ids) == 0:
            raise RuntimeError(f'No meshes found for grouped ray caster: {self.cfg.mesh_prim_paths}')
        self.mesh_transforms_pyt = torch.zeros(len(self.mesh_prototype_ids), 7, dtype=torch.float32, device=self.device)
        self.mesh_transforms_pyt[:, -1] = 1.0
        self.mesh_inv_transforms_pyt = torch.zeros_like(self.mesh_transforms_pyt)
        self.mesh_inv_transforms_pyt[:, -1] = 1.0
        self.mesh_collision_groups_pyt = torch.tensor(self.mesh_collision_groups, dtype=torch.int32, device=self.device)
        self.mesh_prototype_ids_pyt = torch.tensor(self.mesh_prototype_ids, dtype=torch.int64, device=self.device)
        self.mesh_semantic_labels_pyt = torch.tensor(
            self.mesh_semantic_labels, dtype=torch.long, device=self.device
        )
        self.all_mesh_indices = torch.arange(len(self.mesh_prototype_ids), dtype=torch.int32, device=self.device)

    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        self._create_ray_collision_groups()

    def _create_ray_collision_groups(self):
        self._ray_collision_groups = torch.arange(self._view.count, dtype=torch.int32, device=self.device).unsqueeze(1).repeat(1, self.num_rays)
        unique_groups = torch.unique(self._ray_collision_groups)
        mesh_ids_for_group = []
        mesh_ids_slice_for_group = []
        for group_id in unique_groups:
            global_indices = torch.where(self.mesh_collision_groups_pyt == -1)[0]
            local_indices = torch.where(self.mesh_collision_groups_pyt == group_id)[0]
            ids = torch.cat([global_indices, local_indices]).tolist()
            mesh_ids_for_group.append(ids)
            mesh_ids_slice_for_group.append(len(ids))
        self._mesh_ids_for_group = torch.tensor(mesh_ids_for_group, dtype=torch.int32, device=self._device).view(-1)
        prefix = [0]
        running = 0
        for n in mesh_ids_slice_for_group:
            running += n
            prefix.append(running)
        self._mesh_ids_slice_for_group = torch.tensor(prefix, dtype=torch.int32, device=self._device)

    def _update_mesh_transforms(self, env_ids: torch.Tensor | None = None):
        if not self.meshes:
            return
        for mesh_prim_path_regex, rigid_body_view in self.rigid_body_views.items():
            segment = self.rigid_body_mesh_transform_segments[mesh_prim_path_regex]
            rigid_body_transforms = rigid_body_view.get_transforms().view(-1, 7)
            rigid_body_env_ids = self.mesh_collision_groups_pyt[segment]
            rigid_body_view_mask = None if env_ids is None else torch.isin(rigid_body_env_ids, env_ids)
            selected_transforms = rigid_body_transforms[rigid_body_view_mask]
            mesh_tf_indices = self.all_mesh_indices[segment][rigid_body_view_mask]
            self.mesh_transforms_pyt[mesh_tf_indices] = selected_transforms
            pos_inv, quat_wxyz_inv = math_utils.subtract_frame_transforms(
                selected_transforms[:, :3], math_utils.convert_quat(selected_transforms[:, 3:], to='wxyz')
            )
            quat_xyzw_inv = math_utils.convert_quat(quat_wxyz_inv, to='xyzw')
            self.mesh_inv_transforms_pyt[mesh_tf_indices, 3:] = quat_xyzw_inv
            self.mesh_inv_transforms_pyt[mesh_tf_indices, :3] = pos_inv

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        self._update_mesh_transforms(env_ids)
        if isinstance(self._view, XFormPrim):
            pos_w, quat_w = self._view.get_world_poses(env_ids)
        elif isinstance(self._view, physx.ArticulationView):
            pos_w, quat_w = self._view.get_root_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = math_utils.convert_quat(quat_w, to='wxyz')
        elif isinstance(self._view, physx.RigidBodyView):
            pos_w, quat_w = self._view.get_transforms()[env_ids].split([3, 4], dim=-1)
            quat_w = math_utils.convert_quat(quat_w, to='wxyz')
        else:
            raise RuntimeError(f'Unsupported view type for GroupedRayCaster: {type(self._view)}')
        pos_w = pos_w.clone()
        quat_w = quat_w.clone()
        pos_w += self.drift[env_ids]
        self._data.pos_w[env_ids] = pos_w
        self._data.quat_w[env_ids] = quat_w
        if self.cfg.attach_yaw_only:
            ray_starts_w = math_utils.quat_apply_yaw(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = self.ray_directions[env_ids]
        else:
            ray_starts_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids])
        self._data.ray_hits_w[env_ids] = raycast_mesh_grouped(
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
        )
