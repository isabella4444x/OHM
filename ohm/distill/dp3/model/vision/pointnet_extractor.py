"""Observation and condition encoders using point cloud backbones.

This module provides ObsEncoder and CondEncoder that combine:
- Point cloud encoding (DP3 simple, PointNet2, etc.)
- State/proprioception encoding (MLP)
"""

import logging
from typing import Dict, List, Tuple, Type

import torch
import torch.nn as nn

from .pointcloud_encoders import create_pointcloud_encoder
from .depth_encoder import DepthImageEncoder

logger = logging.getLogger(__name__)


def create_mlp(
    input_dim: int,
    output_dim: int,
    net_arch: List[int],
    activation_fn: Type[nn.Module] = nn.ReLU,
    squash_output: bool = False,
) -> List[nn.Module]:
    """Create a multi-layer perceptron.
    
    Args:
        input_dim: Dimension of input vector
        output_dim: Dimension of output vector
        net_arch: List of hidden layer sizes
        activation_fn: Activation function class
        squash_output: Whether to apply Tanh at the end
    
    Returns:
        List of modules forming the MLP
    """
    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []

    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())

    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules


def random_downsample(points: torch.Tensor, num_points: int) -> torch.Tensor:
    """Randomly downsample point cloud to num_points.
    
    Args:
        points: [B, N, C]
        num_points: target number of points
        
    Returns:
        [B, num_points, C]
    """
    B, N, C = points.shape
    if N <= num_points:
        return points
    
    # Generate random indices for each batch
    # Note: Using same indices for all batches for efficiency if needed, 
    # but per-batch is better for diversity.
    indices = torch.stack([torch.randperm(N, device=points.device)[:num_points] for _ in range(B)])
    # indices: [B, num_points]
    
    # Gather points
    # Reshape indices for gather: [B, num_points, 1] -> [B, num_points, C]
    indices = indices.unsqueeze(-1).expand(-1, -1, C)
    downsampled_points = torch.gather(points, dim=1, index=indices)
    
    return downsampled_points


class ObsEncoder(nn.Module):
    """Encoder for observation: proprio + observation_pointcloud + synthetic_robot_pointcloud."""
    
    def __init__(
        self,
        obs_space: Dict,
        out_channel: int = 256,
        state_mlp_size: Tuple[int, ...] = (64, 64),
        state_mlp_activation_fn: Type[nn.Module] = nn.ReLU,
        pointcloud_encoder_cfg: Dict = None,
        encoder_type: str = "dp3",
        shared_encoder: nn.Module = None,
        shared_mask_dim: int = 0,
        use_pointcloud_source_mask: bool = True,
        use_synthetic_robot_pointcloud: bool = True,
        use_observation_pointcloud: bool = True,
        use_depth: bool = False,
        depth_encoder_cfg: Dict = None,
    ):
        """Initialize observation encoder.
        
        Args:
            obs_space: Dictionary of observation shapes
            out_channel: Output dimension for point cloud encoder
            state_mlp_size: Hidden sizes for state MLP
            state_mlp_activation_fn: Activation function for state MLP
            pointcloud_encoder_cfg: Config dict for point cloud encoder
            encoder_type: Type of encoder ("dp3", "pointnet2", etc.)
            shared_encoder: If provided, use this shared encoder
            shared_mask_dim: Mask dimension when using shared encoder
            use_pointcloud_source_mask: Whether to append one-hot source mask channels
                to point clouds (e.g. obs vs robot)
        """
        super().__init__()
        self.proprio_shape = obs_space["proprio"]
        self.sequence_onehot_shape = obs_space.get("sequence_onehot", (0,))
        self.sequence_onehot_dim = int(self.sequence_onehot_shape[0]) if len(self.sequence_onehot_shape) > 0 else 0
        self.use_observation_pointcloud = bool(use_observation_pointcloud)
        self.obs_pc_shape = obs_space.get("observation_pointcloud")
        if self.use_observation_pointcloud and self.obs_pc_shape is None:
            raise KeyError(
                "use_observation_pointcloud=True requires "
                "shape_meta.obs.observation_pointcloud"
            )
        self.use_robot_pc = (
            self.use_observation_pointcloud
            and use_synthetic_robot_pointcloud
            and "synthetic_robot_pointcloud" in obs_space
        )
        self.use_depth = bool(use_depth)
        self.obs_pc_mask_idx = -1
        self.robot_pc_mask_idx = -1
        
        cfg = dict(pointcloud_encoder_cfg) if pointcloud_encoder_cfg else {}
        self.num_points = cfg.get("num_points", -1)
        
        logger.info(f"[ObsEncoder] proprio shape: {self.proprio_shape}")
        logger.info(f"[ObsEncoder] use_observation_pointcloud: {self.use_observation_pointcloud}")
        logger.info(f"[ObsEncoder] obs_pc shape: {self.obs_pc_shape}")
        logger.info(f"[ObsEncoder] use_robot_pc: {self.use_robot_pc}")
        logger.info(f"[ObsEncoder] encoder_type: {encoder_type}")
        logger.info(f"[ObsEncoder] num_points: {self.num_points}")
        logger.info(f"[ObsEncoder] use_pointcloud_source_mask: {use_pointcloud_source_mask}")
        logger.info(f"[ObsEncoder] sequence_onehot_dim: {self.sequence_onehot_dim}")
        logger.info(f"[ObsEncoder] use_depth: {self.use_depth}")
        
        # Observation PC is optional; condition_pointcloud remains active in
        # CondEncoder for depth-only observation ablations.
        if not self.use_observation_pointcloud:
            self.pc_encoder = None
            self.mask_dim = 0
        elif shared_encoder is not None:
            self.pc_encoder = shared_encoder
            self.mask_dim = shared_mask_dim if use_pointcloud_source_mask else 0
            self.obs_pc_mask_idx = 0
            self.robot_pc_mask_idx = 1
        else:
            # Independent mode
            if self.use_robot_pc and use_pointcloud_source_mask:
                self.mask_dim = 2
                self.obs_pc_mask_idx = 0
                self.robot_pc_mask_idx = 1
            else:
                self.mask_dim = 0
            
            cfg = dict(pointcloud_encoder_cfg) if pointcloud_encoder_cfg else {}
            cfg["in_channels"] = 3 + self.mask_dim
            cfg["out_channels"] = out_channel
            self.pc_encoder = create_pointcloud_encoder(encoder_type=encoder_type, **cfg)
        
        logger.info(f"[ObsEncoder] mask_dim: {self.mask_dim}")
        
        # State MLP
        net_arch = list(state_mlp_size[:-1]) if len(state_mlp_size) > 1 else []
        state_out_dim = state_mlp_size[-1] if state_mlp_size else 64
        self.state_output_dim = state_out_dim
        state_input_dim = self.proprio_shape[0] + self.sequence_onehot_dim
        self.state_mlp = nn.Sequential(*create_mlp(
            state_input_dim, state_out_dim, net_arch, state_mlp_activation_fn
        ))

        depth_out_dim = 0
        if self.use_depth:
            if "depth_image" not in obs_space:
                raise KeyError("use_depth=True requires shape_meta.obs.depth_image")
            depth_shape = tuple(int(v) for v in obs_space["depth_image"])
            if len(depth_shape) == 2:
                depth_in_channels = 1
                image_shape = depth_shape
            elif len(depth_shape) == 3:
                depth_in_channels = depth_shape[0]
                image_shape = depth_shape[1:]
            else:
                raise ValueError(
                    "depth_image shape must be [H,W] or [C,H,W], "
                    f"got {depth_shape}"
                )
            depth_cfg = dict(depth_encoder_cfg) if depth_encoder_cfg else {}
            depth_cfg.setdefault("in_channels", depth_in_channels)
            depth_cfg.setdefault("image_shape", image_shape)
            self.depth_encoder = DepthImageEncoder(**depth_cfg)
            depth_out_dim = self.depth_encoder.out_channels
        else:
            self.depth_encoder = None
        
        self.n_output_channels = (
            (out_channel if self.use_observation_pointcloud else 0)
            + state_out_dim
            + depth_out_dim
        )
        logger.info(f"[ObsEncoder] output dim: {self.n_output_channels}")
    
    def encode_pointcloud(self, obs: Dict) -> torch.Tensor | None:
        """Encode merged observation/robot PC, or return None if PC is disabled."""
        if self.use_observation_pointcloud:
            obs_pc = obs["observation_pointcloud"]  # [B, N, 3]
            B, N, _ = obs_pc.shape

            if self.mask_dim > 0:
                obs_mask = torch.zeros(
                    B, N, self.mask_dim, device=obs_pc.device, dtype=obs_pc.dtype
                )
                obs_mask[:, :, self.obs_pc_mask_idx] = 1.0
                points = torch.cat([obs_pc, obs_mask], dim=-1)
            else:
                points = obs_pc

            if self.use_robot_pc and "synthetic_robot_pointcloud" in obs:
                robot_pc = obs["synthetic_robot_pointcloud"]  # [B, M, 3]
                if self.mask_dim > 0:
                    M = robot_pc.shape[1]
                    robot_mask = torch.zeros(
                        B,
                        M,
                        self.mask_dim,
                        device=robot_pc.device,
                        dtype=robot_pc.dtype,
                    )
                    robot_mask[:, :, self.robot_pc_mask_idx] = 1.0
                    robot_with_mask = torch.cat([robot_pc, robot_mask], dim=-1)
                    points = torch.cat([points, robot_with_mask], dim=1)
                else:
                    points = torch.cat([points, robot_pc], dim=1)

            if self.num_points > 0:
                points = random_downsample(points, self.num_points)
            return self.pc_encoder(points)
        return None

    def encode_proprio(self, obs: Dict) -> torch.Tensor:
        state_input = obs["proprio"]
        if self.sequence_onehot_dim > 0:
            if "sequence_onehot" in obs:
                sequence_onehot = obs["sequence_onehot"]
            else:
                sequence_onehot = torch.zeros(
                    state_input.shape[0],
                    self.sequence_onehot_dim,
                    device=state_input.device,
                    dtype=state_input.dtype,
                )
            state_input = torch.cat([state_input, sequence_onehot], dim=-1)
        return self.state_mlp(state_input)

    def forward(self, obs: Dict) -> torch.Tensor:
        # Preserve the legacy [PC, state, depth] feature ordering.
        pc_features = self.encode_pointcloud(obs)
        features = [] if pc_features is None else [pc_features]
        features.append(self.encode_proprio(obs))
        if self.depth_encoder is not None:
            if "depth_image" not in obs:
                raise KeyError("use_depth=True but observation has no depth_image")
            features.append(self.depth_encoder(obs["depth_image"]))
        return torch.cat(features, dim=-1)
    
    def output_shape(self) -> int:
        return self.n_output_channels


class CondEncoder(nn.Module):
    """Encoder for condition: motion_condition + condition_pointcloud."""
    
    def __init__(
        self,
        cond_space: Dict,
        out_channel: int = 256,
        state_mlp_size: Tuple[int, ...] = (64, 64),
        state_mlp_activation_fn: Type[nn.Module] = nn.ReLU,
        pointcloud_encoder_cfg: Dict = None,
        encoder_type: str = "dp3",
        shared_encoder: nn.Module = None,
        shared_mask_dim: int = 0,
        cond_pc_mask_idx: int = -1,
        use_pointcloud_source_mask: bool = True,
        mask_vis_cond: bool = False,
    ):
        """Initialize condition encoder.
        
        Args:
            cond_space: Dictionary of condition shapes
            out_channel: Output dimension for point cloud encoder
            state_mlp_size: Hidden sizes for state MLP
            state_mlp_activation_fn: Activation function for state MLP
            pointcloud_encoder_cfg: Config dict for point cloud encoder
            encoder_type: Type of encoder ("dp3", "pointnet2", etc.)
            shared_encoder: If provided, use this shared encoder
            shared_mask_dim: Mask dimension when using shared encoder
            cond_pc_mask_idx: Mask index for condition point cloud
            use_pointcloud_source_mask: Whether to append one-hot source mask channels
                when sharing point cloud encoder
        """
        super().__init__()
        self.hand_cond_shape = cond_space["motion_condition"]
        self.mask_vis_cond = bool(mask_vis_cond)
        self.cond_pc_shape = cond_space.get("condition_pointcloud")
        
        cfg = dict(pointcloud_encoder_cfg) if pointcloud_encoder_cfg else {}
        self.num_points = cfg.get("num_points", -1)
        
        logger.info(f"[CondEncoder] motion_condition shape: {self.hand_cond_shape}")
        logger.info(f"[CondEncoder] cond_pc shape: {self.cond_pc_shape}")
        logger.info(f"[CondEncoder] encoder_type: {encoder_type}")
        logger.info(f"[CondEncoder] num_points: {self.num_points}")
        logger.info(f"[CondEncoder] use_pointcloud_source_mask: {use_pointcloud_source_mask}")
        
        # Point cloud encoder
        if self.mask_vis_cond:
            self.pc_encoder = None
            self.mask_dim = 0
            self.cond_pc_mask_idx = -1
        elif shared_encoder is not None:
            self.pc_encoder = shared_encoder
            self.mask_dim = shared_mask_dim if use_pointcloud_source_mask else 0
            self.cond_pc_mask_idx = cond_pc_mask_idx if use_pointcloud_source_mask else -1
        else:
            self.mask_dim = 0
            self.cond_pc_mask_idx = -1
            
            cfg = dict(pointcloud_encoder_cfg) if pointcloud_encoder_cfg else {}
            cfg["in_channels"] = 3
            cfg["out_channels"] = out_channel
            self.pc_encoder = create_pointcloud_encoder(encoder_type=encoder_type, **cfg)
        
        logger.info(f"[CondEncoder] mask_dim: {self.mask_dim}")
        
        # State MLP for motion_condition
        net_arch = list(state_mlp_size[:-1]) if len(state_mlp_size) > 1 else []
        state_out_dim = state_mlp_size[-1] if state_mlp_size else 64
        self.state_mlp = nn.Sequential(*create_mlp(
            self.hand_cond_shape[0], state_out_dim, net_arch, state_mlp_activation_fn
        ))
        
        self.n_output_channels = (0 if self.mask_vis_cond else out_channel) + state_out_dim
        logger.info(f"[CondEncoder] output dim: {self.n_output_channels}")
    
    def forward(self, cond: Dict) -> torch.Tensor:
        """Forward pass.
        
        Args:
            cond: Dict with keys "motion_condition", "condition_pointcloud"
        
        Returns:
            Feature tensor [B, n_output_channels]
        """
        if self.mask_vis_cond:
            return self.state_mlp(cond["motion_condition"])
        cond_pc = cond["condition_pointcloud"]  # [B, K, 3]
        B, K, _ = cond_pc.shape
        
        if self.mask_dim > 0:
            cond_mask = torch.zeros(B, K, self.mask_dim, device=cond_pc.device, dtype=cond_pc.dtype)
            cond_mask[:, :, self.cond_pc_mask_idx] = 1.0
            points = torch.cat([cond_pc, cond_mask], dim=-1)
        else:
            points = cond_pc
        
        if self.num_points > 0:
            points = random_downsample(points, self.num_points)
        
        pc_feat = self.pc_encoder(points)
        state_feat = self.state_mlp(cond["motion_condition"])
        return torch.cat([pc_feat, state_feat], dim=-1)
    
    def output_shape(self) -> int:
        return self.n_output_channels


def create_obs_cond_encoders(
    obs_space: Dict,
    cond_space: Dict,
    out_channel: int = 256,
    state_mlp_size: Tuple[int, ...] = (64, 64),
    state_mlp_activation_fn: Type[nn.Module] = nn.ReLU,
    pointcloud_encoder_cfg: Dict = None,
    obs_pointcloud_encoder_cfg: Dict = None,
    cond_pointcloud_encoder_cfg: Dict = None,
    encoder_type: str = "dp3",
    share_encoder: bool = False,
    use_pointcloud_source_mask: bool = True,
    use_synthetic_robot_pointcloud: bool = True,
    use_observation_pointcloud: bool = True,
    use_depth: bool = False,
    depth_encoder_cfg: Dict = None,
    mask_vis_cond: bool = False,
) -> Tuple[ObsEncoder, CondEncoder]:
    """Factory function to create ObsEncoder and CondEncoder.
    
    Args:
        obs_space: Dictionary of observation shapes
        cond_space: Dictionary of condition shapes
        out_channel: Output dimension for point cloud encoder
        state_mlp_size: Hidden sizes for state MLPs
        state_mlp_activation_fn: Activation function for state MLPs
        pointcloud_encoder_cfg: Config dict for point cloud encoder (used for both if separate configs not provided)
        obs_pointcloud_encoder_cfg: Config dict specifically for obs encoder (overrides pointcloud_encoder_cfg for obs)
        cond_pointcloud_encoder_cfg: Config dict specifically for cond encoder (overrides pointcloud_encoder_cfg for cond)
        encoder_type: Type of encoder ("dp3", "pointnet2", etc.)
        share_encoder: Whether to share point cloud encoder between obs and cond (ignored if separate configs provided)
        use_pointcloud_source_mask: Whether to append one-hot source mask channels
            to distinguish point cloud sources
    
    Returns:
        Tuple of (ObsEncoder, CondEncoder)
    
    Mask layout:
        - Independent mode (share_encoder=False):
          - ObsEncoder: [obs_pc, robot_pc] if use_robot_pc else no mask
          - CondEncoder: no mask
        - Shared mode (share_encoder=True):
          - With robot_pc: [obs_pc, robot_pc, cond_pc] (mask_dim=3)
          - Without robot_pc: [obs_pc, cond_pc] (mask_dim=2)
    """
    use_observation_pointcloud = bool(use_observation_pointcloud)
    use_robot_pc = (
        use_observation_pointcloud
        and use_synthetic_robot_pointcloud
        and "synthetic_robot_pointcloud" in obs_space
    )
    if not use_observation_pointcloud and share_encoder:
        logger.info(
            "[create_obs_cond_encoders] observation PC disabled; "
            "using an independent condition PC encoder"
        )
        share_encoder = False
    
    # Determine if we should use separate configs
    use_separate_configs = (obs_pointcloud_encoder_cfg is not None) or (cond_pointcloud_encoder_cfg is not None)
    
    if use_separate_configs and share_encoder:
        logger.warning(
            "Separate obs/cond encoder configs provided but share_encoder=True. "
            "Ignoring share_encoder and using separate configs."
        )
        share_encoder = False
    
    # Use separate configs if provided, otherwise fall back to shared config
    obs_cfg = obs_pointcloud_encoder_cfg if obs_pointcloud_encoder_cfg is not None else pointcloud_encoder_cfg
    cond_cfg = cond_pointcloud_encoder_cfg if cond_pointcloud_encoder_cfg is not None else pointcloud_encoder_cfg
    
    shared_pn = None
    shared_mask_dim = 0
    cond_pc_mask_idx = -1
    
    if share_encoder:
        if use_pointcloud_source_mask:
            shared_mask_dim = 3 if use_robot_pc else 2
            cond_pc_mask_idx = 2 if use_robot_pc else 1
        else:
            shared_mask_dim = 0
            cond_pc_mask_idx = -1
        
        cfg = dict(pointcloud_encoder_cfg) if pointcloud_encoder_cfg else {}
        cfg["in_channels"] = 3 + shared_mask_dim
        cfg["out_channels"] = out_channel
        shared_pn = create_pointcloud_encoder(encoder_type=encoder_type, **cfg)
        logger.info(
            "[create_obs_cond_encoders] Shared encoder: "
            f"type={encoder_type}, use_pointcloud_source_mask={use_pointcloud_source_mask}, mask_dim={shared_mask_dim}"
        )
    elif use_separate_configs:
        logger.info(f"[create_obs_cond_encoders] Using separate configs for obs and cond encoders")
    
    obs_encoder = ObsEncoder(
        obs_space=obs_space,
        out_channel=out_channel,
        state_mlp_size=state_mlp_size,
        state_mlp_activation_fn=state_mlp_activation_fn,
        pointcloud_encoder_cfg=obs_cfg,
        encoder_type=encoder_type,
        shared_encoder=shared_pn,
        shared_mask_dim=shared_mask_dim,
        use_pointcloud_source_mask=use_pointcloud_source_mask,
        use_synthetic_robot_pointcloud=use_synthetic_robot_pointcloud,
        use_observation_pointcloud=use_observation_pointcloud,
        use_depth=use_depth,
        depth_encoder_cfg=depth_encoder_cfg,
    )
    
    cond_encoder = CondEncoder(
        mask_vis_cond=mask_vis_cond,
        cond_space=cond_space,
        out_channel=out_channel,
        state_mlp_size=state_mlp_size,
        state_mlp_activation_fn=state_mlp_activation_fn,
        pointcloud_encoder_cfg=cond_cfg,
        encoder_type=encoder_type,
        shared_encoder=shared_pn,
        shared_mask_dim=shared_mask_dim,
        cond_pc_mask_idx=cond_pc_mask_idx,
        use_pointcloud_source_mask=use_pointcloud_source_mask,
    )
    
    return obs_encoder, cond_encoder
