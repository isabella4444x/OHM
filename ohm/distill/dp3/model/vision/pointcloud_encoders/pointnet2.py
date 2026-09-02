"""PointNet++ (PointNet2) encoder implementations.

Hierarchical point cloud learning with Set Abstraction layers.
Uses pytorch3d's GPU-accelerated FPS for efficient downsampling.
Supports both custom PointNetSetAbstraction and CUDA-accelerated PointnetSAModule.
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import sample_and_group, sample_and_group_all

try:
    from pointnet2_ops.pointnet2_modules import PointnetSAModule
    HAS_POINTNET2_OPS = True
except ImportError:
    HAS_POINTNET2_OPS = False
    PointnetSAModule = None

logger = logging.getLogger(__name__)


class PointNetSetAbstraction(nn.Module):
    """Set Abstraction layer for PointNet++.
    
    Performs: Sampling -> Grouping -> PointNet (shared MLP + max pooling)
    """
    
    def __init__(
        self,
        npoint: Optional[int],
        nsample: int,
        in_channel: int,
        mlp: List[int],
        use_bn: bool = True,
        use_gn: bool = False,
        gn_groups: int = 32,
        group_all: bool = False,
        sampling_method: str = "fps"
    ):
        """Initialize Set Abstraction layer.
        
        Args:
            npoint: Number of centroids to sample (None for global aggregation)
            nsample: Number of neighbors per centroid
            in_channel: Input feature dimension (excluding xyz which is always concatenated)
            mlp: List of output channels for shared MLP
            use_bn: Whether to use BatchNorm
            use_gn: Whether to use GroupNorm (overrides use_bn if True)
            gn_groups: Number of groups for GroupNorm
            group_all: If True, group all points (global aggregation)
            sampling_method: "fps" or "random"
        """
        super().__init__()
        self.npoint = npoint
        self.nsample = nsample
        self.group_all = group_all
        self.sampling_method = sampling_method
        
        # Build shared MLP (implemented as Conv2d for efficiency)
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        
        # Input includes xyz (3) + features (in_channel)
        last_channel = in_channel + 3
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            if use_gn:
                if out_channel % gn_groups != 0:
                    raise ValueError(
                        f"GroupNorm groups ({gn_groups}) must divide channels ({out_channel})."
                    )
                self.mlp_bns.append(nn.GroupNorm(gn_groups, out_channel))
            elif use_bn:
                self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            else:
                self.mlp_bns.append(nn.Identity())
            last_channel = out_channel
    
    def forward(
        self, 
        xyz: torch.Tensor, 
        points: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            xyz: Point positions [B, N, 3]
            points: Point features [B, N, D] or None
        
        Returns:
            new_xyz: Sampled positions [B, S, 3]
            new_points: Aggregated features [B, S, D']
        """
        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(
                self.npoint, self.nsample, xyz, points, self.sampling_method
            )
        
        # new_points: [B, npoint, nsample, C+D] -> [B, C+D, nsample, npoint]
        new_points = new_points.permute(0, 3, 2, 1)
        
        # Apply shared MLP
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            new_points = F.relu(bn(conv(new_points)))
        
        # Max pooling over neighbors: [B, D', nsample, npoint] -> [B, D', npoint]
        new_points = torch.max(new_points, 2)[0]
        
        # Transpose back: [B, D', npoint] -> [B, npoint, D']
        new_points = new_points.permute(0, 2, 1)
        
        return new_xyz, new_points


class PointNet2Encoder(nn.Module):
    """PointNet++ encoder for global feature extraction.
    
    Architecture: Multiple Set Abstraction layers -> Global aggregation -> Projection
    
    Default config for 4096 input points:
        npoints = [1024, 256, 64]
        nsamples = [32, 32, 32]
        sa_mlps = [[64, 64, 128], [128, 128, 256], [256, 256, 512]]
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        use_layernorm: bool = False,
        final_norm: str = "none",
        use_bn: bool = True,
        use_gn: bool = False,
        gn_groups: int = 32,
        sampling_method: str = "fps",
        npoints: Tuple[int, ...] = (1024, 256, 64),
        nsamples: Tuple[int, ...] = (32, 32, 32),
        sa_mlps: Tuple[Tuple[int, ...], ...] = ((64, 64, 128), (128, 128, 256), (256, 256, 512)),
        global_mlp: Tuple[int, ...] = (256, 512, 512),
        **kwargs
    ):
        """Initialize PointNet2 encoder.
        
        Args:
            in_channels: Input channels (3 for xyz, 3+mask_dim for masked input)
            out_channels: Output feature dimension
            use_layernorm: Unused, kept for interface compatibility
            final_norm: Final normalization ("none" or "layernorm")
            use_bn: Whether to use BatchNorm in SA layers
            use_gn: Whether to use GroupNorm in SA layers (overrides use_bn if True)
            gn_groups: Number of groups for GroupNorm
            sampling_method: "fps" (farthest point sampling) or "random"
            npoints: Number of centroids for each SA layer
            nsamples: Number of neighbors for each SA layer
            sa_mlps: MLP channels for each SA layer
            global_mlp: MLP channels for global aggregation
        """
        super().__init__()
        
        logger.info(f"[PointNet2Encoder] in_channels: {in_channels}, out_channels: {out_channels}")
        logger.info(f"[PointNet2Encoder] sampling_method: {sampling_method}")
        logger.info(f"[PointNet2Encoder] npoints: {npoints}, nsamples: {nsamples}")
        logger.info(f"[PointNet2Encoder] sa_mlps: {sa_mlps}, global_mlp: {global_mlp}")
        
        assert len(npoints) == len(nsamples) == len(sa_mlps), \
            "npoints, nsamples, and sa_mlps must have the same length"
        
        self.in_channels = in_channels
        self.sampling_method = sampling_method
        
        # Extra feature channels (excluding xyz)
        extra_feat_dim = in_channels - 3
        
        # Build Set Abstraction layers
        self.sa_layers = nn.ModuleList()
        last_channel = extra_feat_dim
        
        for i, (np, ns, mlp) in enumerate(zip(npoints, nsamples, sa_mlps)):
            self.sa_layers.append(
                PointNetSetAbstraction(
                    npoint=np,
                    nsample=ns,
                    in_channel=last_channel,
                    mlp=list(mlp),
                    use_bn=use_bn,
                    use_gn=use_gn,
                    gn_groups=gn_groups,
                    group_all=False,
                    sampling_method=sampling_method
                )
            )
            last_channel = mlp[-1]
        
        # Global aggregation layer (group_all=True)
        self.sa_global = PointNetSetAbstraction(
            npoint=None,
            nsample=None,
            in_channel=last_channel,
            mlp=list(global_mlp),
            use_bn=use_bn,
            use_gn=use_gn,
            gn_groups=gn_groups,
            group_all=True,
            sampling_method=sampling_method
        )
        
        # Final projection
        global_feat_dim = global_mlp[-1]
        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(
                nn.Linear(global_feat_dim, out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == "none":
            self.final_projection = nn.Linear(global_feat_dim, out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input point cloud [B, N, C] where C >= 3, first 3 dims are xyz
        
        Returns:
            Global feature [B, out_channels]
        """
        # Split xyz and features
        xyz = x[:, :, :3]  # [B, N, 3]
        points = x[:, :, 3:] if x.shape[-1] > 3 else None  # [B, N, D] or None
        
        # Apply Set Abstraction layers
        for sa in self.sa_layers:
            xyz, points = sa(xyz, points)
        
        # Global aggregation
        _, global_feat = self.sa_global(xyz, points)  # [B, 1, D']
        global_feat = global_feat.squeeze(1)  # [B, D']
        
        # Final projection
        return self.final_projection(global_feat)


class PointNet2DenseEncoder(nn.Module):
    """PointNet++ encoder outputting dense (per-point) features.
    
    Useful for tasks requiring spatial structure preservation.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 384,
        use_bn: bool = True,
        use_gn: bool = False,
        gn_groups: int = 32,
        sampling_method: str = "fps",
        npoints: Tuple[int, ...] = (1024, 256),
        nsamples: Tuple[int, ...] = (32, 64),
        sa_mlps: Tuple[Tuple[int, ...], ...] = ((64, 64, 128), (128, 128, 384)),
        **kwargs
    ):
        """Initialize PointNet2 dense encoder.
        
        Args:
            in_channels: Input channels
            out_channels: Output feature dimension per point
            use_bn: Whether to use BatchNorm
            use_gn: Whether to use GroupNorm (overrides use_bn if True)
            gn_groups: Number of groups for GroupNorm
            sampling_method: "fps" or "random"
            npoints: Number of centroids for each SA layer
            nsamples: Number of neighbors for each SA layer
            sa_mlps: MLP channels for each SA layer
        """
        super().__init__()
        
        logger.info(f"[PointNet2DenseEncoder] in_channels: {in_channels}, out_channels: {out_channels}")
        logger.info(f"[PointNet2DenseEncoder] npoints: {npoints}, nsamples: {nsamples}")
        
        self.in_channels = in_channels
        extra_feat_dim = in_channels - 3
        
        self.sa_layers = nn.ModuleList()
        last_channel = extra_feat_dim
        
        for np, ns, mlp in zip(npoints, nsamples, sa_mlps):
            self.sa_layers.append(
                PointNetSetAbstraction(
                    npoint=np,
                    nsample=ns,
                    in_channel=last_channel,
                    mlp=list(mlp),
                    use_bn=use_bn,
                    use_gn=use_gn,
                    gn_groups=gn_groups,
                    group_all=False,
                    sampling_method=sampling_method
                )
            )
            last_channel = mlp[-1]
        
        # Ensure final output matches out_channels
        if last_channel != out_channels:
            self.output_proj = nn.Linear(last_channel, out_channels)
        else:
            self.output_proj = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            x: Input point cloud [B, N, C]
        
        Returns:
            xyz: Sampled point positions [B, S, 3]
            features: Per-point features [B, S, out_channels]
        """
        xyz = x[:, :, :3]
        points = x[:, :, 3:] if x.shape[-1] > 3 else None
        
        for sa in self.sa_layers:
            xyz, points = sa(xyz, points)
        
        features = self.output_proj(points)
        return xyz, features


class PointNet2TokenEncoder(nn.Module):
    """Point cloud encoder that outputs tokens for transformer input.
    
    Supports two modes:
    - dense: Use PointNetSetAbstraction to downsample point cloud into K tokens
    - global: Use simple MLP + global max pooling (similar to DP3 encoder) for single token
    
    For dense mode, each token is the concatenation of [xyz, features].
    For global mode, returns single global feature vector via max pooling.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        tokenize_mode: str = "dense",
        use_bn: bool = True,
        use_gn: bool = False,
        gn_groups: int = 32,
        sampling_method: str = "fps",
        # Dense mode params (PointNetSetAbstraction)
        dense_npoints: Tuple[int, ...] = (512, 128),
        dense_nsamples: Tuple[int, ...] = (32, 64),
        dense_sa_mlps: Tuple[Tuple[int, ...], ...] = ((64, 64, 128), (128, 128, 256)),
        include_xyz_in_token: bool = True,
        # Use CUDA-accelerated PointnetSAModule instead of custom PointNetSetAbstraction
        use_cuda_sa: bool = False,
        dense_radii: Optional[Tuple[float, ...]] = None,  # Required if use_cuda_sa=True
        # Global mode params (simple MLP + max pooling, like DP3 encoder)
        global_hidden_channels: Tuple[int, ...] = (64, 128, 256),
        global_use_layernorm: bool = False,
        **kwargs
    ):
        """Initialize point cloud token encoder.
        
        Args:
            in_channels: Input channels (3 for xyz, 3+mask for masked input)
            out_channels: Output token dimension
            tokenize_mode: "dense" for per-point tokens via SA, "global" for single token via MLP+maxpool
            use_bn: Whether to use BatchNorm (for dense mode)
            use_gn: Whether to use GroupNorm (overrides use_bn if True, only for custom SA)
            gn_groups: Number of groups for GroupNorm
            sampling_method: "fps" or "random" (for dense mode, ignored if use_cuda_sa=True)
            dense_npoints: Centroids for dense mode SA layers
            dense_nsamples: Neighbors for dense mode SA layers
            dense_sa_mlps: MLP channels for dense mode SA layers
            include_xyz_in_token: Whether to include xyz coordinates in dense tokens
            use_cuda_sa: If True, use CUDA-accelerated PointnetSAModule instead of custom PointNetSetAbstraction
            dense_radii: Radii for ball query (required if use_cuda_sa=True)
            global_hidden_channels: Hidden layer sizes for global mode MLP
            global_use_layernorm: Whether to use LayerNorm in global mode MLP
        """
        super().__init__()
        
        self.tokenize_mode = tokenize_mode
        self.include_xyz_in_token = include_xyz_in_token
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.use_cuda_sa = use_cuda_sa
        
        if use_cuda_sa and not HAS_POINTNET2_OPS:
            raise ImportError(
                "use_cuda_sa=True requires pointnet2_ops. "
                "Please install it or set use_cuda_sa=False."
            )
        
        logger.info(f"[PointNet2TokenEncoder] mode: {tokenize_mode}, in_channels: {in_channels}, out_channels: {out_channels}")
        logger.info(f"[PointNet2TokenEncoder] use_cuda_sa: {use_cuda_sa}")
        
        if tokenize_mode == "dense":
            self._init_dense_encoder(
                in_channels, out_channels, use_bn, sampling_method,
                dense_npoints, dense_nsamples, dense_sa_mlps, include_xyz_in_token,
                use_cuda_sa, dense_radii, use_gn, gn_groups
            )
            self.num_tokens = dense_npoints[-1]
        elif tokenize_mode == "global":
            self._init_global_encoder(
                in_channels, out_channels, global_hidden_channels, global_use_layernorm
            )
            self.num_tokens = 1
        else:
            raise ValueError(f"Unknown tokenize_mode: {tokenize_mode}. Supported: dense, global")
    
    def _init_dense_encoder(
        self,
        in_channels: int,
        out_channels: int,
        use_bn: bool,
        sampling_method: str,
        npoints: Tuple[int, ...],
        nsamples: Tuple[int, ...],
        sa_mlps: Tuple[Tuple[int, ...], ...],
        include_xyz: bool,
        use_cuda_sa: bool,
        radii: Optional[Tuple[float, ...]],
        use_gn: bool,
        gn_groups: int,
    ):
        """Initialize dense mode encoder using PointNetSetAbstraction or PointnetSAModule."""
        extra_feat_dim = in_channels - 3
        
        self.sa_layers = nn.ModuleList()
        last_channel = extra_feat_dim
        
        if use_cuda_sa:
            if use_gn:
                logger.warning(
                    "[PointNet2TokenEncoder] use_gn=True ignored when use_cuda_sa=True."
                )
            # Use CUDA-accelerated PointnetSAModule
            if radii is None:
                raise ValueError("dense_radii must be provided when use_cuda_sa=True")
            if len(radii) != len(npoints) != len(nsamples) != len(sa_mlps):
                raise ValueError("dense_radii, dense_npoints, dense_nsamples, dense_sa_mlps must have the same length")
            
            for np, radius, ns, mlp in zip(npoints, radii, nsamples, sa_mlps):
                mlp_spec = [last_channel] + list(mlp)
                self.sa_layers.append(
                    PointnetSAModule(
                        npoint=np,
                        radius=radius,
                        nsample=ns,
                        mlp=mlp_spec,
                        bn=use_bn,
                        use_xyz=True,  # Always use xyz in PointnetSAModule
                    )
                )
                last_channel = mlp[-1]
        else:
            # Use custom PointNetSetAbstraction
            for np, ns, mlp in zip(npoints, nsamples, sa_mlps):
                self.sa_layers.append(
                    PointNetSetAbstraction(
                        npoint=np,
                        nsample=ns,
                        in_channel=last_channel,
                        mlp=list(mlp),
                        use_bn=use_bn,
                        use_gn=use_gn,
                        gn_groups=gn_groups,
                        group_all=False,
                        sampling_method=sampling_method
                    )
                )
                last_channel = mlp[-1]
        
        # Project to output dimension
        # Token dim = feature_dim (+ 3 if include_xyz)
        feat_dim = last_channel + (3 if include_xyz else 0)
        self.output_proj = nn.Linear(feat_dim, out_channels)
        
        logger.info(f"[PointNet2TokenEncoder] dense: use_cuda_sa={use_cuda_sa}, npoints={npoints}, final_feat_dim={feat_dim}")
    
    def _init_global_encoder(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: Tuple[int, ...],
        use_layernorm: bool
    ):
        """Initialize global mode encoder using simple MLP + max pooling (like DP3 encoder)."""
        # Build shared MLP layers
        layers = []
        last_ch = in_channels
        for ch in hidden_channels:
            layers.append(nn.Linear(last_ch, ch))
            if use_layernorm:
                layers.append(nn.LayerNorm(ch))
            layers.append(nn.ReLU())
            last_ch = ch
        
        self.mlp = nn.Sequential(*layers)
        
        # Final projection
        self.output_proj = nn.Linear(hidden_channels[-1], out_channels)
        
        logger.info(f"[PointNet2TokenEncoder] global: hidden_channels={hidden_channels}, use_layernorm={use_layernorm}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input point cloud [B, N, C] where C >= 3
        
        Returns:
            For dense mode: tokens [B, num_tokens, out_channels]
            For global mode: tokens [B, 1, out_channels]
        """
        if self.tokenize_mode == "dense":
            return self._forward_dense(x)
        else:
            return self._forward_global(x)
    
    def _forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        """Dense mode forward: use PointNetSetAbstraction or PointnetSAModule."""
        xyz = x[:, :, :3]  # [B, N, 3]
        points = x[:, :, 3:] if x.shape[-1] > 3 else None  # [B, N, D] or None
        
        if self.use_cuda_sa:
            # PointnetSAModule expects features in [B, C, N] format
            feats = points.transpose(1, 2).contiguous() if points is not None else None  # [B, D, N] or None
            
            # Apply Set Abstraction layers
            for sa in self.sa_layers:
                xyz, feats = sa(xyz, feats)  # xyz: [B, npoint, 3], feats: [B, D', npoint]
            
            # Convert feats back to [B, npoint, D'] format
            if feats is not None:
                feats = feats.transpose(1, 2)  # [B, npoint, D']
            
            # Combine xyz and features for dense tokens
            if self.include_xyz_in_token:
                tokens = torch.cat([xyz, feats], dim=-1) if feats is not None else xyz  # [B, K, 3+feat_dim] or [B, K, 3]
            else:
                tokens = feats if feats is not None else xyz  # [B, K, feat_dim] or [B, K, 3]
        else:
            # Custom PointNetSetAbstraction uses [B, N, D] format
            # Apply Set Abstraction layers
            for sa in self.sa_layers:
                xyz, points = sa(xyz, points)
            
            # Combine xyz and features for dense tokens
            if self.include_xyz_in_token:
                tokens = torch.cat([xyz, points], dim=-1) if points is not None else xyz  # [B, K, 3+feat_dim] or [B, K, 3]
            else:
                tokens = points if points is not None else xyz  # [B, K, feat_dim] or [B, K, 3]
        
        tokens = self.output_proj(tokens)  # [B, K, out_channels]
        return tokens
    
    def _forward_global(self, x: torch.Tensor) -> torch.Tensor:
        """Global mode forward: simple MLP + max pooling."""
        # Apply shared MLP to each point
        feat = self.mlp(x)  # [B, N, hidden_channels[-1]]
        
        # Global max pooling
        global_feat = torch.max(feat, dim=1)[0]  # [B, hidden_channels[-1]]
        
        # Project to output dimension
        tokens = self.output_proj(global_feat)  # [B, out_channels]
        tokens = tokens.unsqueeze(1)  # [B, 1, out_channels]
        return tokens
    
    def output_shape(self) -> int:
        """Return output token dimension."""
        return self.out_channels
