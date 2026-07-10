"""Simple MLP-based point cloud encoder implementations.

These are simplified encoders using shared MLPs and global max pooling,
originally used in DP3. NOT the original PointNet with T-Net transformations.
"""

import logging
from typing import List

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class DP3SimplePointCloudEncoder(nn.Module):
    """Simple point cloud encoder using shared MLP + global max pooling.
    
    This is the original DP3 encoder, NOT the PointNet paper implementation.
    Architecture: Shared MLP -> Global Max Pooling -> Projection
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 256,
        use_layernorm: bool = False,
        final_norm: str = "none",
        use_projection: bool = True,
        hidden_channels: List[int] = None,
        **kwargs
    ):
        """Initialize DP3 simple point cloud encoder.
        
        Args:
            in_channels: Number of input channels (3 for xyz, 3+mask_dim for masked input)
            out_channels: Output feature dimension
            use_layernorm: Whether to use LayerNorm in MLP
            final_norm: Final normalization type ("none" or "layernorm")
            use_projection: Whether to use final projection layer
            hidden_channels: Hidden layer sizes (default: [64, 128, 256])
        """
        super().__init__()
        
        if hidden_channels is None:
            hidden_channels = [64, 128, 256]
        
        logger.info(f"[DP3SimplePointCloudEncoder] in_channels: {in_channels}, out_channels: {out_channels}")
        logger.info(f"[DP3SimplePointCloudEncoder] hidden_channels: {hidden_channels}")
        logger.info(f"[DP3SimplePointCloudEncoder] use_layernorm: {use_layernorm}, final_norm: {final_norm}")
        
        # Build MLP layers
        layers = []
        last_ch = in_channels
        for ch in hidden_channels:
            layers.append(nn.Linear(last_ch, ch))
            if use_layernorm:
                layers.append(nn.LayerNorm(ch))
            else:
                layers.append(nn.Identity())
            layers.append(nn.ReLU())
            last_ch = ch
        
        self.mlp = nn.Sequential(*layers)
        
        # Final projection
        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(
                nn.Linear(hidden_channels[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == "none":
            self.final_projection = nn.Linear(hidden_channels[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")

        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            logger.info("[DP3SimplePointCloudEncoder] not using projection")
         
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input point cloud [B, N, C]
        
        Returns:
            Global feature [B, out_channels]
        """
        x = self.mlp(x)
        x = torch.max(x, 1)[0]  # Global max pooling
        x = self.final_projection(x)
        return x


class DP3SimplePointCloudEncoderLarge(nn.Module):
    """Larger DP3 simple point cloud encoder for XYZRGB or higher-dimensional input.
    
    Same architecture as DP3SimplePointCloudEncoder but with more capacity.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 256,
        use_layernorm: bool = False,
        final_norm: str = "none",
        use_projection: bool = True,
        hidden_channels: List[int] = None,
        **kwargs
    ):
        """Initialize larger DP3 simple point cloud encoder.
        
        Args:
            in_channels: Number of input channels (typically 6 for xyzrgb)
            out_channels: Output feature dimension
            use_layernorm: Whether to use LayerNorm in MLP
            final_norm: Final normalization type ("none" or "layernorm")
            use_projection: Whether to use final projection layer
            hidden_channels: Hidden layer sizes (default: [64, 128, 256, 512])
        """
        super().__init__()
        
        if hidden_channels is None:
            hidden_channels = [64, 128, 256, 512]
        
        logger.info(f"[DP3SimplePointCloudEncoderLarge] in_channels: {in_channels}, out_channels: {out_channels}")
        logger.info(f"[DP3SimplePointCloudEncoderLarge] hidden_channels: {hidden_channels}")
        logger.info(f"[DP3SimplePointCloudEncoderLarge] use_layernorm: {use_layernorm}, final_norm: {final_norm}")
        
        # Build MLP layers (no ReLU after last hidden layer for this variant)
        layers = []
        last_ch = in_channels
        for i, ch in enumerate(hidden_channels):
            layers.append(nn.Linear(last_ch, ch))
            if i < len(hidden_channels) - 1:  # No norm/relu after last hidden
                if use_layernorm:
                    layers.append(nn.LayerNorm(ch))
                else:
                    layers.append(nn.Identity())
                layers.append(nn.ReLU())
            last_ch = ch
        
        self.mlp = nn.Sequential(*layers)
       
        if final_norm == "layernorm":
            self.final_projection = nn.Sequential(
                nn.Linear(hidden_channels[-1], out_channels),
                nn.LayerNorm(out_channels)
            )
        elif final_norm == "none":
            self.final_projection = nn.Linear(hidden_channels[-1], out_channels)
        else:
            raise NotImplementedError(f"final_norm: {final_norm}")
         
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input point cloud [B, N, C]
        
        Returns:
            Global feature [B, out_channels]
        """
        x = self.mlp(x)
        x = torch.max(x, 1)[0]  # Global max pooling
        x = self.final_projection(x)
        return x
