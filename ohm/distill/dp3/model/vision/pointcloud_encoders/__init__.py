"""Point-cloud encoder factory used by OHM DP3 training."""

from torch import nn

from .dp3 import DP3SimplePointCloudEncoder, DP3SimplePointCloudEncoderLarge


def create_pointcloud_encoder(
    encoder_type: str,
    in_channels: int = 3,
    out_channels: int = 256,
    **kwargs,
) -> nn.Module:
    encoder_type = encoder_type.lower()
    if encoder_type == "dp3":
        return DP3SimplePointCloudEncoder(in_channels=in_channels, out_channels=out_channels, **kwargs)
    if encoder_type == "dp3_large":
        return DP3SimplePointCloudEncoderLarge(in_channels=in_channels, out_channels=out_channels, **kwargs)
    raise ValueError(f"OHM DP3 training supports encoder_type=dp3 or dp3_large, got {encoder_type!r}")
