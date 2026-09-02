"""Point-cloud encoder factory used by OHM DP3 training.

Optional backbones are imported lazily so the default DP3 model remains usable
without CUDA extensions or transformer-specific third-party dependencies.
"""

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
    if encoder_type == "dgcnn":
        from .dgcnn import DGCNNPointCloudEncoder

        return DGCNNPointCloudEncoder(in_channels=in_channels, out_channels=out_channels, **kwargs)
    if encoder_type == "pointnet2":
        from .pointnet2 import PointNet2Encoder

        return PointNet2Encoder(in_channels=in_channels, out_channels=out_channels, **kwargs)
    if encoder_type == "pointnet2_ssg_cuda":
        try:
            from .pointnet2_ssg_cuda import PointNet2SSGCudaEncoder
        except ImportError as exc:
            raise ImportError(
                "encoder_type='pointnet2_ssg_cuda' requires pointnet2_ops. "
                "Build /root/Pointnet2_PyTorch/pointnet2_ops_lib in the active environment."
            ) from exc

        return PointNet2SSGCudaEncoder(in_channels=in_channels, out_channels=out_channels, **kwargs)
    raise ValueError(
        f"Unknown encoder_type={encoder_type!r}. Supported: dp3, dp3_large, dgcnn, "
        "pointnet2, pointnet2_ssg_cuda"
    )
