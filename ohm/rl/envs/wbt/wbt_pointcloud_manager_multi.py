"""Point-cloud WBT environment with fixed multi-sequence references."""

from __future__ import annotations

from ohm.rl.envs.wbt.wbt_manager_multi import WholeBodyTrackingManagerMulti
from ohm.rl.envs.wbt.wbt_pointcloud_manager import WholeBodyTrackingPointCloudManager


class WholeBodyTrackingPointCloudManagerMulti(
    WholeBodyTrackingPointCloudManager,
    WholeBodyTrackingManagerMulti,
):
    """Combine the ray-caster camera with per-environment multi references.

    The cooperative MRO is intentional: the point-cloud manager installs the
    PC-capable Isaac Sim scene first, then its ``super().__init__`` resolves to
    :class:`WholeBodyTrackingManagerMulti`, which installs ``MultiMotionCommand``
    before constructing the regular WBT environment.
    """


__all__ = ["WholeBodyTrackingPointCloudManagerMulti"]
