"""Distillation of humanoid experts into a generalist policy."""

from ohm.distill.dataset import DistillDataset
from ohm.distill.schema import DistillEpisode

__all__ = ["DistillDataset", "DistillEpisode"]
