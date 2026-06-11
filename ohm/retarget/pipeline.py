"""Batch retargeting pipeline."""

from __future__ import annotations

from pathlib import Path

from ohm.retarget.dataset import HumanMotionDataset
from ohm.retarget.interfaces import Retargeter


def retarget_dataset(
    dataset: HumanMotionDataset,
    retargeter: Retargeter,
    output_dir: str | Path,
    *,
    fps: float,
) -> list[Path]:
    output_dir = Path(output_dir)
    outputs = []
    for sample in dataset:
        motion = retargeter.retarget(sample["joints"], fps)
        outputs.append(motion.save(output_dir / f"{sample['name']}.npz"))
    return outputs
