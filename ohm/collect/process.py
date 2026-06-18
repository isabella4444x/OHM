"""Convert rich raw expert rollouts into the compact distillation schema."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ohm.collect.schema import ProcessedDistillEpisode, RawRolloutEpisode, iter_rollout_tar


def _flatten_and_concat(
    raw: RawRolloutEpisode, fields: tuple[str, ...]
) -> tuple[np.ndarray, dict[str, list[int]]]:
    missing = [field for field in fields if field not in raw.channels]
    if missing:
        raise KeyError(f"Missing raw rollout fields: {missing}. Available: {sorted(raw.channels)}")
    arrays = [raw.channels[field].reshape(raw.channels[field].shape[0], -1) for field in fields]
    slices: dict[str, list[int]] = {}
    start = 0
    for field, array in zip(fields, arrays):
        end = start + array.shape[1]
        slices[field] = [start, end]
        start = end
    return np.concatenate(arrays, axis=1).astype(np.float32), slices


def process_episode(
    raw: RawRolloutEpisode,
    observation_fields: tuple[str, ...],
    condition_fields: tuple[str, ...],
    action_field: str = "action",
) -> ProcessedDistillEpisode:
    """Select raw channels for one explicitly configured student data contract."""
    observation, observation_slices = _flatten_and_concat(raw, observation_fields)
    condition, condition_slices = _flatten_and_concat(raw, condition_fields)
    action, action_slices = _flatten_and_concat(raw, (action_field,))
    episode = ProcessedDistillEpisode(
        observation=observation,
        condition=condition,
        action=action,
        metadata={
            **raw.metadata,
            "format": "ohm.distill_episode.v2",
            "observation_fields": list(observation_fields),
            "condition_fields": list(condition_fields),
            "action_field": action_field,
            "observation_slices": observation_slices,
            "condition_slices": condition_slices,
            "action_slices": action_slices,
        },
    )
    episode.validate()
    return episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw OHM expert rollouts for distillation")
    parser.add_argument(
        "--input", required=True, help="Directory containing raw episode_*.npz files"
    )
    parser.add_argument("--output", required=True, help="Output directory for processed episodes")
    parser.add_argument(
        "--observation-fields",
        nargs="+",
        required=True,
        help="Raw channels selected as student observations; decide this after collection",
    )
    parser.add_argument(
        "--condition-fields",
        nargs="+",
        required=True,
        help="Raw channels selected as student conditions; decide this after collection",
    )
    parser.add_argument("--action-field", default="action")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input)
    tar_path = input_path / "data.tar" if input_path.is_dir() else input_path
    episodes = list(iter_rollout_tar(tar_path))
    if not episodes:
        raise FileNotFoundError(f"No rollout episodes found in {tar_path}")
    for index, raw in enumerate(episodes):
        processed = process_episode(
            raw,
            tuple(args.observation_fields),
            tuple(args.condition_fields),
            args.action_field,
        )
        processed.save(output / f"trajectory_{index:06d}.npz")
    print(f"Processed {len(episodes)} episodes into {output}")


if __name__ == "__main__":
    main()
