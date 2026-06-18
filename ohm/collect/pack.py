"""Pack legacy per-episode NPZ rollouts into one data.tar."""

from __future__ import annotations

import argparse
from pathlib import Path

from ohm.collect.schema import RawRolloutEpisode, RolloutTarWriter


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack rollout NPZ files into data.tar")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    paths = sorted(Path(args.input).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No rollout NPZ files found in {args.input}")
    writer = RolloutTarWriter(args.output)
    for path in paths:
        writer.write(RawRolloutEpisode.load(path))
    tar_path = writer.close()
    print(f"Packed {len(paths)} trajectories into {tar_path}")


if __name__ == "__main__":
    main()
