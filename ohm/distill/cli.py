from __future__ import annotations

import argparse
import json

from ohm.distill.dataset import DistillDataset
from ohm.distill.schema import DistillEpisode
from ohm.distill.visualize import visualize_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect OHM distillation data")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("episode")
    dataset = sub.add_parser("dataset")
    dataset.add_argument("root")
    dataset.add_argument("--horizon", type=int, default=16)
    visualize = sub.add_parser("visualize")
    visualize.add_argument("episode")
    args = parser.parse_args()
    if args.command == "inspect":
        episode = DistillEpisode.load(args.episode)
        print(json.dumps({
            "length": episode.action.shape[0],
            "observation_dim": episode.observation.shape[1],
            "condition_dim": episode.condition.shape[1],
            "action_dim": episode.action.shape[1],
            "metadata": episode.metadata,
        }, indent=2))
    elif args.command == "dataset":
        value = DistillDataset(args.root, args.horizon)
        print(json.dumps({"windows": len(value), "contract": value.contract}, indent=2))
    else:
        visualize_episode(args.episode)


if __name__ == "__main__":
    main()
