from __future__ import annotations

import argparse

from ohm.distill.dataset import DistillDataset
from ohm.distill.train import train_student


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the replaceable baseline on an explicitly processed data contract"
    )
    parser.add_argument("data")
    parser.add_argument("--output", default="checkpoints/student.pt")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    dataset = DistillDataset(args.data, args.horizon)
    print(train_student(
        dataset,
        args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    ))


if __name__ == "__main__":
    main()
