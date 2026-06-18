"""Training loop for the replaceable offline behavior-cloning baseline."""

from __future__ import annotations

from pathlib import Path

from ohm.distill.dataset import DistillDataset
from ohm.distill.models import HumanoidDistillPolicy


def train_student(
    dataset: DistillDataset,
    output: str | Path,
    *,
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 3e-4,
    device: str = "cpu",
) -> Path:
    import torch
    from torch.utils.data import DataLoader

    if not dataset:
        raise ValueError("Cannot train on an empty distillation dataset")
    sample = dataset[0]
    model = HumanoidDistillPolicy(
        observation_dim=sample["observation"].shape[-1],
        condition_dim=sample["condition"].shape[-1],
        action_dim=sample["action"].shape[-1],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            observation = batch["observation"].to(device)
            condition = batch["condition"].to(device)
            action = batch["action"].to(device)
            loss = model.distillation_loss(observation, condition, action)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    return output
