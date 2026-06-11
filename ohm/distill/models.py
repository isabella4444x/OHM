"""Small DP3-style encoders suitable for humanoid motion conditioning."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    class DP3ConditionEncoder(nn.Module):
        """Shared MLP + max pooling over a future reference-motion window."""

        def __init__(self, condition_dim: int, output_dim: int = 256):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(condition_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 256),
                nn.ReLU(),
            )
            self.projection = nn.Linear(256, output_dim)

        def forward(self, condition: "torch.Tensor") -> "torch.Tensor":
            features = self.encoder(condition)
            return self.projection(features.max(dim=-2).values)


    class HumanoidDistillPolicy(nn.Module):
        """Behavior-cloning student conditioned on a DP3-encoded motion window."""

        def __init__(
            self,
            observation_dim: int,
            condition_dim: int,
            action_dim: int,
            condition_feature_dim: int = 256,
        ):
            super().__init__()
            self.condition_encoder = DP3ConditionEncoder(condition_dim, condition_feature_dim)
            self.policy = nn.Sequential(
                nn.Linear(observation_dim + condition_feature_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, action_dim),
            )

        def forward(self, observation: "torch.Tensor", condition: "torch.Tensor") -> "torch.Tensor":
            condition_feature = self.condition_encoder(condition)
            return self.policy(torch.cat([observation, condition_feature], dim=-1))

        def distillation_loss(
            self,
            observation: "torch.Tensor",
            condition: "torch.Tensor",
            expert_action: "torch.Tensor",
        ) -> "torch.Tensor":
            if expert_action.ndim == observation.ndim + 1:
                expert_action = expert_action[:, 0]
            return nn.functional.mse_loss(self(observation, condition), expert_action)
else:
    class DP3ConditionEncoder:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("DP3ConditionEncoder requires PyTorch")


    class HumanoidDistillPolicy(DP3ConditionEncoder):
        pass
