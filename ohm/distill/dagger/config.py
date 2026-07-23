"""Configuration for the first OHM DAgger implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DAggerConfig:
    """Algorithm settings independent of the OHM experiment/environment config."""

    num_epochs: int = 20
    steps_per_epoch: int = 5_000
    max_sim_steps_per_epoch: int | None = None

    # Standard DAgger defaults: visit mixture-policy states but always retain
    # expert labels. Execution mixing is controlled by these probabilities.
    expert_prob_start: float = 1.0
    expert_prob_end: float = 0.1
    expert_prob_decay: float = 0.9
    require_expert_labels: bool = True

    # Alternative episode-level mixing: student prefix followed by a permanent
    # expert suffix. OHM has no object_motion_start_step equivalent, so the
    # takeover time is bounded by the remaining reference-motion length.
    use_student_prefix_expert_takeover: bool = False
    takeover_max_prefix_steps: int | None = None
    takeover_expert_margin_steps: int = 20

    buffer_capacity: int = 200_000
    bc_prefill_steps: int = 10_000
    min_buffer_size_before_training: int = 1_000
    min_episode_len_to_save: int = 20
    batch_size: int = 32
    update_batches_ratio: float = 1.0
    student_lr: float | None = 8.0e-5

    checkpoint_every_epochs: int = 1
    seed: int = 42

    def validate(self) -> None:
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        if self.max_sim_steps_per_epoch is not None and self.max_sim_steps_per_epoch <= 0:
            raise ValueError("max_sim_steps_per_epoch must be positive when set")
        for name in ("expert_prob_start", "expert_prob_end"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not 0.0 < self.expert_prob_decay <= 1.0:
            raise ValueError("expert_prob_decay must be in (0, 1]")
        if self.takeover_max_prefix_steps is not None and self.takeover_max_prefix_steps < 0:
            raise ValueError("takeover_max_prefix_steps must be non-negative")
        if self.takeover_expert_margin_steps < 0:
            raise ValueError("takeover_expert_margin_steps must be non-negative")
        for name in (
            "buffer_capacity",
            "batch_size",
            "checkpoint_every_epochs",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "bc_prefill_steps",
            "min_buffer_size_before_training",
            "min_episode_len_to_save",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.update_batches_ratio <= 0:
            raise ValueError("update_batches_ratio must be positive")

    def expert_probability(self, epoch: int) -> float:
        return max(
            float(self.expert_prob_end),
            float(self.expert_prob_start) * float(self.expert_prob_decay) ** int(epoch),
        )

    def needs_expert_execution(self, epoch: int) -> bool:
        return self.use_student_prefix_expert_takeover or self.expert_probability(epoch) > 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
