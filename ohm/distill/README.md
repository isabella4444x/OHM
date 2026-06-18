# Distill

This module combines motion-specific skills into one generalist humanoid
policy.

Planned components:

- teacher policy interfaces
- offline rollout datasets
- student policy architectures
- behavior cloning and policy distillation objectives
- cross-trajectory generalization evaluation

The raw collection format intentionally has no fixed student data contract.
Student observation and condition fields must be selected during processing,
after comparing deployable observations and approaches such as Human2Humanoid.

The current `DistillDataset` and `HumanoidDistillPolicy` are replaceable
baselines for validating an explicitly processed contract:

- `DistillDataset` samples selected condition channels at configurable offsets.
- `HumanoidDistillPolicy` uses a small pooled motion-condition encoder.
- training performs offline behavior cloning against the collected expert action.

They do not define the final OHM student observation, condition, or encoder.
