# Distill

This module combines motion-specific skills into one generalist humanoid
policy.

Planned components:

- teacher policy interfaces
- offline rollout datasets
- student policy architectures
- behavior cloning and policy distillation objectives
- cross-trajectory generalization evaluation

Current offline data contract:

- student observation: deployable robot proprioception
- condition: WBT reference-motion features, sampled as a future window
- action: RL expert joint-position action

Expert rollout collection will connect directly to the real WBT environment
and its observation manager.
