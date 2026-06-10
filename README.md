# OHM

**OHM** is a research project for humanoid learning from humans.

The goal is to train **one policy** that can generalize across diverse human
motion trajectories from sources such as motion capture and video.

## Research Goal

OHM studies a three-stage pipeline:

1. **Retarget** human motion to a humanoid embodiment.
2. **Reinforcement learning** trains motion-tracking and general-purpose
   humanoid policies.
3. **Distillation** combines motion-specific skills into one generalist policy.

```text
human motion (mocap / video)
            |
            v
        retarget/
            |
            v
           rl/
            |
            v
        distill/
            |
            v
 one generalist humanoid policy
```

## Repository Structure

```text
OHM/
├── assets/           # Humanoid models and simulation assets
├── configs/          # Shared experiment configurations
├── data/             # Local datasets and generated artifacts
├── distill/          # Generalist policy distillation
├── envs/             # Humanoid simulation environments
├── retarget/         # Mocap/video-to-humanoid motion retargeting
├── rl/               # Reinforcement learning and motion tracking
└── scripts/          # Training, evaluation, and data utilities
```

## Modules

### `retarget/`

Transforms human trajectories from motion capture or video into motions that
respect the target humanoid's morphology, joint limits, and dynamics.

### `rl/`

Trains humanoid policies from retargeted reference motions. This module will
host environments, rewards, policy definitions, and training/evaluation code.

### `envs/`

Contains humanoid simulation environments and assets shared by training and
evaluation.

### `distill/`

Distills multiple experts or trajectory-conditioned policies into one policy
that generalizes across human motions.

## Status

OHM is in its initial research and infrastructure stage.
