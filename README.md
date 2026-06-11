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
├── ohm/              # Importable OHM Python package
├── assets/           # Robots, objects, scenes, and terrains loaded by simulators
├── configs/          # Shared experiment configurations
├── data/             # Local datasets and generated artifacts
├── docs/             # Workflow and data-contract documentation
├── scripts/          # Training, retargeting, deployment, and distillation entry points
└── third_party/      # Reference repositories, excluded from the OHM runtime
```

## Modules

### `ohm/retarget/`

Transforms human trajectories from motion capture or video into motions that
respect the target humanoid's morphology, joint limits, and dynamics.

### `ohm/rl/`

Contains simulator backends, humanoid environments, managers, agents, rewards,
and motion-tracking training/evaluation code.

### `ohm/distill/`

Distills multiple experts or trajectory-conditioned policies into one policy
that generalizes across human motions.

### `ohm/play/`

Contains ONNX policy loading, robot interfaces, input devices, and real-robot
deployment workflows.

### `assets/`

Contains simulator-ready robots, objects, scenes, terrains, and meshes.

## Status

OHM is in its initial research and infrastructure stage.

See [`docs/workflow.md`](docs/workflow.md) for the native OHM workflow.
