# WBT Motion Data

Store RL-ready OHM motion `.npz` files under robot- and task-specific
directories, for example:

```text
wbt/
└── g1/
    ├── general/   # Multiple robot-only trajectories for one-policy training
    └── object/    # Object-interaction trajectories
```

Do not mix object and robot-only trajectories in one training directory.
