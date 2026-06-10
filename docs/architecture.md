# OHM Architecture

OHM separates human-motion learning into three modules with explicit data
contracts:

1. `retarget/` produces embodiment-aware reference trajectories.
2. `rl/` consumes reference trajectories and produces robust control policies.
3. `distill/` consumes teachers or their rollouts and produces a generalist
   policy.

The exact simulator, robot platform, motion representation, and learning
algorithms remain open while the initial research direction is evaluated.

