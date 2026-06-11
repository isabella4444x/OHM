# Retarget

This module converts human motion from mocap or video into reference
trajectories for a target humanoid.

Planned components:

- motion source adapters
- human and robot kinematic representations
- morphology-aware pose optimization
- motion cleanup and validation
- a shared reference-motion format consumed by `rl/`

Robot-specific solvers implement `retarget.interfaces.Retargeter` and emit the
shared `retarget.motion.RobotMotion` format.
