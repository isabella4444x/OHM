# Retarget Data

Robot trajectory outputs belong here:

- `qpos/`: direct retargeting solver outputs.
- `wbt/`: converted OHM whole-body-tracking `.npz` files consumed by RL.
  Separate robot-only and object-interaction clips into different directories.

The WBT files must contain `fps`, `joint_pos`, `joint_vel`, `body_pos_w`,
`body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`, `joint_names`, and
`body_names`.
