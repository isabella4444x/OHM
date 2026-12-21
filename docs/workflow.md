# OHM Workflow

All importable code lives under the `ohm/` package. Top-level `scripts/`
contains executable entry points, while `assets/` contains simulator-loaded
robots, objects, scenes, and terrains.

## 1. Retarget

`HumanMotionDataset` loads human world-joint trajectories shaped `[T, J, 3]`.
A robot-specific implementation of the `Retargeter` protocol converts each
sequence into `RobotMotion`, OHM's tracking format.

```python
from ohm.retarget.dataset import HumanMotionDataset
from ohm.retarget.pipeline import retarget_dataset

retarget_dataset(HumanMotionDataset("data/raw/lafan"), retargeter, "data/retarget_data/wbt/lafan", fps=50)
```

Inspect or visualize a converted trajectory:

```bash
python -m ohm.retarget.cli inspect data/retarget_data/wbt/lafan/walk.npz
python -m ohm.retarget.cli visualize data/retarget_data/wbt/lafan/walk.npz
```

Run the editable retargeting example:

```bash
bash scripts/retarget/run_omomo_batch_retarget_obj_interact.sh
```

The full retargeting workflow has two outputs:

1. `ohm.retarget.examples.robot_retarget` writes direct solver trajectories
   under `data/retarget_data/qpos/`.
2. `ohm.retarget.data_conversion.convert_data_format_mj` replays a solver trajectory in MuJoCo and writes the
   names, body states, velocities, and root state required by RL under
   `data/retarget_data/wbt/`.

## 2. Train Experts

Training uses the manager-based simulator environments under `ohm.rl.envs`,
including the whole-body tracking and locomotion environments. Observations,
commands, actions, rewards, and termination logic are provided by their
corresponding managers.

`train_agent.py` does not use a PyTorch `DataLoader` for reference motion.
During WBT environment setup, `MotionCommand` creates:

- `MotionLoader` for one `.npz` configured by `motion_file`; or
- `MultiMotionLoader` for every `.npz` directly inside `motion_dir`.

The loader validates names and shapes, copies the trajectories to the training
device, and tracks clip boundaries. Parallel simulator environments then sample
motion IDs and timesteps during training. The default G1 WBT configuration
loads multiple clips from `data/retarget_data/wbt/g1/general/`.

Each RL-ready motion `.npz` must contain:

```text
fps
joint_pos       [T, J + 7]  # root xyz, root wxyz, joints
joint_vel       [T, J + 6]  # root linear/angular velocity, joints
body_pos_w      [T, B, 3]
body_quat_w     [T, B, 4]   # wxyz in the file
body_lin_vel_w  [T, B, 3]
body_ang_vel_w  [T, B, 3]
joint_names     [J]
body_names      [B]
```

Object-interaction clips additionally contain `object_pos_w`,
`object_quat_w`, `object_lin_vel_w`, and `object_ang_vel_w`. Keep object and
robot-only clips in separate directories.

```bash
bash scripts/rl/run_train_multi_trajs_randomization.sh
```

## 3. Shared online DAgger

Start with the [training instructions](../README.md#3-train-one-point-cloud-policy-across-all-three-tasks).
The [shared launcher](../scripts/dagger/run_all3_seen_pc.sh) sets the task
schedule and passes its options to the common argument builder in
`run_dagger_multi_roll_all_obj_interaction.sh`. Use the shared launcher
for joint training.

In `teacher_mix`, 30% of environments follow the expert throughout the
episode. The remaining environments use a teacher probability that starts
at 0.95 and decays by a factor of 0.98 per epoch to a floor of 0.25.
Collection stops after one episode per environment. Updates use current
rollouts first and draw from replay to fill remaining batches.

## 4. Evaluate the student

Follow the [benchmark instructions](../README.md#benchmark).
Check the scene and point cloud in a short run before evaluating all splits.
Use the motion and contact files paired in each manifest, including generated
UNSEEN clips. Keep the sitting termination settings in the evaluation launcher.

## Optional offline distillation

The processed tar stores deployable proprioception and segmented camera point
clouds, retargeted `motion_condition`, object/terrain condition point clouds,
and expert actions. The DP3 dataset constructs history/future windows and the
DP3 policy encodes point clouds before diffusion-policy training.

```bash
bash scripts/distill/train_ddp.sh
```
