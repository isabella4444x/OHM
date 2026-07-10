# OHM DP3 distillation

This pipeline trains a diffusion-policy student directly from OHM processed
WebDataset-style tar files.

## Data contract

- observation: `proprio` `(T,183)` and camera `observation_pointcloud` `(T,2048,3)`
- reference condition: `motion_condition` `(T,58)` and `condition_pointcloud` `(T,1024,3)`
- target: expert `actions` `(T,29)` with `action_loss_mask`

`motion_condition` is reference-trajectory data, not measured robot state. Its
layout is left/right wrist pose, left/right ankle pose, then the positions of
the remaining tracked bodies. The exact slices and body names are recorded in
each episode's `motion_condition_layout` metadata.

All geometric inputs are expressed in the ego-camera frame: motion poses,
object/terrain condition clouds, depth observation clouds, and synthetic robot
clouds. `pointcloud_utils.py` owns pose conversion, template loading, FPS, and
the `build_condition_pointcloud` / `build_robot_pointcloud` implementations.

The synthetic robot cloud is built from actual robot link poses and per-link
URDF/NPZ surface templates. It is an optional observation source, not a
condition. With the default source mask, it is concatenated with the segmented
depth cloud before the observation DP3 encoder. Disable it with:

```bash
bash scripts/distill/train_ddp.sh task.use_synthetic_robot_pointcloud=false
```

The dataset extracts required `.npy` members once into an mmap cache. DDP ranks
share the cache through the operating-system page cache instead of repeatedly
decompressing the tar.

## Train

```bash
INPUT_DIR=data/collect/raw/woodchair_002_w_hands \
OUTPUT=data/collect/processed/woodchair_002_w_hands/data.tar \
bash scripts/collect/run_process_distill_data.sh

OHM_DP3_DATA=/home/salty/OHM/data/collect/processed/woodchair_002_w_hands/data.tar \
NUM_GPUS=1 MIXED_PRECISION=no \
bash scripts/distill/train_ddp.sh
```

Hydra overrides can be appended to the command, for example:

```bash
bash scripts/distill/train_ddp.sh \
  training.num_epochs=1 training.max_train_steps=2 \
  dataloader.batch_size=4 logging.mode=disabled
```

Use `NUM_GPUS=2` (or more) to launch Accelerate DDP.
