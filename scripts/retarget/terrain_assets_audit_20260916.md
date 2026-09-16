# OHM climbing / terrain assets audit — 2026-09-16

Target: `ssh 31895`, `/root/OHM`. Changes and data restoration were performed there.

## Restored GitHub demo data

The old `demo_data/climb` was a broken symlink to a removed Holosoma source tree.
Restored all 42 upstream files (8,455,376 bytes), pinned to Holosoma commit
`bccd4d7451640a2800ddc77e469d911a84f91994`, verifying each Git blob checksum.

Entry path:
`/cephfs/zjx/OHM_data/data/retargeting/demo_data/climb`

The parent `demo_data` is itself an existing shared-storage symlink, so its
physical target remains `/cephfs/zjx/omniretarget_data/data/demo_data/climb`.
The broken child link was preserved as `climb.broken-link-20260916-174600`;
`climb` is now a real directory. `UPSTREAM_MANIFEST.json` records checksums.

| Sequence | Raw human joints | Retarget frames after stride 4 |
|---|---:|---:|
| mocap_climb_seq_0 | 2801 × 53 × 3 | 701 |
| mocap_climb_seq_1 | 2423 × 53 × 3 | 606 |
| mocap_climb_seq_2 | 3011 × 53 × 3 | 753 |
| mocap_climb_seq_3 | 2401 × 53 × 3 | 601 |
| mocap_climb_seq_4 | 2303 × 53 × 3 | 576 |

All raw arrays are float32 and finite. Existing assets under
`/cephfs/zjx/OHM_data/assets/scenes/climb` already contain the matching box meshes,
combined meshes, URDFs and box body files. These are byte-identical to upstream;
box-assets XML and robot-scene XML differ. Existing assets were retained. Batch
preprocessing snapshots them per sequence and repairs legacy XML resource paths.

Source: https://github.com/amazon-far/holosoma/tree/bccd4d7451640a2800ddc77e469d911a84f91994/src/holosoma_retargeting/holosoma_retargeting/demo_data/climb

## Local HF robot-terrain data

Actual local path: `/Users/zhoujinxian/Downloads/robot-terrain` (not `robot-terrian`).

- 145 NPZ files: 29 base sequence IDs, each with z-scale 0.8, 0.9, 1.0, 1.1, 1.2.
- Total playback duration including variants: 1824.667 seconds, about 30.4 minutes.
- `qpos` has 36 coordinates, `fps` is 30 Hz.
- 112 files also contain `human_joints`; 33 contain only `qpos` and `fps`.
- No exact duplicate qpos arrays among the 145 files.
- The downloaded local folder contains no terrain geometry or scene files.

Copied without alteration to:
`/cephfs/zjx/OHM_data/data/retargeting/demo_results/g1/climbing/hf_robot_terrain`

All 145 copied files match local SHA-256 checksums. `IMPORT_MANIFEST.json` records
these and human-motion comparison candidates.

Comparison uses downloaded demo human joints downsampled by four, scaled by
1.32/1.78, and compared to HF human joints allowing a constant translation:

| GitHub demo | Matching HF base | Translation-normalized joint RMSE |
|---|---|---:|
| seq 0 | climb_02 | 3.42e-7 m |
| seq 1 | climb_03 | 5.83e-7 m |
| seq 2 | climb_04 | 0 m |
| seq 3 | climb_05 | 8.87e-6 m |
| seq 4 | Unconfirmed | Same frame count alone did not establish a match |

The first four therefore overlap at the source-motion level, not necessarily as
identical robot solutions. Do not split variants of the same base motion across
training and evaluation if evaluating motion generalization.

Official HF provides matching terrain assets under `models/terrain/climb_00`
through `climb_28`. The official visualizer binds
`climb_XX_z_scale_S.npz` to `models/terrain/climb_XX/multi_boxes_z_scale_S.urdf`.
These pairs are directly useful as a starting point for multi-sequence tracking.

Downloaded all 203 relevant terrain files (excluding Finder `.DS_Store`) to:
`/cephfs/zjx/OHM_data/assets/scenes/hf_robot_terrain`

The official host timed out, so the files were fetched through hf-mirror.com and
checked against the Git blob hashes returned by its repository API. All 145
expected sequence/scale URDFs are present, and every mesh reference resolves.
`UPSTREAM_MANIFEST.json` records provenance and hashes.

Comparing complete normalized URDFs with mesh-content hashes yields 19 distinct
base scenes for 29 motions. Shared scene groups are:
- climb_08 / 09 / 11 / 13
- climb_15 / 16 / 18
- climb_20 / 21
- climb_22 / 23 / 24
- climb_25 / 26 / 27

This supplies several ready-made examples of **multiple different motions on the
same terrain**, fitting the desired multi-sequence tracking setup. Scene groups
are saved in `TERRAIN_GROUPS.json`. A z-scale 0.8 URDF uses absolute mesh scales
(0.741573, 0.741573, 0.593258); the human-to-G1 factor is already applied, so do
not apply 0.741573 again when importing these assets.

Update: the HF import adapter has now been implemented as
`scripts/retarget/postprocess_hf_robot_terrain.py`, with configurable shell entry
`run_hf_robot_terrain_batch_postprocess.sh`. It handles quaternion-first root
coordinates, preserves per-variant URDF terrain transforms, and produces WBT
motion plus robot-derived contact annotations. Current OHM solver output and HF
files both store FPS in Hz; legacy time-step values are also accepted by the
corrected converter. Root-layout selection is independent of FPS interpretation.
The first 30 HF variants (climb_00–05, five scales each) have been processed;
the remaining 115 trajectories are retained as source qpos only.

Sources:
- https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset
- https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset/tree/main/models/terrain
- https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset/blob/main/visualize.py

## What largebox.urdf.jinja supplies

This template wraps a pre-generated scaled OBJ in visual and collision elements.
The scale variables are used in the OBJ filename; the URDF mesh scale is 1 1 1.
It does not infer a box from motion or generate a terrain arrangement. OHM already
has `assets/objects/templates/largebox.urdf.jinja`. For climbing, the useful pattern
is the paired `multi_boxes.urdf`, individual meshes, and robot-scene XML.

Source: https://github.com/amazon-far/holosoma/blob/main/src/holosoma_retargeting/holosoma_retargeting/models/templates/largebox.urdf.jinja

## InstinctLab terrain inventory

Inspected `/root/InstinctLab` at commit `ba28d3d2655b15a19b729476a630937a19610a3b`.
No standalone terrain mesh dataset was found in this checkout; mesh files found
were robot resources. The relevant assets are primarily procedural generators:

| Family | Useful parameters | OHM application |
|---|---|---|
| Random multi-box mesh | box width/length/height mean and range, xy position, yaw, density | platforms, stepping obstacles; easy box-level randomization |
| Floating box | floating height, box length/width/thickness | overhead obstacles / ducking geometry |
| Stairs / up-down stairs | step rise, tread length/width, count, platform length | stairs and climbing references |
| Parapet | obstacle height/length/width | hurdles / vault-like obstacles |
| Gutter / square gap | gap size, depth, spacing | gap crossing and jumps |
| Stepping / cross stones | stone size, height, spacing, xy jitter | controlled landing surfaces |
| Slopes / tilted ramps | angle, height, width, length, spacing | slope locomotion |
| Perlin planes, waves, discrete obstacles | noise scale/frequency, height distributions | rough-ground randomization |

Example existing parkour `mesh_boxes` config uses length and width mean 0.4 m
with ±0.1 m range; difficulty interpolates height mean 0.1–0.4 m with ±0.05 m
range. Box position and yaw are randomized. These are examples of generation
parameters, not recommended dimensions for an arbitrary reference motion.

Key source files:
- `source/instinctlab/instinctlab/terrains/trimesh/mesh_terrains.py`
- `source/instinctlab/instinctlab/terrains/trimesh/mesh_terrains_cfg.py`
- `source/instinctlab/instinctlab/terrains/height_field/hf_terrains_cfg.py`
- `source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py`

`MotionMatchedTerrainCfg` loads an existing mesh and uses metadata YAML associating
terrain IDs with one or multiple motion files. The generator selects, crops and
aligns the mesh; it does not optimize terrain to match a human trajectory.
`scripts/motion_matched_metadata_generator.py` builds the manifest from folders
containing one PLY/STL and multiple motion NPZs. This mapping is directly relevant
to OHM multi-sequence training even if OHM retains box/XML terrain assets.

Practical order: use the restored 5 motion–terrain pairs to validate the pipeline;
then import the 29 HF base sequences with their own 5 terrain variants; use
InstinctLab generator ideas when adding new LAFAN/AMASS motions whose compatible
terrain still has to be fitted. Geometry changes that move support contacts need
a matching adapted reference, not simply an unchanged trajectory on random boxes.

## Implemented batch preprocessing

Remote `/root/OHM/scripts/retarget/` now contains:
- `run_lafan_batch_retarget_robot_only.sh`
- `run_amass_batch_retarget_robot_only.sh`
- `run_climbing_batch_retarget.sh`
- `batch_retarget.py`, `test_batch_retarget.py`, `README_batch_retarget.md`

The conversion config now accepts `--scene-xml-path`, which is shared with contact
processing. The user's existing modified OMOMO scripts were not changed.

Validation: five control-flow regression tests passed; two short real sequences
per dataset (LAFAN, AMASS and restored climbing) passed retarget → convert →
contact with two workers. Contact arrays have shape (5,15,2) for these tiny tests.
Initial validation used smoke excerpts. Subsequently, all 5 complete GitHub demo
motions and the selected 30 HF variants were processed through conversion and
contacts: 5,389 and 31,525 output frames respectively, at 50 Hz. All 35 passed
finite-value, frame-count, root/joint-order and contact-target verification.
Report: `/root/OHM/logs/retarget/climbing/verification_5demo_30hf_20260916.json`.
No RL training was started.
