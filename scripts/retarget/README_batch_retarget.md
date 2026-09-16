# G1 robot-only / climbing batch preprocessing

Run from `/root/OHM` with the `hsretargeting` environment active, or set
`PYTHON=/root/miniconda3/envs/hsretargeting/bin/python`.

```bash
bash scripts/retarget/run_lafan_batch_retarget_robot_only.sh \
  --file-list aiming1_subject1 dance2_subject1 --max-workers 8 --postprocess-workers 8

bash scripts/retarget/run_amass_batch_retarget_robot_only.sh \
  --file-list ACCAD_Male2General_c3d_A3-_Swing_arms_stageii \
  --max-workers 8 --postprocess-workers 8

bash scripts/retarget/run_climbing_batch_retarget.sh \
  --file-list mocap_climb_seq_0 mocap_climb_seq_1 --max-workers 2 --postprocess-workers 2
```

Each `.sh` exposes an editable `MOTION_FILES=(...)` array and explicit path,
worker-count, FPS and contact-threshold defaults near the top. Uncomment/fill the
array to run without a command-line motion list. `--file-list`, `--motion-files`
and `--motion_files` are aliases; a CLI list or `--all` replaces the script array.
Directory/worker precedence is CLI > environment > script defaults. Climbing also
exposes `OBJECT_DIR` and `SCENE_XML_TEMPLATE`.

These entrypoints share `batch_retarget.py`. They run independent **single-sequence**
retarget subprocesses concurrently, then convert and annotate contacts in a second
bounded pool. They deliberately preserve the existing single-script qpos naming
(robot-only `SEQ.npz`; climbing `SEQ_original.npz`). Visualization/debug are disabled.
The existing OMOMO scripts are unchanged by this implementation.

- `--file-list NAME...`: deduplicated basenames; LAFAN `.npy` and AMASS `.npz`
  extensions are optional. Absolute inputs are normalized to basenames under
  `RAW_DATA_DIR`; this is not a recursive mixed-directory loader.
- `--all`: discover all input sequences, mutually exclusive with `--file-list`.
- `--postprocess-only`: use existing qpos; raw motions are not needed when names
  are explicitly listed. `--all` still discovers from the raw directory.
- `--skip-exist` / `--skip_exist`: default. Reuse existing outputs. Newer upstream
  output or scene causes downstream regeneration. A changed contact threshold
  is detected from the pipeline manifest. Use `--overwrite` after changing raw
  motion, solver settings, or the source terrain; qpos are otherwise reused.
- `--overwrite`: recompute selected stages. With `--postprocess-only`, does not
  rerun retarget or replace a saved terrain.
- `--skip-error` / `--skip_error`: process remaining sequences and return success
  even when failures were recorded. Without this option failures give exit 1,
  after completing the other submitted sequences.
- `--dry-run`: print planned commands without writes/subprocesses.
- `--output-fps` defaults to 50; `--contact-threshold` defaults to 0.03 m.

Paths accept both CLI options and environment variables (CLI wins):
`RAW_DATA_DIR`, `QPOS_DIR`, `WBT_DIR`, `CONTACT_DIR`, `LOG_DIR`, `OBJECT_DIR`.
`MAX_WORKERS` / `POSTPROCESS_WORKERS` default to 8 each. The wrappers also accept
`PYTHON` as an executable path. OMP/BLAS/MKL thread limits default to 1.

| Dataset | Default raw data under `data/retargeting/demo_data` | Default qpos under `data/retargeting/demo_results/g1` | Converted/contact subdirectory |
|---|---|---|---|
| LAFAN | `lafan` | `robot_only/lafan` | `robot_only` |
| AMASS | `amass_smplx_processed` | `robot_only/amass_smplx` | `robot_only` |
| Climbing | `climb` | `climbing/mocap_climb` | `climbing` |

Converted data live under `data/retargeting/converted_res`; contact annotations
under `data/retargeting/contact_res`. Robot-only names are `SEQ_mj_fps50.npz`;
climbing uses `SEQ_mj.npz`, matching the demo. Contacts are robot-derived, using
`--no-human-contact`: the human contact reader supports SMPL-H, not these formats.
The contact NPZ is a separate annotation file, not a copy of the WBT motion.
Every successful sequence has a `*.pipeline.json` beside its contact file,
recording motion/output paths, scene, scale, threshold and scene checksum.
Per-stage logs and `summary.json` live under `logs/retarget/DATASET/RUN/`.

## Climbing / static terrain

Current climbing input follows upstream's **mocap** layout:

```text
RAW_DATA_DIR/SEQ/exactly_one_motion.npy
OBJECT_DIR/SEQ/{multi_boxes.obj,multi_boxes.urdf,box_assets.xml,
               box_body.xml,box_models/,g1_29dof_spherehand_w_multi_boxes.xml}
```

`OBJECT_DIR` defaults to `assets/scenes/climb`. The batch saves a per-sequence
asset copy under `QPOS_DIR/scenes/SEQ`, repairs legacy XML mesh-directory paths,
and uses the same scaled scene for retarget, conversion, and contacts. The G1
non-augmented mocap scale is `1.32 / 1.78 = 0.741573...`; it matches the existing
single retarget implementation. Local terrain meshes are copied; robot mesh
references still point to the repository robot assets. The persisted scene path
in the pipeline manifest can be supplied to RL/DAgger configuration; this script
does not modify those training configs automatically.

On resume the saved scene is retained. If an old original qpos has no saved
scene, the non-augmented scene is reconstructed from `OBJECT_DIR`. If it was
retargeted using a different scale or terrain, provide its actual scene explicitly:

```bash
bash scripts/retarget/run_climbing_batch_retarget.sh \
  --file-list mocap_climb_seq_0 --postprocess-only \
  --scene-xml-template '/path/to/scenes/{seq}/actual_scene.xml' --overwrite
```

This adds batch preprocessing for existing compatible terrain/mocap pairs. It
does not infer box dimensions from human motion, generate geometry augmentation,
or turn LAFAN/AMASS into terrain-aware mocap automatically. Those sequences need
contact-compatible terrain and a suitable retarget input/configuration first.
Do not run overlapping batches that write the same sequence/output directory.

## Validation

```bash
python scripts/retarget/test_batch_retarget.py
```

Control-flow tests cover resume, overwrite, contact-threshold changes, failed
retarget isolation, failure exit policy, postprocess-only, and dry-run.
Remote smoke tests used two short real LAFAN clips and two short real processed
AMASS clips through all three stages, plus climbing qpos postprocessing and a
climbing solver smoke input reconstructed from stored human joints. These short
runs check the pipeline, not tracking quality over complete motions. After restoring
the original climbing inputs, two real climbing excerpts also passed all three
stages in parallel. See terrain_assets_audit_20260916.md for data locations.

## Published HF robot-terrain postprocessing

`run_hf_robot_terrain_batch_postprocess.sh` defaults to exactly 30 published motions:
`climb_00` through `climb_05`, each with z scales 0.8, 0.9, 1.0, 1.1, 1.2.
Edit its `MOTION_FILES` array or override it with `--file-list` / `--motion-files`.
It exposes `QPOS_DIR`, `OBJECT_DIR`, `WBT_DIR`, `CONTACT_DIR`, `LOG_DIR`, `MAX_WORKERS`
and `PYTHON`, with CLI overrides as in the other batch entrypoints.

```bash
PYTHON=/root/miniconda3/envs/hsretargeting/bin/python \
  bash scripts/retarget/run_hf_robot_terrain_batch_postprocess.sh

# One particular motion, rebuilding conversion and contacts:
bash scripts/retarget/run_hf_robot_terrain_batch_postprocess.sh \
  --motion-files climb_02_z_scale_1.0 --overwrite
```

This consumes already-retargeted HF qpos without running a new optimizer. It uses
`--use-omniretarget-data` for quaternion-first root layout and stored FPS in Hz.
Current native OHM retarget files also store FPS in Hz. The converter accepts
both Hz (values >= 1) and legacy time steps (values between 0 and 1), and updates
the interpolation time step from the file. Root layout is controlled separately
by `--use-omniretarget-data`.

Each HF URDF is converted into a static MuJoCo terrain attached to the spherehand
G1 XML. Mesh scales, collision origins and fixed-joint transforms are preserved.
The scale already present in the URDF is not multiplied again. These XMLs are
saved as `assets/scenes/hf_robot_terrain/climb_XX/g1_z_scale_S.xml` and shared by
conversion and robot-derived contact processing.

Outputs:
- `data/retargeting/converted_res/climbing/hf_robot_terrain/*_mj.npz`
- `data/retargeting/contact_res/climbing/hf_robot_terrain/*_mj.npz`
- Per-motion pipeline JSON beside the contact file, and logs/summary under
  `logs/retarget/hf_robot_terrain`.

Regression checks:
`PYTHONPATH=. python scripts/retarget/test_hf_terrain_postprocess.py`

The requested full-output inventory (5 demos + first 30 HF variants) can be checked
with `python scripts/retarget/verify_climbing_outputs.py`. It verifies finite
motion data, root/joint mapping, duration, FPS, contact shape, and static-terrain
contact targets and writes a JSON report under `logs/retarget/climbing`.

## Short climbing references: 15 distinct base motions

Prepared the shortest 15 distinct HF base motions that contain saved human joints:
`climb_17,18,16,27,15,26,21,28,19,14,07,24,09,25,22` (152–340 frames at 30 Hz).
These are newly optimized robot trajectories, not copies of the published qpos.
Human references are recovered from the saved HF `human_joints`, with body-size
scaling undone before the normal loader; samples are repeated four times solely
to preserve the original 30-Hz sequence through the loader's fixed `[::4]` stride.
Matching nominal-height URDF geometry is baked into human-scale world-coordinate
meshes so the retargeter's normal 1.32/1.78 scaling reproduces the original terrain.
The saved human arrays agree across available height variants; no unavailable raw
MoCap details are reconstructed or claimed.

Prepared inputs and source provenance:
`data/retargeting/demo_data/climb_hf_short15/PREPARATION_MANIFEST.json`

Re-run/resume the batch with explicit configurable directories:

```bash
RAW_DATA_DIR=data/retargeting/demo_data/climb_hf_short15 \
OBJECT_DIR=assets/scenes/climb_hf_short15 \
QPOS_DIR=data/retargeting/demo_results/g1/climbing/hf_short15_retarget \
WBT_DIR=data/retargeting/converted_res/climbing/hf_short15_retarget \
CONTACT_DIR=data/retargeting/contact_res/climbing/hf_short15_retarget \
PYTHON=/root/miniconda3/envs/hsretargeting/bin/python \
  bash scripts/retarget/run_climbing_batch_retarget.sh \
  --all --max-workers 6 --postprocess-workers 6
```

Use `--file-list hf_climb_17 ...` instead of `--all` for a subset. The one-time
asset/input preparation script is `prepare_short_climbing.py`; it intentionally
refuses to overwrite already prepared inputs.

Generate the current complete climbing length dictionary:

```bash
python scripts/retarget/export_climbing_motion_lengths.py
```

Output: `data/retargeting/converted_res/climbing/motion_lengths.json`.
Keys are motion paths relative to `converted_res`, values are integer converted
frame counts (50-Hz reference steps). The exporter includes all climbing
subdirectories and verifies that every converted motion has matching contact
frames before writing the dictionary.
