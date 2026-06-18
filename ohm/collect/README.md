# Expert rollout collection

The collector runs as an evaluation callback, so the expert action and raw
simulator/reference state stay aligned. It buffers each vectorized environment
independently and writes the task sequence as:

```text
data/mocap/<task-sequence>/
  data.tar
  metadata.json
```

Inside `data.tar`, each trajectory is stored under
`trajectory_000000/<channel>.npy` with a per-trajectory metadata file.

Raw episodes include:

- exact concatenated `actor_obs` and `critic_obs`
- noise-free named actor and critic observation terms as `observation_<group>_<term>`
- expert `action`, `previous_action`, `reward`, and `done`
- robot joint, root, and body state
- WBT reference command, joint, root, body, velocity, object, motion ID, and motion timestep

Collection deliberately does not decide the student observation or condition.
Sequential reference channels plus `motion_id` and `motion_timestep` preserve
enough information to construct current or future motion conditions later.

After choosing a student contract, `ohm.collect.process` explicitly selects and
flattens named raw channels into `observation`, `condition`, and `action`. It
records the selected fields and their column slices in every processed episode.
There are no default observation or condition fields.

Inspect available channels before selecting a contract:

```bash
bash scripts/collect/run_inspect_distill_data.sh
```

The callback implements the shared ohm/OHM eval callback protocol without
subclassing either framework. OHM exposes it through `EvalCallbacksConfig`;
ohm can instantiate the same target,
`ohm.collect.callback.DistillCollectionCallback`, from an eval callback config
when OHM is available on `PYTHONPATH`.

The collection entry point is:

```bash
python -m ohm.collect.play_collect_data
```

Because this is a dedicated collection entry point, collection is always
enabled. Collection settings use the `--collect.config.*` CLI namespace.


For object or terrain collection with point clouds, use the separate entry point:

```bash
python -m ohm.collect.play_collect_data_with_pc
```

That callback preserves the base channels and additionally records
`ego_pointcloud_*` and `ego_sensor_*` channels when the environment exposes
those methods.
