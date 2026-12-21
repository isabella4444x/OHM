# Multi-expert object-interaction DAgger

Run on SSH host `32359`, repository `/root/OHM`:

```bash
# Run from the repository root
bash scripts/dagger/run_dagger_multi_roll.sh
```

The default manifest `scripts/dagger/expert_groups_object_interaction.json` binds:

| Group | RL checkpoint | Motions |
|---|---|---:|
| largebox | 20260904_093554…/model_28000.pt | 30 |
| smallbox | 20260916_053803…/model_12000.pt | 21 |
| trashcan | 20260916_083825…/model_12000.pt | 22 |

The motion lists and object URDFs were copied from these checkpoints' `ohm_config.yaml`, not inferred from filename globs. Contact paths are derived from motion paths and were checked against the original checkpoint contact lists. The manifest is an explicit, editable snapshot. All relative paths resolve against `/root/OHM`.

## Epoch and update semantics

Default `EXPERT_SCHEDULE=all`:

1. Save/use the current shared student `checkpoints/latest.ckpt`.
2. Collect largebox, smallbox, trashcan in manifest order, each with its own expert checkpoint, saved RL environment config, object URDF and motion/contact list. All groups use the same student snapshot and epoch beta. Workers within a group run concurrently; groups run sequentially.
3. After **all groups** finish, update one shared student/optimizer/EMA on their mixed replay. An update phase can contain many optimizer minibatches; there is no new rollout before every minibatch.
4. Evaluate each group periodically; macro-average success rate, completion ratio and mean return rank `best.ckpt`. Save the updated student for the next epoch.

`EXPERT_SCHEDULE=round_robin` collects only `groups[epoch % number_of_groups]`, then updates the shared student. With `DATA_MODE=buffer_sample`, replay from previous groups is retained. With `fresh`, only that epoch's selected group contributes. The beta schedule advances per outer epoch in both modes. Optional bootstrap (`COLLECT_STEPS_BEFORE_TRAINING`) always visits all groups once before the first update, including in round-robin mode.

`STEPS_PER_EPOCH` is a **per-group transition target**, divided across `NUM_WORKERS`. Thus the default 3 groups × 10,000 gives a nominal 30,000 transitions per all-group epoch. This follows the existing OHM rule of finishing in-flight episodes; actual counts can exceed the target. `MAX_SIM_STEPS_PER_EPOCH` preserves the existing worker semantics, including episode-drain extension. It is not a hard wall-clock timeout. `COLLECT_STEPS_BEFORE_TRAINING` is also per group.

`BUFFER_CAPACITY` is a total across groups, divided into equal quotas (integer remainder to early groups). One group's FIFO cannot evict another group's data. `buffer_sample` samples a group uniformly, then a temporal window uniformly inside that group. `fresh` clears every group each epoch and shuffles all retained windows without replacement, for `TRAIN_PASSES_PER_COLLECTION` passes. Fresh batches are proportional to retained window counts, not artificially oversampled to balance groups. Episodes longer than their quota retain their contiguous tail, matching existing buffer behavior; use ample capacity to retain the intended collection.

## Manifest format and motion sampling

```json
{
  "groups": [
    {
      "name": "largebox",
      "expert_checkpoint": "logs/rl/WholeBodyTracking/<run>/model_28000.pt",
      "object_urdf": "assets/objects/largebox/largebox.urdf",
      "motion_files": ["data/retargeting/converted_res/object_interaction/<motion>.npz"],
      "motions_per_epoch": 0
    }
  ]
}
```

- `motions_per_epoch=0` selects all motions, with a deterministic random permutation each epoch. A positive value selects that many motions without replacement each epoch. Subset sampling does not guarantee full coverage in a fixed number of epochs; use zero for full per-epoch coverage.
- The seed includes the base seed, epoch and group index. Every worker of the group receives the same paired selection. The Multi manager routes `env_id % number_of_selected_motions`. Random order changes which motions receive extra environments and which occur in leading expert/trailing student partitions. It is not per-reset replacement of the underlying motion library.
- `NUM_ENVS` is per worker and must cover every selected motion. Default 32 covers all three groups. Evaluation uses the entire group list, increasing its environment count if needed. Existing OHM evaluation assigns an equal episode quota to every sequence: max(1, ceil(EVAL_NUM_EPISODES / sequence_count)). The requested episode count is therefore rounded up to a multiple of the sequence count.
- The default JSON does not contain `contact_files`: `/converted_res/` is automatically replaced with `/contact_res/`, and every inferred file is validated. Explicit `contact_files` remains optional for nonstandard directory layouts.
- Optional `object_pointcloud` supplies one group's pointcloud asset. Otherwise the existing state builder samples that group's URDF mesh. The smallbox/trashcan folders currently have meshes, not precomputed `_pc.npz` files.
- Only `task_type=object_interaction` is supported (and is the default). Climbing/robot-only groups need additional state/condition and environment contracts and are rejected explicitly.

## Example commands

```bash
# Validate all manifest paths and resolved training options without models/IsaacSim.
DRY_RUN=True bash scripts/dagger/run_dagger_multi_roll.sh

# Custom expert groups, all groups before every update phase.
EXPERT_GROUPS=/root/OHM/my_expert_groups.json \
NUM_ENVS=32 NUM_WORKERS=1 WORKER_DEVICES=cuda:0 \
STEPS_PER_EPOCH=10000 NUM_EPOCHS=250 \
bash scripts/dagger/run_dagger_multi_roll.sh

# Fixed expert/student environment partitions; current-epoch data only.
ROLLOUT_MODE=half_half DATA_MODE=fresh KEEP_RATIO=0.5 \
bash scripts/dagger/run_dagger_multi_roll.sh

# One group per epoch, cumulative replay from the groups seen so far.
EXPERT_SCHEDULE=round_robin DATA_MODE=buffer_sample \
bash scripts/dagger/run_dagger_multi_roll.sh

# Stage 2: initialize from a compatible Stage 1 student.
STUDENT_CHECKPOINT=/root/OHM/logs/dagger/<run>/checkpoints/best.ckpt \
USE_ACTUAL_CONDITION=True ROLLOUT_MODE=teacher_mix \
EXPERT_PROB_START=0.9 EXPERT_PROB_END=0.2 EXPERT_PROB_DECAY=0.95 \
bash scripts/dagger/run_dagger_multi_roll.sh
```

Further Python CLI arguments can be appended to the shell invocation. `teacher_mix`, `half_half`, `pure_student`, reference/hindsight labels, failure termination, augmentation, action alignment and point-cloud contracts reuse existing OHM workers. No expert or simulator lives in the optimizer process. All groups must use the same robot/action/student observation dimensions. Each expert still loads its own RL architecture and observation normalization.

The new launcher defaults to `DAGGER_NORMALIZER=fixed` for a fresh student, using the existing fixed-normalizer implementation, so it does not require a single-object BC dataset. A loaded student retains its checkpoint normalizer. `DAGGER_NORMALIZER=dataset` is available with the usual `OHM_DP3_DATA`/dataset configuration. Multi-expert offline BC prefill is deliberately unsupported: `BC_PREFILL_STEPS` must be 0, since unlabelled prefill cannot be assigned safely to an expert group. `STUDENT_CHECKPOINT` initializes weights/normalization, as before; it does not restore replay, epoch, or optimizer state as a full training resume.

Logs: `launch_plan.json` includes resolved groups; `multi_expert_collection.jsonl` records each group's sampled motion indices and full collection metrics; `dagger_log.jsonl` includes mixed training and per-group replay counts; `groups/<name>/eval_metrics.jsonl` and video folders preserve per-group diagnostics. Top-level evaluation metrics report task-macro averages. A collection failure aborts the update rather than silently training on incomplete group coverage.

## Source audit: vid2dex and GR00T

Reviewed the actual repositories on host 32359 on 2026-09-24.

**vid2dex is asynchronous, not an all-experts barrier before each update.**

- `/root/vid2dex/scripts/dagger/train_dagger.py` builds the trainer and calls `train`; the actual loop is `/root/vid2dex/vid2dex/dagger/dagger_trainer.py:806`.
- Lines 553–600: sequence mode binds one checkpoint per sequence; group mode resolves one checkpoint per group, shuffles its sequences, chunks them by `group_chunk_size`, then shuffles chunks across groups.
- Lines 856–869: an epoch traverses all configured indices/chunks once (subject to explicitly skipped invalid chunks/failing workers).
- Lines 941–1046: a dynamic worker pool continuously replaces completed workers, with all workers writing shared replay.
- Lines 1047–1067: while workers are still active, once enough *new transitions* and minimum replay size are available, replay is paused and `update_student` runs. It does **not wait for all experts**. It saves a refreshed student at `student_sync_interval_updates`; newly spawned workers receive the latest available snapshot. Running workers continue their loaded policy.
- Thus one epoch can contain multiple updates with partial expert coverage; it is also not one expert per epoch. There is no unconditional final update flushing residual transitions at epoch end.

**GR00T uses one teacher and vectorized task/object diversity.**

- `/root/GR00T-VisualSim2Real/gr00t/rl/train_agent_trl.py` constructs one `ref_model` and dispatches the configured trainer.
- `gr00t/rl/trl/trainer/distill_trainer.py:141` loads one teacher checkpoint. Its rollout code queries that teacher for labels.
- `gr00t/rl/trl/trainer/ppo_trainer.py:1367–1444` iterates training batches: optional simulator reinitialization, vectorized rollout, rollout-data extraction, then shuffled minibatch optimization. It does not enumerate a set of expert checkpoints.
- `gr00t/rl/data/tasks/walk_stand_place_grasp_turn_homie/scenario_cfg/isaacsim.py:291–345` samples object asset indices uniformly for each environment when spawning objects. `gr00t/rl/simulator/isaacsim/isaacsim.py:1145–1177` invokes this when constructing the scene; `envs/base_task/base_task.py:96` reconstructs it on `reinit_sim`. Reinitialization frequency is configurable. The inspected path is object-asset sampling, not OHM-style expert/motion-file group sampling, and it does not imply every object is visited before an update.

OHM's default synchronous all-group barrier is an intentional difference from vid2dex. It guarantees every valid configured group contributes before an update and avoids training against a different student version midway through that epoch's collection. The tradeoff is waiting for all groups and sequential simulator startup overhead; it does not by itself guarantee better final performance. The round-robin option supports comparing this with cheaper individual collection rounds under the same total transition budget.

## Verification

```bash
python -m unittest discover -s scripts/dagger/tests -v
bash -n scripts/dagger/run_dagger_multi_roll.sh
```

Verified on 32359 (2026-09-24):

- Five CPU tests pass: manifest validation, deterministic paired subset/override routing, replay quotas and group-uniform sampling, all-group barrier, round-robin/bootstrap scheduling.
- New launcher dry-run and original single-expert `run_dagger_multi.sh` dry-run pass; shell syntax and `git diff --check` pass.
- Real GPU `teacher_mix + buffer_sample` smoke: 3 groups, 2 sampled motions/group, 1 epoch, 1,187 collected transitions, 5 optimizer batches; independent evaluation of all three sampled groups succeeds. Artifacts: `/tmp/ohm_multi_smoke`.
- Real GPU `half_half + fresh + use_actual_condition` smoke in `tmux 0:0.0`: 3 groups, 2 motions/group, 746 collected transitions, 162 optimizer batches / 647 temporal windows (643 expert-controller windows and 4 student-controller windows), finite training loss. All-group evaluation completes, macro-average equality is checked, and latest/best checkpoints are saved. Exit code 0. Artifacts: `/root/OHM/logs/dagger/smoke_multi_roll_half_half_20260924_fullbuffer/`; `verification.json` contains checked summary values.
- These are small pipeline tests, with trajectory randomization and video disabled. They do not demonstrate policy convergence or full 73-sequence training performance. The fresh test's short student episodes yield few trainable windows; an equal environment split does not guarantee equal expert/student training-window counts. Use an adequately sized replay quota: an earlier tiny-buffer trial was stopped because long episodes evicted short student segments.

## Parallel expert queue (2026-10-09)

The all-object and all-climbing launchers default to `EXPERT_WORKER_MODE=across_groups`.
`NUM_WORKERS=N` creates N GPU collection slots. Each slot processes one expert at a
time and takes the next queued group when done. A group's `STEPS_PER_EPOCH` is its
whole target, not divided by N. Each slot has NUM_ENVS environments. All slots read
the same frozen student checkpoint; only after every group completes does the main
process refresh grouped replay and update the student on DEVICE (single GPU).
This is parallel collection, not DDP student training. Every group keeps its own
replay quota; scheduling order does not change motion selection or group seed.

Examples: `CUDA_VISIBLE_DEVICES=2,3,4 NUM_WORKERS=3` or
`CUDA_VISIBLE_DEVICES=2,3,4,5 NUM_WORKERS=4`. Logical devices are generated as
cuda:0,...,cuda:N-1; DEVICE defaults to cuda:0. Select available physical GPUs.
With unequal episode lengths, dynamic scheduling balances work rather than
forcing exactly equal expert counts. More workers than groups leave extra slots
idle. `EXPERT_WORKER_MODE=within_group` restores sequential groups with N workers
sharing each group's target. `EXPERT_SCHEDULE=round_robin` selects only one group
per epoch, so across_groups has only one active slot in that mode.

Robot USD conversion caches use a globally unique collection slot rank within the
trainer. This prevents concurrent experts from racing on the same rank0 USD cache.
Both modes retain complete-episode drain semantics; targets can be exceeded.
