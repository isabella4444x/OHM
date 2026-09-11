# OHM synchronous DAgger (initial implementation)

This package adapts the Vid2Dex online DAgger route to the OHM DP3 state and
action contracts. Isolated rollout workers collect simulator data, then the
parent process performs DP3 updates without creating another simulator.

At every visited state the collector computes both the RL expert and DP3
student actions. The selected rollout mode decides which action is executed.
Inference always gives the student the reference motion condition (randomized
and augmented during collection when configured, deterministic during eval).
Saved training supervision has two explicit contracts:

- With `use_actual_condition: true`, rollout inference still uses the
  reference/motion condition. Only the condition written to training replay is
  replaced by the actual object state at `t+1` relative to the actual pelvis
  at `t+1`; the target is the action actually executed at `t`. This matches
  Vid2Dex hindsight relabeling: the saved action is the one that produced the
  saved post-step object condition.
- With `use_actual_condition: false`, the saved condition remains the
  reference condition and every target is the expert action queried at that
  state. This retains the standard DAgger expert-correction path and is the
  default Stage-1 contract.

The two stages are selected manually with the same launcher; there is no
automatic epoch-based switch. Stage 1 may initialize a new student or load a
BC student. Stage 2 must explicitly load the desired Stage-1 checkpoint:

```bash
# Stage 1: reference/motion condition -> RL expert action label
STUDENT_CHECKPOINT="" USE_ACTUAL_CONDITION=False \
  bash scripts/dagger/run_dagger_multi.sh

# Stage 2: actual/hindsight condition -> executed action label
STUDENT_CHECKPOINT=/path/to/stage1/checkpoints/latest.ckpt \
  USE_ACTUAL_CONDITION=True \
  bash scripts/dagger/run_dagger_multi.sh
```

The rollout modes are:

- `pure_student`: the student executes every step. It produces student-action
  hindsight pairs in actual-condition mode, or standard expert-correction
  pairs in reference-condition mode.
- `teacher_mix`: the executed action is sampled from a teacher/student mixture
  using the scheduled expert probability. `KEEP_RATIO`/`keep_ratio` reserves a
  fixed fraction of each worker vector as clean anchors: those environments
  execute the expert for complete rollouts and store reference conditions.
  Remaining environments use the per-step mixture and, when enabled, store
  actual/hindsight conditions. With hindsight enabled, every sample stores its
  actually executed teacher/student action; clean reference anchors execute
  the expert, so their executed action is also the expert action.
- `half_half`: GR00T-style fixed vector split in every worker. The first
  `floor(num_envs * keep_ratio)` environments execute the expert for complete
  episodes and the remaining
  environments execute the student across independently reset segments. With reference
  conditions both halves use RL-expert labels; with hindsight actual
  conditions both halves use their executed-action labels.
  The combined batch supplies the optimized BC loss, while BC loss/action MSE
  are additionally logged separately for expert- and student-rollout samples.
  Retention and sampling are controlled separately by `data_mode`.

Training-data retention is selected independently from the rollout controller
with `DATA_MODE` / `data_mode`:

- `fresh`: clear replay before collection, train shuffled windows from only the
  current collection without replacement for `TRAIN_PASSES_PER_COLLECTION`
  passes, then discard it. This works with `half_half`, `teacher_mix`, or
  `pure_student`; `BC_PREFILL_STEPS` must be zero.
- `buffer_sample`: retain contiguous reset-bounded segments up to
  `BUFFER_CAPACITY`, evict the oldest segments as needed, and sample temporal windows with
  replacement. The update count is controlled by `UPDATE_BATCHES_RATIO` and
  the number of newly collected transitions. This also works with every
  rollout mode.

Periodic evaluation is isolated from the simulator-free training parent.
After an update, the parent saves `latest.ckpt` and launches one temporary eval
worker. That worker executes only the student, always supplies reference-motion
conditions, and disables trajectory augmentation/validation, reset-state
noise, object scaling, and simulator startup randomization. It never queries
the expert and never writes transitions to replay. `EVAL_INTERVAL_EPOCHS`
controls frequency; unless explicitly overridden,
`EVAL_VIDEO_INTERVAL_EPOCHS` follows it so every periodic eval records one
clip. Set `EVAL_VIDEO_INTERVAL_EPOCHS=0` for scalar evaluation only.

DAgger keeps both `checkpoints/latest.ckpt` and `checkpoints/best.ckpt`.
With periodic evaluation enabled, `best.ckpt` is selected lexicographically by
pure-student closed-loop success rate, completion ratio, then mean return. If
periodic evaluation is disabled, the fallback criterion is minimum training
action MSE; the same metric is provisional until the first successful eval so
the file exists from epoch 1. Offline DP3 distillation also writes `best.ckpt`,
using its configured top-k monitor (normally minimum validation loss).

Eval scalars are written into `dagger_log.jsonl`, `eval_metrics.jsonl`, and the
configured TensorBoard/WandB backend. They include return, episode length,
success/completion and termination rates, object translation/rotation error,
and reference/body/joint position, rotation, and velocity errors. Each tracking
error has mean and p95 values. Videos are stored under `eval_videos/`.

`COLLECT_STEPS_BEFORE_TRAINING` is a one-time online bootstrap collection before
epoch 0. Whether it remains in replay is governed by `data_mode`.
`STEPS_PER_EPOCH` is the separate fresh online budget for every later epoch.
With `TRAIN_PASSES_PER_COLLECTION=1`, every available DP3 temporal window from
the bootstrap/current epoch is used exactly once. Collection workers load the
formal `<output-dir>/checkpoints/latest.ckpt`; no snapshot copy is made. Their
serialized IPC lives in RAM-backed `/dev/shm` when available, is deleted as
soon as the parent deserializes it, and never appears in the run directory.

The OHM wrapper keeps the student checkpoint separate from the rollout mode.
Pass `STUDENT_CHECKPOINT=/path/to/offline_bc.ckpt` to load an offline-distilled
student; leave it empty to run without a student checkpoint. The RL expert
checkpoint is always required.

- Default mixing: per-env, per-step Bernoulli expert execution. The probability
  follows `max(expert_prob_end, expert_prob_start * decay**epoch)`.
- Takeover mixing: each episode samples a student-prefix length. The student
  controls before that time and the expert controls every later step. The
  sampled prefix is capped so the expert receives at least
  `takeover_expert_margin_steps` before the reference motion ends.

Complete episodes are stored so DP3 windows cannot cross reset boundaries. The
buffer emits the same nested `obs`, `cond`, `future_cond`, `action`, and
`action_loss_mask` structure as `OHMDP3Dataset`. The number of optimizer batches
is proportional to newly collected data (plus BC prefill in epoch zero), rather
than growing into a full replay pass on every epoch.

Run the CPU-only contract check with:

```bash
conda activate hssim
python scripts/dagger/smoke_test.py
```

Print and validate a launch without loading the simulator:

```bash
DRY_RUN=True STUDENT_CHECKPOINT=/path/to/latest.ckpt \
  scripts/dagger/run_dagger_multi.sh
```

For the first real run, start with few environments and a short epoch:

```bash
NUM_ENVS=4 NUM_EPOCHS=1 STEPS_PER_EPOCH=500 \
STUDENT_CHECKPOINT=/path/to/bc.ckpt scripts/dagger/run_dagger_train.sh
```

If `STUDENT_CHECKPOINT` is empty, no student checkpoint is loaded; the DP3
model is built from the normal BC Hydra config and its normalizer is fitted
from `OHM_DP3_DATA`. Supplying a path instead loads that student checkpoint.

Logging is local TensorBoard by default at `<output-dir>/tensorboard`. Set
`LOGGING_BACKEND=wandb` or `LOGGING_BACKEND=both` to enable WandB (and use
`WANDB_MODE=offline` when network sync is not desired). Training video capture
is off by default because rendering is expensive. To record one 500-step clip
every 10 epochs, use `VIDEO_INTERVAL_EPOCHS=10 VIDEO_STEPS=500`; clips are
written to `<output-dir>/videos` and are added to WandB when WandB logging is
enabled. On a video-enabled epoch, collection is allowed to continue until
the requested clip is complete; epochs with video disabled keep the original
transition budget unchanged.

## Independent student closed-loop evaluation

Training can run an independent evaluator every EVAL_INTERVAL_EPOCHS. The
evaluator executes only the student (no teacher action and no replay writes),
keeps exactly EVAL_NUM_EPISODES scored episodes, and writes
<output-dir>/eval_metrics.jsonl. Metrics include success/completion rate,
mean return/episode length, bad-tracking/timeout/motion-end rates, and mean/p95
reference, body, and joint tracking errors. Evaluation rows are also sent to
TensorBoard/WandB under the dagger/eval/* namespace.

Set EVAL_VIDEO_INTERVAL_EPOCHS=5 (the default) to save one student-only clip
every five evaluation epochs. The clip length is controlled by VIDEO_STEPS
(default 500) and is written to <output-dir>/videos; it is uploaded as
dagger/eval_video when WandB logging is enabled.

For a one-off evaluation without collecting or updating the student:

  NUM_ENVS=3 EVAL_NUM_EPISODES=64 EVAL_VIDEO_INTERVAL_EPOCHS=1 \
    scripts/dagger/run_eval_dagger_multi.sh

The multi manager keeps the reference assignment `env_id % num_sequences`.
`shuffle_seqs` is false in the algorithm config, while
`run_dagger_multi.sh` enables `SHUFFLE_SEQS=True` for training: once per
collection epoch the parent deterministically shuffles the paired motion and
contact lists, then gives the same order to every worker. Evaluation does not
shuffle the lists.
# Collection budget and episode completion

Each collection worker starts with `env.full_fill=False`. It collects complete
episodes, discards those shorter than `min_episode_len_to_save` after actual
condition alignment, and resets finished environments individually.
When saved transitions plus usable in-flight transitions reach the worker's
target, it sets `full_fill=True` before stepping the simulator. Automatic done
resets and motion-end resampling are disabled until collection finishes. Each
environment stops recording at its next done/reference end; the worker waits
for all in-flight episodes and saves them without budget truncation.
The step target is therefore a lower target, not an exact final count. The
teacher/student environment split is unchanged, but transition proportions may
differ due to episode lengths. The pre-fill simulation budget does not cut off
the drain phase. Normal reset behavior is restored when collection returns.
