# OHM synchronous DAgger (initial implementation)

This package adapts the Vid2Dex online DAgger route to the OHM DP3 state and
action contracts. One process alternates between simulator collection and DP3
updates, making it suitable for a first validation while another GPU job is
running. It does not yet implement Vid2Dex's multi-process rollout workers.

At every visited state the collector computes both the RL expert and DP3
student actions. The selected rollout mode decides only which action is
executed. The replay label is always the expert action (standard DAgger):

- `pure_student`: the student executes every step and the RL expert only
  relabels the visited state. This is canonical pure-student DAgGER collection.
- `teacher_mix`: the executed action is sampled from a teacher/student mixture
  using the scheduled expert probability. This is a safer behavior-policy
  variant, but it still keeps expert labels for every state.
- `half_half`: GR00T-style fixed vector split. The first `floor(num_envs/2)`
  environments execute the expert for complete episodes and the remaining
  environments execute the student for complete episodes. Both halves are
  written to replay and use expert-action targets. The expert half provides
  clean demonstrations; the student half provides closed-loop corrections.
  The combined batch supplies the optimized BC loss, while BC loss/action MSE
  are additionally logged separately for expert- and student-rollout samples.
  In this mode, "replay" exists only long enough to preserve episode boundaries
  while building DP3 windows: every fresh collection is shuffled, trained
  without replacement, and cleared before the next collection. Historical
  epochs and offline prefill are not mixed into the batch.

`COLLECT_STEPS_BEFORE_TRAINING` is a one-time online bootstrap collection before
epoch 0. It is trained and discarded even when `BC_PREFILL_STEPS=0`.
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

The multi wrapper uses the three large-box motions by default and keeps the
reference assignment env_id % num_sequences.
