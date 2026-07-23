# OHM synchronous DAgger (initial implementation)

This package adapts the Vid2Dex online DAgger route to the OHM DP3 state and
action contracts. One process alternates between simulator collection and DP3
updates, making it suitable for a first validation while another GPU job is
running. It does not yet implement Vid2Dex's multi-process rollout workers.

At every visited state the collector computes both the expert and student
actions. The selected mixing mode decides only which action is executed. The
replay label is always the expert action (standard DAgger):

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
  scripts/dagger/run_dagger_train.sh
```

For the first real run, start with few environments and a short epoch:

```bash
NUM_ENVS=4 NUM_EPOCHS=1 STEPS_PER_EPOCH=500 \
STUDENT_CHECKPOINT=/path/to/bc.ckpt scripts/dagger/run_dagger_train.sh
```

If `STUDENT_CHECKPOINT` is empty, DP3 is initialized from the normal BC Hydra
config and its normalizer is fitted from `OHM_DP3_DATA`. This is valid but is
online expert-supervised training from scratch rather than BC-to-DAgger
fine-tuning.
