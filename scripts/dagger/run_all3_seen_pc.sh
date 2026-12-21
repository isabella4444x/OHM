#!/usr/bin/env bash
# Shared PC DAgger. The common launcher assembles the simulator and policy flags.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
export NUM_WORKERS=${NUM_WORKERS:-${#devices[@]}}
if ! [[ $NUM_WORKERS =~ ^[1-9][0-9]*$ ]] || ((NUM_WORKERS > ${#devices[@]})); then
  echo "Set one visible GPU per worker." >&2
  exit 2
fi
export NUM_ENVS=${NUM_ENVS:-40} NUM_EPOCHS=${NUM_EPOCHS:-250} STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-1000}
export EXPERT_SCHEDULE=balanced_tasks OHM_ROTATE_SEEN=1 OHM_PARALLEL_EVAL=1
export KEEP_RATIO=0.3 EXPERT_PROB_START=0.95 EXPERT_PROB_END=0.25 EXPERT_PROB_DECAY=0.98 ROLLOUT_MODE=teacher_mix
export DATA_MODE=buffer_sample UPDATE_BATCHES_RATIO=0.5 USE_DEPTH=False USE_OBSERVATION_POINTCLOUD=True
export VIDEO_INTERVAL_EPOCHS=10 EVAL_INTERVAL_EPOCHS=20 EVAL_VIDEO_INTERVAL_EPOCHS=20 CHECKPOINT_EVERY_EPOCHS=10
export EVAL_NUM_EPISODES=32 PYTHONUNBUFFERED=1
plan=()
if [[ ${1:-} == --dry-run ]]; then plan=(--dry-run); shift; fi
mode=${1:-train}
manifest=all3_seen
extra=()
case "$mode" in
  train) [[ $# -le 1 ]] || exit 2 ;;
  smoke)
    [[ $# -eq 1 ]] || exit 2
    manifest=all3_smoke
    export OHM_AUDIT_PC=1 NUM_ENVS=6 NUM_EPOCHS=1 STEPS_PER_EPOCH=120 MIN_BUFFER_SIZE_BEFORE_TRAINING=32
    export VIDEO_INTERVAL_EPOCHS=1 EVAL_INTERVAL_EPOCHS=1 EVAL_VIDEO_INTERVAL_EPOCHS=1 CHECKPOINT_EVERY_EPOCHS=1
    export EVAL_NUM_EPISODES=6 VIDEO_STEPS=300 VIDEO_WIDTH=640 VIDEO_HEIGHT=360
    ;;
  resume)
    if [[ $# != 2 || ! ${2:-} =~ ^[0-9]+$ || -z ${OUTPUT_DIR:-} ]]; then
      echo "Use OUTPUT_DIR=<existing run> $0 resume <completed epochs>" >&2
      exit 2
    fi
    epoch=$((10#$2))
    ((epoch > 0 && epoch < NUM_EPOCHS)) || { echo "Check completed epochs and NUM_EPOCHS" >&2; exit 2; }
    printf -v STUDENT_CHECKPOINT '%s/checkpoints/epoch=%04d.ckpt' "$OUTPUT_DIR" "$epoch"
    export STUDENT_CHECKPOINT
    extra=(--resume-epoch-from "$epoch" --resume-optimizer)
    ;;
  *) echo "Usage: $0 [--dry-run] [train|smoke|resume N]" >&2; exit 2 ;;
esac
export EXPERT_GROUPS=${EXPERT_GROUPS:-scripts/dagger/expert_groups_$manifest.json}
export OUTPUT_DIR=${OUTPUT_DIR:-logs/dagger/${manifest}_pc_$(date +%Y%m%d_%H%M%S)}
if [[ $mode != resume && -e $OUTPUT_DIR/checkpoints/latest.ckpt ]]; then
  echo "Run already exists. Choose a new OUTPUT_DIR or resume." >&2
  exit 2
fi
exec bash scripts/dagger/run_dagger_multi_roll_all_obj_interaction.sh \
  --buffer-new-first --buffer-retention-ratio 1 --single-episode-per-env "${extra[@]}" "${plan[@]}"
