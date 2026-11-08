#!/usr/bin/env bash
set -euo pipefail
# across_groups: each GPU collects a different expert; idle slots take the next.
# within_group: all workers share one expert, then move to the next.
export EXPERT_WORKER_MODE="${EXPERT_WORKER_MODE:-across_groups}"

# Standalone OHM climbing DAgGER (10 selected expert/motion pairs).
# Each selected expert uses its matched motion, contact file, and terrain.
# No delegation to another training shell script.
# Example: CUDA_VISIBLE_DEVICES=2,4 NUM_WORKERS=2 \
#   RESUME_PATH=logs/dagger/climbing_v2_top10_pc_fresh_250_steps1000_scaledmesh_20261103_run1/checkpoints/latest.ckpt \
#   RESUME_EPOCH_FROM=38 NUM_EPOCHS=250 DATA_MODE=fresh \
#   bash scripts/dagger/run_dagger_multi_roll_all_climbing_resume.sh
# Each group binds one RL checkpoint, an object and motion_files in JSON.
# Contact paths are inferred by replacing /converted_res/ with /contact_res/.
# A single student/optimizer is shared by all groups.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Dataset normalization and multi-sequence loading can exceed the shell
# default open-file limit (usually 1024).
OPEN_FILE_LIMIT="${OPEN_FILE_LIMIT:-65536}"
ulimit -Sn "$OPEN_FILE_LIMIT"

# Conda activation hooks inspect optional, unset CUDA environment variables.
set +u
if [[ -f "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh" ]]; then
  source "${CONDA_ROOT:-$HOME/miniconda3}/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME:-hssim}"
elif [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi
set -u
# Stage1:
# STUDENT_CHECKPOINT="" \
# DATA_MODE=fresh \
# ROLLOUT_MODE=teacher_mix \
# USE_ACTUAL_CONDITION=False \
# EXPERT_PROB_START=0.95 \
# EXPERT_PROB_END=0.4 \
# EXPERT_PROB_DECAY=0.98 \

# Stage2:
# STUDENT_CHECKPOINT="logs/dagger/<stage1_multi_expert_run>/checkpoints/best.ckpt" \
# DATA_MODE=buffer_sample \
# ROLLOUT_MODE=teacher_mix \
# USE_ACTUAL_CONDITION=True \
# EXPERT_PROB_START=0.9 \
# EXPERT_PROB_END=0.2 \
# EXPERT_PROB_DECAY=0.95 \


# Expert groups: checkpoint + object_urdf + motion_files + motions_per_epoch.
# Paths inside the JSON are relative to PROJECT_ROOT (absolute paths also work).
EXPERT_GROUPS="${EXPERT_GROUPS:-scripts/dagger/expert_groups_all_climbing_V2.json}"
# all: collect every group in manifest order, then update the shared student.
# round_robin: collect group[epoch % num_groups], then update.
# Optional bootstrap always collects all groups before the first update.
EXPERT_SCHEDULE="${EXPERT_SCHEDULE:-all}"
case "$EXPERT_SCHEDULE" in
  all|round_robin) ;;
  *) echo "EXPERT_SCHEDULE must be all or round_robin" >&2; exit 2 ;;
esac

# Resume from the last completed epoch; aliases match the object-interaction resume script.
RESUME_PATH="${RESUME_PATH:-${LOAD_CKPT:-${STUDENT_CHECKPOINT:-logs/dagger/climbing_v2_top10_pc_fresh_250_steps1000_scaledmesh_20261103_run1/checkpoints/latest.ckpt}}}"
[[ -f "$RESUME_PATH" ]] || { echo "Missing resume checkpoint: $RESUME_PATH" >&2; exit 1; }
STUDENT_CHECKPOINT="$(realpath "$RESUME_PATH")"
RESUME_OPTIMIZER="${RESUME_OPTIMIZER:-True}"
case "${RESUME_OPTIMIZER,,}" in
  true|1|yes|y) RESUME_OPTIMIZER_ARG=--resume-optimizer ;;
  false|0|no|n) RESUME_OPTIMIZER_ARG=--no-resume-optimizer ;;
  *) echo "RESUME_OPTIMIZER must be True or False" >&2; exit 2 ;;
esac
# Student architecture is explicit. Fresh simple-cond: proprio93, motion66
# with four key poses (38 without), no target visual condition by default.
STUDENT_CONFIG_NAME="${STUDENT_CONFIG_NAME:-train_ohm_dp3_simple_cond}"
WITH_KEY_POSE="${WITH_KEY_POSE:-False}"
MASK_VIS_COND="${MASK_VIS_COND:-True}"
# Student observation modalities. Task overrides propagate to policy and dataset.
# These configure a fresh student; a loaded checkpoint retains its architecture.
# D435 camera generation is separate from selecting PC/depth policy inputs.
USE_OBSERVATION_POINTCLOUD="${USE_OBSERVATION_POINTCLOUD:-True}"
USE_DEPTH="${USE_DEPTH:-False}"
USE_SYNTHETIC_ROBOT_POINTCLOUD="${USE_SYNTHETIC_ROBOT_POINTCLOUD:-False}"
for modality in USE_OBSERVATION_POINTCLOUD USE_DEPTH USE_SYNTHETIC_ROBOT_POINTCLOUD; do
  case "${!modality,,}" in
    true|false) ;;
    *) echo "$modality must be True or False" >&2; exit 2 ;;
  esac
done
# A fresh student uses fixed normalization by default; no BC dataset needed.
# A loaded student retains its own normalizer. Set dataset to use OHM_DP3_DATA.
DAGGER_NORMALIZER="${DAGGER_NORMALIZER:-fixed}"
DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_torso_0904_depth_joints}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
export OHM_DP3_CACHE="${OHM_DP3_CACHE:-$PROJECT_ROOT/data/collect/processed/.ohm_dp3_cache_$DATASET_NAME}"

# NUM_ENVS is per worker and must cover the selected motions of each group.
# motions_per_epoch=0 uses all group motions; a positive value samples a subset.
# Motion/contact pairs are shuffled together deterministically every epoch.
NUM_ENVS="${NUM_ENVS:-40}"
NUM_WORKERS="${NUM_WORKERS:-2}"
# One logical CUDA device per collection slot. CUDA_VISIBLE_DEVICES selects
# physical cards; e.g. CUDA_VISIBLE_DEVICES=2,3,4 NUM_WORKERS=3.
[[ "$NUM_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_WORKERS must be positive" >&2; exit 2; }
if [[ -z "${WORKER_DEVICES+x}" ]]; then
  WORKER_DEVICES=""
  for ((worker_index=0; worker_index<NUM_WORKERS; worker_index++)); do
    WORKER_DEVICES+="${WORKER_DEVICES:+,}cuda:$worker_index"
  done
fi
IFS=',' read -r -a requested_devices <<< "$WORKER_DEVICES"
if (( ${#requested_devices[@]} != NUM_WORKERS )); then
  echo "WORKER_DEVICES must contain NUM_WORKERS entries" >&2; exit 2
fi
NUM_EPOCHS="${NUM_EPOCHS:-250}"
RESUME_EPOCH_FROM="${RESUME_EPOCH_FROM:-auto}"
if [[ "$RESUME_EPOCH_FROM" == auto ]]; then
  RESUME_EPOCH_FROM="$(python -c 'import dill, sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", pickle_module=dill)["epoch"]) + 1)' "$STUDENT_CHECKPOINT")"
fi
[[ "$RESUME_EPOCH_FROM" =~ ^[0-9]+$ ]] || { echo "RESUME_EPOCH_FROM must be auto or a non-negative integer" >&2; exit 2; }
(( RESUME_EPOCH_FROM < NUM_EPOCHS )) || { echo "NUM_EPOCHS must exceed RESUME_EPOCH_FROM" >&2; exit 2; }
# Transition target PER EXPERT GROUP, NOT per environment.
# across_groups: one worker owns the full target for its assigned expert.
# within_group: the target is split across workers for the same expert.
# 10 groups x 1000 = 10000 nominal new transitions per all-groups epoch.
# across_groups workers collect different experts concurrently from a queue.
# Each group still selects all motions; NUM_ENVS must cover its motion count.
# Workers finish in-flight episodes, so actual counts can exceed this target.
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-1000}"
SINGLE_EPISODE_PER_ENV="${SINGLE_EPISODE_PER_ENV:-True}"
case "${SINGLE_EPISODE_PER_ENV,,}" in
  true|1|yes|y|on) SINGLE_EPISODE_ARG=--single-episode-per-env ;;
  false|0|no|n|off) SINGLE_EPISODE_ARG=--no-single-episode-per-env ;;
  *) echo "SINGLE_EPISODE_PER_ENV must be true/false" >&2; exit 2 ;;
esac
MAX_SIM_STEPS_PER_EPOCH="${MAX_SIM_STEPS_PER_EPOCH:-}"
# Optional one-time online bootstrap PER GROUP before epoch 0. Empty disables it.
COLLECT_STEPS_BEFORE_TRAINING="${COLLECT_STEPS_BEFORE_TRAINING:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
STUDENT_LR="${STUDENT_LR:-8.0e-5}"
CHECKPOINT_EVERY_EPOCHS="${CHECKPOINT_EVERY_EPOCHS:-20}"
SEED="${SEED:-42}"
# Total CPU replay capacity in TRANSITIONS, not batches/episodes or per worker.
# In fresh mode, the buffer is cleared after each collection round.
# Actual retention is shorter with episode overrun. Oldest whole episodes are
# evicted; a single episode exceeding its quota is trimmed to its newest tail.
# Point clouds (and optional depth) consume RAM; this is not a byte limit.
# Sampling is uniform over nonempty EXPERT GROUPS, then their temporal windows.
BUFFER_CAPACITY="${BUFFER_CAPACITY:-330000}"
# Training-data mode is independent of rollout mode:
# fresh = current collection only, shuffled/no replacement, then discarded.
# buffer_sample = bounded cumulative episode buffer, sampled with replacement.
DATA_MODE="${DATA_MODE:-fresh}"
case "$DATA_MODE" in
  fresh|buffer_sample) ;;
  *) echo "DATA_MODE must be fresh or buffer_sample" >&2; exit 2 ;;
esac
# Multi-expert offline prefill is not group-labelled; currently requires 0.
BC_PREFILL_STEPS="${BC_PREFILL_STEPS:-0}"
[[ "$BC_PREFILL_STEPS" == 0 ]] || { echo "Multi-expert BC_PREFILL_STEPS must be 0" >&2; exit 2; }
# Global warm-up threshold, not per group; checked after all-group collection.
MIN_BUFFER_SIZE_BEFORE_TRAINING="${MIN_BUFFER_SIZE_BEFORE_TRAINING:-1000}"
# Explicit episode retention and tracking termination thresholds.
MIN_EPISODE_LEN_TO_SAVE="${MIN_EPISODE_LEN_TO_SAVE:-3}"
OBJECT_POS_ERROR_MODE="${OBJECT_POS_ERROR_MODE:-z}"
CONSECUTIVE_FAILURE_STEPS="${CONSECUTIVE_FAILURE_STEPS:-3}"
OBJECT_TRANSLATION_M="${OBJECT_TRANSLATION_M:-0.25}"
OBJECT_ROTATION_RAD="${OBJECT_ROTATION_RAD:-1.5707963267948966}"
REFERENCE_GRAVITY_ERROR="${REFERENCE_GRAVITY_ERROR:-0.8}"
# buffer_sample updates = max(1, floor(actual_new_steps / BATCH_SIZE * ratio)).
# Fresh mode runs one training pass over the current collection each epoch.
# Samples are temporal windows WITH replacement, not one exhaustive replay pass.
# TRAIN_PASSES_PER_COLLECTION applies only to DATA_MODE=fresh.
UPDATE_BATCHES_RATIO="${UPDATE_BATCHES_RATIO:-1.0}"
TRAIN_PASSES_PER_COLLECTION="${TRAIN_PASSES_PER_COLLECTION:-1}"

LOGGING_BACKEND="${LOGGING_BACKEND:-tensorboard}"
WANDB_PROJECT="${WANDB_PROJECT:-ohm-dagger}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_MODE="${WANDB_MODE:-online}"
VIDEO_INTERVAL_EPOCHS="${VIDEO_INTERVAL_EPOCHS:-10}"
VIDEO_STEPS="${VIDEO_STEPS:-500}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
EVAL_INTERVAL_EPOCHS="${EVAL_INTERVAL_EPOCHS:-20}"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-64}"
# Record every periodic eval by default. Set explicitly to 0 for scalar-only.
EVAL_VIDEO_INTERVAL_EPOCHS="${EVAL_VIDEO_INTERVAL_EPOCHS:-$EVAL_INTERVAL_EPOCHS}"
# DAgger collection trajectory contract. Keep this explicit instead of
# inheriting whatever values happen to be stored in the RL expert checkpoint.
# Vid2Dex-style online collection resamples augmentation every collection wave
# but skips the expensive IK validation/replacement pass.
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-False}"
# Reset-state noise multiplier used by MotionCommand on every worker reset.
# This is independent from trajectory augmentation and simulator-startup DR.
OVERALL_NOISE_SCALE="${OVERALL_NOISE_SCALE:-0.0}"

# Explicit rollout policy. half_half fixes each environment to one controller
# across independently reset contiguous segments. The target is a transition
# count, not a complete-episode count. Saved labels depend on the condition:
# expert action for reference conditions, executed action for hindsight actual
# conditions.
ROLLOUT_MODE="${ROLLOUT_MODE:-teacher_mix}"
KEEP_RATIO="${KEEP_RATIO:-0.30}"
case "$ROLLOUT_MODE" in
  pure_student)
    EXPERT_PROB_START=0.0
    EXPERT_PROB_END=0.0
    EXPERT_PROB_DECAY=1.0
    ;;
  teacher_mix)
    EXPERT_PROB_START="${EXPERT_PROB_START:-1.0}"
    EXPERT_PROB_END="${EXPERT_PROB_END:-0.3}"
    EXPERT_PROB_DECAY="${EXPERT_PROB_DECAY:-0.98}"
    # EXPERT_PROB_START="${EXPERT_PROB_START:-0.90}"
    # EXPERT_PROB_END="${EXPERT_PROB_END:-0.2}"
    # EXPERT_PROB_DECAY="${EXPERT_PROB_DECAY:-0.95}"
    ;;
  half_half)
    # These values are recorded for clarity; half_half uses a fixed env split
    # and does not sample the scheduled Bernoulli probability.
    EXPERT_PROB_START=0.5
    EXPERT_PROB_END=0.5
    EXPERT_PROB_DECAY=1.0
    ;;
  *)
    echo "ROLLOUT_MODE must be pure_student, teacher_mix, or half_half" >&2
    exit 2
    ;;
esac
USE_TAKEOVER="${USE_TAKEOVER:-False}"
TAKEOVER_MAX_PREFIX_STEPS="${TAKEOVER_MAX_PREFIX_STEPS:-}"
DEVICE="${DEVICE:-cuda:0}"
USE_D435_CAMERA="${USE_D435_CAMERA:-True}"
HEADLESS="${HEADLESS:-True}"
DRY_RUN="${DRY_RUN:-False}"

# Object URDF and optional pointcloud belong to each group in EXPERT_GROUPS.
# Without object_pointcloud, the state builder samples that group's URDF mesh.
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
OBJECT_CONDITION_TIMESTEP_OFFSET="${OBJECT_CONDITION_TIMESTEP_OFFSET:-1}"
# False (default): Stage-1 standard DAgger. Both controller partitions save
# reference-motion conditions and RL-expert action labels.
# True: Stage-2 Vid2Dex-style hindsight relabeling. Rollout inference still
# uses the reference motion condition, while replay pairs actual
# object(t+offset) with the action that was really executed at t.
USE_ACTUAL_CONDITION="${USE_ACTUAL_CONDITION:-False}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-5.0}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
# Append continuation metrics and checkpoints to the original run by default.
OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "$(dirname "$STUDENT_CHECKPOINT")")}"

[[ -f "$EXPERT_GROUPS" ]] || { echo "Missing expert groups JSON: $EXPERT_GROUPS" >&2; exit 1; }
# Python validates every group's checkpoint, URDF, motions and inferred contacts.
if [[ -n "$STUDENT_CHECKPOINT" && ! -f "$STUDENT_CHECKPOINT" ]]; then
  echo "Missing student checkpoint: $STUDENT_CHECKPOINT" >&2
  exit 1
fi

case "${RANDOMIZE_TRAJECTORY,,}" in
  true|1|yes|y) RANDOMIZE_TRAJECTORY_TYRO=True ;;
  false|0|no|n) RANDOMIZE_TRAJECTORY_TYRO=False ;;
  *) echo "RANDOMIZE_TRAJECTORY must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${VALIDATE_TRAJECTORY,,}" in
  true|1|yes|y) VALIDATE_TRAJECTORY_TYRO=True ;;
  false|0|no|n) VALIDATE_TRAJECTORY_TYRO=False ;;
  *) echo "VALIDATE_TRAJECTORY must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_D435_CAMERA,,}" in
  true|1|yes|y|on) USE_D435_CAMERA_TYRO=True; USE_D435_CAMERA_HYDRA=true ;;
  false|0|no|n|off) USE_D435_CAMERA_TYRO=False; USE_D435_CAMERA_HYDRA=false ;;
  *) echo "USE_D435_CAMERA must be true/false or 1/0" >&2; exit 2 ;;
esac

ARGS=(
  --expert-groups "$EXPERT_GROUPS"
  --expert-schedule "$EXPERT_SCHEDULE"
  --student-config-name "$STUDENT_CONFIG_NAME"
  --output-dir "$OUTPUT_DIR"
  --num-envs "$NUM_ENVS"
  --num-workers "$NUM_WORKERS"
  --num-epochs "$NUM_EPOCHS"
  --resume-epoch-from "$RESUME_EPOCH_FROM"
  "$RESUME_OPTIMIZER_ARG"
  --steps-per-epoch "$STEPS_PER_EPOCH"
  "$SINGLE_EPISODE_ARG"
  --rollout-mode "$ROLLOUT_MODE"
  --batch-size "$BATCH_SIZE"
  --buffer-capacity "$BUFFER_CAPACITY"
  --bc-prefill-steps "$BC_PREFILL_STEPS"
  --min-buffer-size-before-training "$MIN_BUFFER_SIZE_BEFORE_TRAINING"
  --expert-prob-start "$EXPERT_PROB_START"
  --expert-prob-end "$EXPERT_PROB_END"
  --expert-prob-decay "$EXPERT_PROB_DECAY"
  --keep-ratio "$KEEP_RATIO"
  --data-mode "$DATA_MODE"
  --update-batches-ratio "$UPDATE_BATCHES_RATIO"
  --train-passes-per-collection "$TRAIN_PASSES_PER_COLLECTION"
  --student-lr "$STUDENT_LR"
  --checkpoint-every-epochs "$CHECKPOINT_EVERY_EPOCHS"
  --seed "$SEED"
  --logging-backend "$LOGGING_BACKEND"
  --wandb-project "$WANDB_PROJECT"
  --wandb-mode "$WANDB_MODE"
  --video-interval-epochs "$VIDEO_INTERVAL_EPOCHS"
  --video-steps "$VIDEO_STEPS"
  --video-width "$VIDEO_WIDTH"
  --video-height "$VIDEO_HEIGHT"
  --video-camera-mode "$VIDEO_CAMERA_MODE"
  --eval-interval-epochs "$EVAL_INTERVAL_EPOCHS"
  --eval-num-episodes "$EVAL_NUM_EPISODES"
  --eval-video-interval-epochs "$EVAL_VIDEO_INTERVAL_EPOCHS"
  --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH"
  --object-condition-timestep-offset "$OBJECT_CONDITION_TIMESTEP_OFFSET"
  --student-override "dagger_normalizer=$DAGGER_NORMALIZER"
  --student-override "camera.use_d435_camera=$USE_D435_CAMERA_HYDRA"
  --student-override "with_key_pose=${WITH_KEY_POSE,,}"
  --student-override "mask_vis_cond=${MASK_VIS_COND,,}"
  --student-override "task.use_observation_pointcloud=${USE_OBSERVATION_POINTCLOUD,,}"
  --student-override "task.use_depth=${USE_DEPTH,,}"
  --student-override "task.use_synthetic_robot_pointcloud=${USE_SYNTHETIC_ROBOT_POINTCLOUD,,}"
)
[[ -n "$MIN_EPISODE_LEN_TO_SAVE" ]] && ARGS+=(--min-episode-len-to-save "$MIN_EPISODE_LEN_TO_SAVE")
[[ -n "$OBJECT_POS_ERROR_MODE" ]] && ARGS+=(--object-pos-error-mode "$OBJECT_POS_ERROR_MODE")
[[ -n "$CONSECUTIVE_FAILURE_STEPS" ]] && ARGS+=(--consecutive-failure-steps "$CONSECUTIVE_FAILURE_STEPS")
[[ -n "$OBJECT_TRANSLATION_M" ]] && ARGS+=(--object-translation-m "$OBJECT_TRANSLATION_M")
[[ -n "$OBJECT_ROTATION_RAD" ]] && ARGS+=(--object-rotation-rad "$OBJECT_ROTATION_RAD")
[[ -n "$REFERENCE_GRAVITY_ERROR" ]] && ARGS+=(--reference-gravity-error "$REFERENCE_GRAVITY_ERROR")
[[ -n "$COLLECT_STEPS_BEFORE_TRAINING" ]] && ARGS+=(--collect-steps-before-training "$COLLECT_STEPS_BEFORE_TRAINING")
if [[ -n "$WORKER_DEVICES" ]]; then
  IFS=',' read -r -a worker_devices <<< "$WORKER_DEVICES"
  for worker_device in "${worker_devices[@]}"; do
    [[ -n "$worker_device" ]] && ARGS+=(--worker-device "$worker_device")
  done
fi
[[ -n "$MAX_SIM_STEPS_PER_EPOCH" ]] && ARGS+=(--max-sim-steps-per-epoch "$MAX_SIM_STEPS_PER_EPOCH")
[[ -n "$STUDENT_CHECKPOINT" ]] && ARGS+=(--student-checkpoint "$STUDENT_CHECKPOINT")
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$TAKEOVER_MAX_PREFIX_STEPS" ]] && ARGS+=(--takeover-max-prefix-steps "$TAKEOVER_MAX_PREFIX_STEPS")
[[ -n "$WANDB_NAME" ]] && ARGS+=(--wandb-name "$WANDB_NAME")
[[ -n "$WANDB_ENTITY" ]] && ARGS+=(--wandb-entity "$WANDB_ENTITY")
[[ -n "$WANDB_GROUP" ]] && ARGS+=(--wandb-group "$WANDB_GROUP")

case "${USE_TAKEOVER,,}" in
  true|1|yes|y) ARGS+=(--use-student-prefix-expert-takeover) ;;
  false|0|no|n) ARGS+=(--no-use-student-prefix-expert-takeover) ;;
  *) echo "USE_TAKEOVER must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_ACTUAL_CONDITION,,}" in
  true|1|yes|y) ARGS+=(--use-actual-condition) ;;
  false|0|no|n) ARGS+=(--no-use-actual-condition) ;;
  *) echo "USE_ACTUAL_CONDITION must be true/false or 1/0" >&2; exit 2 ;;
esac
if [[ "$VALIDATE_TRAJECTORY_TYRO" == True ]]; then
  ARGS+=(--collection-trajectory-validation)
else
  ARGS+=(--no-collection-trajectory-validation)
fi
case "${HEADLESS,,}" in
  true|1|yes|y) ARGS+=(--headless); export HEADLESS=1 ;;
  false|0|no|n) ARGS+=(--no-headless); export HEADLESS=0 ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${DRY_RUN,,}" in
  true|1|yes|y) ARGS+=(--dry-run) ;;
  false|0|no|n) ;;
  *) echo "DRY_RUN must be true/false or 1/0" >&2; exit 2 ;;
esac

ENV_ARGS=(
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.scene.ego-pointcloud.use-d435-camera "$USE_D435_CAMERA_TYRO"
  --simulator.config.use-contact-match True
  # Multi-link climbing terrain cannot be represented by the single-object
  # condition-PC scale export. Use the fixed benchmark terrain geometry.
  --simulator.config.randomize-object-scale False
  --simulator.config.scene.ego-pointcloud.include-terrain True
  # Climbing boxes are static terrain objects. The raycaster reads each OBJ
  # with the mesh scale declared by this group's URDF.
  --simulator.config.scene.ego-pointcloud.include-rigid-objects True
  --simulator.config.scene.ego-pointcloud.include-hands True
  --simulator.config.scene.ego-pointcloud.include-foots False
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale "$OVERALL_NOISE_SCALE"
  --command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob 1.0
)

echo "OHM multi-expert DAgGER: groups=$EXPERT_GROUPS schedule=$EXPERT_SCHEDULE"
echo "Student: config=$STUDENT_CONFIG_NAME checkpoint=${STUDENT_CHECKPOINT:-<fresh>} normalizer=$DAGGER_NORMALIZER"
echo "Resume: completed_epochs=$RESUME_EPOCH_FROM total_epochs=$NUM_EPOCHS optimizer=$RESUME_OPTIMIZER output=$OUTPUT_DIR"
echo "Rollout: $ROLLOUT_MODE; keep_ratio=$KEEP_RATIO; expert_prob=$EXPERT_PROB_START -> $EXPERT_PROB_END (decay=$EXPERT_PROB_DECAY)"
echo "Data: $DATA_MODE; total buffer=$BUFFER_CAPACITY; update ratio=$UPDATE_BATCHES_RATIO; fresh passes=$TRAIN_PASSES_PER_COLLECTION"
echo "Requested fresh-student vision: obs_pc=$USE_OBSERVATION_POINTCLOUD depth=$USE_DEPTH synthetic_robot_pc=$USE_SYNTHETIC_ROBOT_POINTCLOUD mask_vis_cond=$MASK_VIS_COND"
echo "Saved condition: use_actual_condition=$USE_ACTUAL_CONDITION; offset=$OBJECT_CONDITION_TIMESTEP_OFFSET"
echo "Collection: $STEPS_PER_EPOCH transitions PER GROUP; bootstrap=${COLLECT_STEPS_BEFORE_TRAINING:-<disabled>} PER GROUP"
echo "Motions: deterministic paired shuffle/subset per group; contacts inferred from converted_res -> contact_res"
echo "Workers: $NUM_WORKERS; envs per worker=$NUM_ENVS; devices=$WORKER_DEVICES; training device=$DEVICE"
echo "Trajectory augmentation/validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO; reset noise=$OVERALL_NOISE_SCALE"
echo "Eval: every $EVAL_INTERVAL_EPOCHS epochs, every group; requested episodes per group=$EVAL_NUM_EPISODES"
echo "Logging: $LOGGING_BACKEND; output=$OUTPUT_DIR"

exec python scripts/dagger/train_dagger.py "${ARGS[@]}" "${ENV_ARGS[@]}" "$@"
