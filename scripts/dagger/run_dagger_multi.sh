#!/usr/bin/env bash
set -euo pipefail

# Multi-sequence OHM DAgGER.
# The Multi manager owns env_id % num_sequences routing. This wrapper only
# supplies motion/contact lists and does not serialize motion_id labels.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# BC prefill uses the same mmap-backed processed dataset as offline distill.
# Multi-sequence datasets can exceed the shell default (usually 1024).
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
# STUDENT_CHECKPOINT="logs/dagger/2026.09.09/20.31.18_largebox_dp3_multi_dagger/checkpoints/best.ckpt" \
# DATA_MODE=buffer_sample \
# ROLLOUT_MODE=teacher_mix \
# USE_ACTUAL_CONDITION=True \
# EXPERT_PROB_START=0.9 \
# EXPERT_PROB_END=0.2 \
# EXPERT_PROB_DECAY=0.95 \


# RL teacher/expert checkpoint. Student and expert are intentionally separate.
# EXPERT_CHECKPOINT="${EXPERT_CHECKPOINT:-logs/rl/WholeBodyTracking/20260731_142914-g1_29dof_wbt_largebox_multi_3seq_traj_dr-locomotion/model_29999.pt}"
# EXPERT_CHECKPOINT="${EXPERT_CHECKPOINT:-logs/rl/WholeBodyTracking/20260821_163005-g1_29dof_wbt_largebox_multi_11seq_traj_dr-locomotion/model_29999.pt}"
EXPERT_CHECKPOINT="${EXPERT_CHECKPOINT:-logs/experts/largebox_multi_10seq/model_08000.pt}"

# Empty means initialize a new student. A non-empty path loads that student.
STUDENT_CHECKPOINT="${STUDENT_CHECKPOINT:-}"
# STUDENT_CHECKPOINT="${STUDENT_CHECKPOINT:-logs/dp3/2026.08.31/11.56.39_train_ohm_dp3_with_dynamics_aug_ohm_processed_dynamics/checkpoints/best.ckpt}"
# Stable initialization snapshot; best.ckpt may be replaced by a concurrent distill run.
# STUDENT_CHECKPOINT="${STUDENT_CHECKPOINT:-logs/dagger/2026.09.09/20.31.18_largebox_dp3_multi_dagger/checkpoints/best.ckpt}"

[[ "${STUDENT_CHECKPOINT,,}" == "null" ]] && STUDENT_CHECKPOINT=""
# Student architecture is explicit. Fresh simple-cond: proprio93, motion66
# with four key poses (38 without), no target visual condition by default.
STUDENT_CONFIG_NAME="${STUDENT_CONFIG_NAME:-train_ohm_dp3_simple_cond}"
WITH_KEY_POSE="${WITH_KEY_POSE:-False}"
MASK_VIS_COND="${MASK_VIS_COND:-True}"
DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub7_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub7_largebox_047_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_042_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_043_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_045_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_046_mj_w_obj.npz"
DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub8_largebox_047_mj_w_obj.npz"
# DEFAULT_MOTION_FILES="data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_009_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_010_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_011_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_028_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_029_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_030_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_034_mj_w_obj.npz"
# DEFAULT_MOTION_FILES+=",data/retargeting/converted_res/object_interaction/sub3_largebox_035_mj_w_obj.npz"

MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"
CONTACT_FILES="${CONTACT_FILES:-}"
# sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr
# Online DAgger does not need an offline archive with fixed normalization.
DAGGER_NORMALIZER="${DAGGER_NORMALIZER:-fixed}"
case "$DAGGER_NORMALIZER" in fixed|dataset) ;; *) echo "DAGGER_NORMALIZER must be fixed or dataset" >&2; exit 2 ;; esac
DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_torso_0904_depth_joints}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
export OHM_DP3_CACHE="${OHM_DP3_CACHE:-$PROJECT_ROOT/data/collect/processed/.ohm_dp3_cache_$DATASET_NAME}"

NUM_ENVS="${NUM_ENVS:-32}"
NUM_WORKERS="${NUM_WORKERS:-2}"
if [[ -z "${WORKER_DEVICES+x}" ]]; then
  if (( NUM_WORKERS == 1 )); then
    WORKER_DEVICES="cuda:0"
  else
    WORKER_DEVICES="cuda:0,cuda:1"
  fi
fi
NUM_EPOCHS="${NUM_EPOCHS:-250}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-10000}"
MAX_SIM_STEPS_PER_EPOCH="${MAX_SIM_STEPS_PER_EPOCH:-}"
# Optional one-time online bootstrap before epoch 0. Empty disables it.
COLLECT_STEPS_BEFORE_TRAINING="${COLLECT_STEPS_BEFORE_TRAINING:-}"
BATCH_SIZE="${BATCH_SIZE:-32}"
STUDENT_LR="${STUDENT_LR:-8.0e-5}"
CHECKPOINT_EVERY_EPOCHS="${CHECKPOINT_EVERY_EPOCHS:-50}"
SEED="${SEED:-42}"
BUFFER_CAPACITY="${BUFFER_CAPACITY:-100000}"
# Training-data mode is independent of rollout mode:
# fresh = current collection only, shuffled/no replacement, then discarded.
# buffer_sample = bounded cumulative episode buffer, sampled with replacement.
DATA_MODE="${DATA_MODE:-buffer_sample}"
case "$DATA_MODE" in
  fresh|buffer_sample) ;;
  *) echo "DATA_MODE must be fresh or buffer_sample" >&2; exit 2 ;;
esac
# Optional offline replay prefill; data_mode=fresh requires 0.
BC_PREFILL_STEPS="${BC_PREFILL_STEPS:-0}"
MIN_BUFFER_SIZE_BEFORE_TRAINING="${MIN_BUFFER_SIZE_BEFORE_TRAINING:-1000}"
# Empty means use the selected student YAML's dagger section.
MIN_EPISODE_LEN_TO_SAVE="${MIN_EPISODE_LEN_TO_SAVE:-}"
OBJECT_POS_ERROR_MODE="${OBJECT_POS_ERROR_MODE:-}"
CONSECUTIVE_FAILURE_STEPS="${CONSECUTIVE_FAILURE_STEPS:-}"
OBJECT_TRANSLATION_M="${OBJECT_TRANSLATION_M:-}"
OBJECT_ROTATION_RAD="${OBJECT_ROTATION_RAD:-}"
REFERENCE_GRAVITY_ERROR="${REFERENCE_GRAVITY_ERROR:-}"
UPDATE_BATCHES_RATIO="${UPDATE_BATCHES_RATIO:-1.0}"
TRAIN_PASSES_PER_COLLECTION="${TRAIN_PASSES_PER_COLLECTION:-1}"

LOGGING_BACKEND="${LOGGING_BACKEND:-tensorboard}"
WANDB_PROJECT="${WANDB_PROJECT:-ohm-dagger}"
WANDB_NAME="${WANDB_NAME:-}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_MODE="${WANDB_MODE:-online}"
VIDEO_INTERVAL_EPOCHS="${VIDEO_INTERVAL_EPOCHS:-20}"
VIDEO_STEPS="${VIDEO_STEPS:-500}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
EVAL_INTERVAL_EPOCHS="${EVAL_INTERVAL_EPOCHS:-10}"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-50}"
# Record every periodic eval by default. Set explicitly to 0 for scalar-only.
EVAL_VIDEO_INTERVAL_EPOCHS="${EVAL_VIDEO_INTERVAL_EPOCHS:-$EVAL_INTERVAL_EPOCHS}"
# DAgger collection trajectory contract. Keep this explicit instead of
# inheriting whatever values happen to be stored in the RL expert checkpoint.
# Vid2Dex-style online collection resamples augmentation every collection wave
# but skips the expensive IK validation/replacement pass.
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-False}"
# The library/YAML default is False. Multi-sequence DAgger training enables
# one paired motion/contact order shuffle per collection epoch by default.
SHUFFLE_SEQS="${SHUFFLE_SEQS:-True}"
# Reset-state noise multiplier used by MotionCommand on every worker reset.
# This is independent from trajectory augmentation and simulator-startup DR.
OVERALL_NOISE_SCALE="${OVERALL_NOISE_SCALE:-0.0}"

# Explicit rollout policy. half_half fixes each environment to one controller
# across independently reset contiguous segments. The target is a transition
# count, not a complete-episode count. Saved labels depend on the condition:
# expert action for reference conditions, executed action for hindsight actual
# conditions.
ROLLOUT_MODE="${ROLLOUT_MODE:-teacher_mix}"
KEEP_RATIO="${KEEP_RATIO:-0.50}"
case "$ROLLOUT_MODE" in
  pure_student)
    EXPERT_PROB_START=0.0
    EXPERT_PROB_END=0.0
    EXPERT_PROB_DECAY=1.0
    ;;
  teacher_mix)
    KEEP_RATIO="${KEEP_RATIO:-0.30}"
    EXPERT_PROB_START="${EXPERT_PROB_START:-1.0}"
    EXPERT_PROB_END="${EXPERT_PROB_END:-0.3}"
    EXPERT_PROB_DECAY="${EXPERT_PROB_DECAY:-0.98}"
    # EXPERT_PROB_START="${EXPERT_PROB_START:-0.90}"
    # EXPERT_PROB_END="${EXPERT_PROB_END:-0.2}"
    # EXPERT_PROB_DECAY="${EXPERT_PROB_DECAY:-0.95}"
    ;;
  half_half)
    KEEP_RATIO="${KEEP_RATIO:-0.50}"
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

OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/largebox/largebox_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
OBJECT_CONDITION_TIMESTEP_OFFSET="${OBJECT_CONDITION_TIMESTEP_OFFSET:-1}"
# False (default): Stage-1 standard DAgger. Both controller partitions save
# reference-motion conditions and RL-expert action labels.
# True: Stage-2 Vid2Dex-style hindsight relabeling. Rollout inference still
# uses the reference motion condition, while replay pairs actual
# object(t+offset) with the action that was really executed at t.
USE_ACTUAL_CONDITION="${USE_ACTUAL_CONDITION:-False}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
OUTPUT_DIR="${OUTPUT_DIR:-logs/dagger/$(date +%Y.%m.%d/%H.%M.%S)_largebox_dp3_multi_dagger}"

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

split_csv() {
  local csv="$1"
  local -n output_ref="$2"
  local raw_values=()
  IFS=',' read -r -a raw_values <<< "$csv"
  output_ref=()
  local raw_value value
  for raw_value in "${raw_values[@]}"; do
    value="$(trim_whitespace "$raw_value")"
    [[ -n "$value" ]] || { echo "Motion/contact lists cannot contain empty paths" >&2; exit 2; }
    output_ref+=("$value")
  done
}

python_string_list() {
  local result="["
  local value
  for value in "$@"; do
    if [[ "$value" == *"'"* || "$value" == *'\\'* ]]; then
      echo "Paths containing quotes or backslashes are not supported: $value" >&2
      exit 2
    fi
    result+="'$value',"
  done
  result="${result%,}]"
  printf '%s' "$result"
}

motion_files=()
split_csv "$MOTION_FILES" motion_files
if (( ${#motion_files[@]} < 2 )); then
  echo "Multi-sequence DAgGER requires at least two MOTION_FILES" >&2
  exit 2
fi

contact_files=()
if [[ -n "$CONTACT_FILES" ]]; then
  split_csv "$CONTACT_FILES" contact_files
else
  for motion_file in "${motion_files[@]}"; do
    contact_file="${motion_file/\/converted_res\//\/contact_res\/}"
    [[ "$contact_file" != "$motion_file" ]] || {
      echo "Cannot infer contact file; motion is not under converted_res: $motion_file" >&2
      exit 2
    }
    contact_files+=("$contact_file")
  done
fi
if (( ${#motion_files[@]} != ${#contact_files[@]} )); then
  echo "CONTACT_FILES and MOTION_FILES must have the same number of entries" >&2
  exit 2
fi
for path in "$EXPERT_CHECKPOINT" "$OBJECT_URDF_FILE" "$OBJECT_POINTCLOUD_PATH" "$ROBOT_POINTCLOUD_PATH" "${motion_files[@]}" "${contact_files[@]}"; do
  [[ -e "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
if (( BC_PREFILL_STEPS > 0 )) || [[ -z "$STUDENT_CHECKPOINT" && "$DAGGER_NORMALIZER" == dataset ]]; then
  [[ -f "$OHM_DP3_DATA" ]] || { echo "Offline normalization/BC prefill requires dataset: $OHM_DP3_DATA" >&2; exit 1; }
fi
if [[ -n "$STUDENT_CHECKPOINT" && ! -e "$STUDENT_CHECKPOINT" ]]; then
  echo "Missing student checkpoint: $STUDENT_CHECKPOINT" >&2
  exit 1
fi
if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] || (( NUM_ENVS < ${#motion_files[@]} )); then
  echo "NUM_ENVS must be an integer >= number of motions (${#motion_files[@]})" >&2
  exit 2
fi

motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"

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
case "${SHUFFLE_SEQS,,}" in
  true|1|yes|y) SHUFFLE_SEQS_ARG=--shuffle-seqs ;;
  false|0|no|n) SHUFFLE_SEQS_ARG=--no-shuffle-seqs ;;
  *) echo "SHUFFLE_SEQS must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_D435_CAMERA,,}" in
  true|1|yes|y|on) USE_D435_CAMERA_TYRO=True; USE_D435_CAMERA_HYDRA=true ;;
  false|0|no|n|off) USE_D435_CAMERA_TYRO=False; USE_D435_CAMERA_HYDRA=false ;;
  *) echo "USE_D435_CAMERA must be true/false or 1/0" >&2; exit 2 ;;
esac

ARGS=(
  --expert-checkpoint "$EXPERT_CHECKPOINT"
  --student-config-name "$STUDENT_CONFIG_NAME"
  --output-dir "$OUTPUT_DIR"
  --num-envs "$NUM_ENVS"
  --num-workers "$NUM_WORKERS"
  "$SHUFFLE_SEQS_ARG"
  --num-epochs "$NUM_EPOCHS"
  --steps-per-epoch "$STEPS_PER_EPOCH"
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
  --object-pointcloud-path "$OBJECT_POINTCLOUD_PATH"
  --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH"
  --object-condition-timestep-offset "$OBJECT_CONDITION_TIMESTEP_OFFSET"
  --student-override "dagger_normalizer=$DAGGER_NORMALIZER"
  --student-override "camera.use_d435_camera=$USE_D435_CAMERA_HYDRA"
  --student-override "with_key_pose=${WITH_KEY_POSE,,}"
  --student-override "mask_vis_cond=${MASK_VIS_COND,,}"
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
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE"
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.scene.ego-pointcloud.use-d435-camera "$USE_D435_CAMERA_TYRO"
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal"
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal"
  --simulator.config.use-contact-match True
  --simulator.config.scene.ego-pointcloud.include-terrain False
  --simulator.config.scene.ego-pointcloud.include-hands True
  --simulator.config.scene.ego-pointcloud.include-foots False
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale "$OVERALL_NOISE_SCALE"
  --command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob 1.0
)

echo "OHM multi DAgGER: expert/RL=$EXPERT_CHECKPOINT STUDENT_CHECKPOINT=${STUDENT_CHECKPOINT:-<none>}"
echo "Student config: $STUDENT_CONFIG_NAME"
echo "D435 camera profile: $USE_D435_CAMERA_TYRO"
echo "Motions (${#motion_files[@]}): ${motion_files[*]}"
echo "Env assignment: env_id % ${#motion_files[@]}"
echo "Shuffle paired motion/contact order per collection epoch: $SHUFFLE_SEQS"
echo "Collection trajectory randomization / validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO"
echo "Collection reset-state overall_noise_scale: $OVERALL_NOISE_SCALE"
echo "Rollout mode: $ROLLOUT_MODE (expert_prob_start=$EXPERT_PROB_START expert_prob_end=$EXPERT_PROB_END decay=$EXPERT_PROB_DECAY keep_ratio=$KEEP_RATIO per worker)"
echo "BC prefill: $BC_PREFILL_STEPS transitions; dataset: $OHM_DP3_DATA"
echo "Training data mode: $DATA_MODE (independent of rollout mode: $ROLLOUT_MODE)"
echo "Online bootstrap before epoch 0: ${COLLECT_STEPS_BEFORE_TRAINING:-<disabled>} transitions"
if [[ ${USE_ACTUAL_CONDITION,,} =~ ^(true|1|yes|y)$ && ( "$ROLLOUT_MODE" == teacher_mix || "$ROLLOUT_MODE" == half_half ) ]]; then
  echo "Saved condition: keep_ratio=$KEEP_RATIO reference anchors; remaining envs use actual object(t+$OBJECT_CONDITION_TIMESTEP_OFFSET) @ matching pelvis"
else
  echo "Saved condition: $([[ ${USE_ACTUAL_CONDITION,,} =~ ^(true|1|yes|y)$ ]] && echo actual || echo reference) object(t+$OBJECT_CONDITION_TIMESTEP_OFFSET) @ matching pelvis(t+$OBJECT_CONDITION_TIMESTEP_OFFSET)"
fi
if [[ ${USE_ACTUAL_CONDITION,,} =~ ^(true|1|yes|y)$ ]]; then
  echo "Training contract: kept expert envs -> reference condition + teacher action; remaining envs -> actual/hindsight condition + executed action"
else
  echo "Training contract: Stage 1 reference/motion condition -> RL expert action"
fi
echo "Collection target per epoch: $STEPS_PER_EPOCH transitions; finish in-flight episodes after full_fill; train passes: $TRAIN_PASSES_PER_COLLECTION"
worker_base_steps=$((STEPS_PER_EPOCH / NUM_WORKERS))
worker_remainder_steps=$((STEPS_PER_EPOCH % NUM_WORKERS))
worker_target_summary=""
for ((worker_id = 0; worker_id < NUM_WORKERS; worker_id++)); do
  worker_target=$worker_base_steps
  if (( worker_id < worker_remainder_steps )); then
    worker_target=$((worker_target + 1))
  fi
  worker_target_summary+=" worker_$(printf '%02d' "$worker_id")=$worker_target"
done
echo "Per-worker epoch targets:${worker_target_summary} (global total=$STEPS_PER_EPOCH)"
echo "Completed episode minimum after alignment: ${MIN_EPISODE_LEN_TO_SAVE:-<student YAML>} transition(s); no budget truncation"
echo "Logging: $LOGGING_BACKEND (TensorBoard: $OUTPUT_DIR/tensorboard)"
echo "Training video: every $VIDEO_INTERVAL_EPOCHS epoch(s), $VIDEO_STEPS steps (0 disables)"
echo "Student eval: every $EVAL_INTERVAL_EPOCHS epoch(s), $EVAL_NUM_EPISODES episodes; eval video every $EVAL_VIDEO_INTERVAL_EPOCHS epoch(s)"
echo "Training device: $DEVICE (student/optimizer only; no main-process simulator)"
echo "Collection workers: $NUM_WORKERS (each has $NUM_ENVS envs; devices=${WORKER_DEVICES:-same as DEVICE})"
echo "Output: $OUTPUT_DIR"

python scripts/dagger/train_dagger.py "${ARGS[@]}" "${ENV_ARGS[@]}" "$@"
