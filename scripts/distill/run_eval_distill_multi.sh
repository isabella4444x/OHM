#!/usr/bin/env bash
set -euo pipefail

# Evaluate a student DP3 checkpoint on several reference sequences.
# No RL/expert checkpoint is used. This supports BC and DAgGER students.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"
if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

# CHECKPOINT="${CHECKPOINT:-logs/dp3/2026.08.04/15.19.48_train_ohm_dp3_ohm_processed/checkpoints/latest.ckpt}"
CHECKPOINT="${CHECKPOINT:-/root/OHM/logs/dagger/2026.08.12/16.42.12_largebox_dp3_multi_dagger/checkpoints/latest.ckpt}"
MOTION_FILES="${MOTION_FILES:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz,data/retargeting/converted_res/object_interaction/sub3_largebox_004_mj_w_obj.npz,data/retargeting/converted_res/object_interaction/sub3_largebox_005_mj_w_obj.npz}"
CONTACT_FILES="${CONTACT_FILES:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/largebox/largebox_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
NUM_ENVS="${NUM_ENVS:-32}"
NUM_EVAL_STEPS="${NUM_EVAL_STEPS:-500}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
HEADLESS="${HEADLESS:-True}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-cuda:0}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-False}"
VALIDATE_TRAJECTORY="${VALIDATE_TRAJECTORY:-$RANDOMIZE_TRAJECTORY}"
USE_VIS_TRAJ="${USE_VIS_TRAJ:-False}"
# ``RANDOMIZATION_MODE`` controls simulator startup/runtime randomization. It
# is intentionally independent from reset-state noise: eval keeps the motion
# command's configured initial pose noise unless explicitly overridden.
INITIAL_NOISE_SCALE="${INITIAL_NOISE_SCALE:-1.0}"
RANDOMIZE_ROBOT_INITIAL_POSE="${RANDOMIZE_ROBOT_INITIAL_POSE:-True}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"
CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
DATASET_NAME="${DATASET_NAME:-sub3_largebox_003_004_005_multi_w_hands_contact_traj_dr}"
export OHM_DP3_DATA="${OHM_DP3_DATA:-$PROJECT_ROOT/data/collect/processed/$DATASET_NAME/data.tar}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-}"
WITH_BASE="${WITH_BASE:-}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-500}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-1}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.5,-2.5,1.4}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0.0,0.0,0.6}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_TRACKING_BODY="${VIDEO_TRACKING_BODY:-pelvis}"
VIDEO_CAMERA_SMOOTHING="${VIDEO_CAMERA_SMOOTHING:-0.0}"
METRICS_JSON="${METRICS_JSON:-}"
DISTRIBUTION_DUMP_NPZ="${DISTRIBUTION_DUMP_NPZ:-}"
TEMPORAL_TRACE_JSON="${TEMPORAL_TRACE_JSON:-}"

split_csv() {
  local csv="$1" name="$2"; local -n out="$name"; out=()
  IFS=',' read -r -a vals <<< "$csv"
  for value in "${vals[@]}"; do
    [[ -n "$value" ]] || { echo "Empty path in list" >&2; exit 2; }
    out+=("$value")
  done
}
pylist() {
  local out="[" value
  for value in "$@"; do
    [[ "$value" != *"'"* && "$value" != *'\\'* ]] || { echo "Unsafe path: $value" >&2; exit 2; }
    out+="'$value',"
  done
  printf '%s]' "${out%,}"
}
bool() {
  case "${1,,}" in true|1|yes|y|on) echo True;; false|0|no|n|off) echo False;; *) echo "Invalid boolean: $1" >&2; exit 2;; esac
}

motion_files=(); split_csv "$MOTION_FILES" motion_files
(( ${#motion_files[@]} >= 2 )) || { echo "Need at least two MOTION_FILES" >&2; exit 2; }
contact_files=()
if [[ -n "$CONTACT_FILES" ]]; then split_csv "$CONTACT_FILES" contact_files
else
  for motion in "${motion_files[@]}"; do
    contact="${motion/converted_res/contact_res}"
    [[ "$contact" != "$motion" ]] || { echo "Cannot infer contact file: $motion" >&2; exit 2; }
    contact_files+=("$contact")
  done
fi
(( ${#contact_files[@]} == ${#motion_files[@]} )) || { echo "MOTION_FILES/CONTACT_FILES mismatch" >&2; exit 2; }
[[ -f "$CHECKPOINT" ]] || { echo "Missing student checkpoint: $CHECKPOINT" >&2; exit 1; }
for path in "$OBJECT_URDF_FILE" "$OBJECT_POINTCLOUD_PATH" "$ROBOT_POINTCLOUD_PATH" "${motion_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

CONTACT_ARGS=(--simulator.config.use-contact-match False)
if [[ "$(bool "$CONTACT_ENABLED")" == True ]]; then
  for path in "${contact_files[@]}"; do [[ -f "$path" ]] || { echo "Missing contact file: $path" >&2; exit 1; }; done
  CONTACT_ARGS=(--simulator.config.use-contact-match True
    --command.setup-terms.motion-command.params.motion-config.contact-files "$(pylist "${contact_files[@]}")")
fi
[[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] && (( NUM_ENVS >= ${#motion_files[@]} )) || { echo "NUM_ENVS too small" >&2; exit 2; }
RANDOMIZE_TRAJECTORY_TYRO="$(bool "$RANDOMIZE_TRAJECTORY")"
VALIDATE_TRAJECTORY_TYRO="$(bool "$VALIDATE_TRAJECTORY")"
USE_VIS_TRAJ_TYRO="$(bool "$USE_VIS_TRAJ")"
HEADLESS_TYRO="$(bool "$HEADLESS")"
[[ "$RANDOMIZE_TRAJECTORY_TYRO" == True && "$VALIDATE_TRAJECTORY_TYRO" != True ]] && { echo "Randomized eval requires validation" >&2; exit 2; }
[[ "$HEADLESS_TYRO" == True ]] && export HEADLESS=1 || export HEADLESS=0

case "${RANDOMIZATION_MODE,,}" in
  none)
    RANDOMIZATION_MODE=none
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    ;;
  object)
    RANDOMIZATION_MODE=object
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    ;;
  both)
    RANDOMIZATION_MODE=both
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    ;;
  robot_init)
    RANDOMIZATION_MODE=robot_init
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    ;;
  *) echo "Invalid RANDOMIZATION_MODE" >&2; exit 2 ;;
esac
RANDOMIZATION_ARGS=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale "$INITIAL_NOISE_SCALE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)
ACTION_ARGS=()
case "${USE_DELTA_ACTION,,}" in "") ;; true|1|yes|y|on) ACTION_ARGS+=(--use-delta-action) ;; false|0|no|n|off) ACTION_ARGS+=(--no-use-delta-action) ;; *) echo "Invalid USE_DELTA_ACTION" >&2; exit 2;; esac
BASE_ARGS=()
[[ -n "$WITH_BASE" ]] && BASE_ARGS+=(--with-base "$(bool "$WITH_BASE")")
[[ -n "$RELATIVE_POSE_TO_BASE" ]] && BASE_ARGS+=(--relative-pose-to-base "$(bool "$RELATIVE_POSE_TO_BASE")")
[[ -z "$OUTPUT_DIR" ]] && OUTPUT_DIR="$(dirname "$(dirname "$CHECKPOINT")")/eval_rollout_multi_$(basename "${CHECKPOINT%.ckpt}")"

ARGS=(--checkpoint "$CHECKPOINT" --num-envs "$NUM_ENVS" --num-eval-steps "$NUM_EVAL_STEPS" --no-terminate
  --seed "$SEED" --randomization-mode "$RANDOMIZATION_MODE"
  --video-length "$VIDEO_LENGTH" --video-interval "$VIDEO_INTERVAL"
  --video-width "$VIDEO_WIDTH" --video-height "$VIDEO_HEIGHT"
  --video-camera-mode "$VIDEO_CAMERA_MODE"
  --video-camera-offset "$VIDEO_CAMERA_OFFSET"
  --video-camera-target-offset "$VIDEO_CAMERA_TARGET_OFFSET"
  --video-camera-position "$VIDEO_CAMERA_POS"
  --video-camera-target "$VIDEO_CAMERA_TARGET"
  --video-tracking-body "$VIDEO_TRACKING_BODY"
  --video-camera-smoothing "$VIDEO_CAMERA_SMOOTHING"
  --object-pointcloud-path "$OBJECT_POINTCLOUD_PATH"
  --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH")
[[ "${VIDEO_ENABLED,,}" == true || "${VIDEO_ENABLED,,}" == 1 ]] && ARGS+=(--video)
[[ -n "$DEVICE" ]] && ARGS+=(--device "$DEVICE")
[[ -n "$METRICS_JSON" ]] && ARGS+=(--metrics-json "$METRICS_JSON")
[[ -n "$DISTRIBUTION_DUMP_NPZ" ]] && ARGS+=(--distribution-dump-npz "$DISTRIBUTION_DUMP_NPZ")
[[ -n "$TEMPORAL_TRACE_JSON" ]] && ARGS+=(--temporal-trace-json "$TEMPORAL_TRACE_JSON")
ARGS+=("${ACTION_ARGS[@]}" "${BASE_ARGS[@]}")
motion_literal="$(pylist "${motion_files[@]}")"
ENV_ARGS=("exp:g1-29dof-wbt-w-object" "logger:disabled" "simulator.config.viewer.camera:fixed-camera-config" "$RANDOMIZATION_PRESET"
  --env-class ohm.rl.envs.wbt.wbt_manager_multi.WholeBodyTrackingManagerMulti
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE" --training.num-envs "$NUM_ENVS"
  --training.headless "$HEADLESS_TYRO" --training.seed "$SEED" --training.export-onnx False
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.scene.ego-pointcloud.include-terrain False
  --simulator.config.scene.ego-pointcloud.include-hands True
  --simulator.config.scene.ego-pointcloud.include-foots False
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_literal"
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.use-vis-traj "$USE_VIS_TRAJ_TYRO"
  --command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob "$START_AT_TIMESTEP_ZERO_PROB"
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction 0.05
  "${RANDOMIZATION_ARGS[@]}"
  "${CONTACT_ARGS[@]}")

echo "Evaluating student only (no RL expert)"
echo "Student: $CHECKPOINT"
echo "Motions (${#motion_files[@]}), assignment: env_id % ${#motion_files[@]}"
echo "Envs/steps: $NUM_ENVS/$NUM_EVAL_STEPS; output: $OUTPUT_DIR"
python scripts/distill/eval_distill.py "${ARGS[@]}" --output-dir "$OUTPUT_DIR" "${ENV_ARGS[@]}" "$@"
