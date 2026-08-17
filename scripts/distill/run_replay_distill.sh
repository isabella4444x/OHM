#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

case "$(uname -s)" in
  Linux*) ;;
  Darwin*) echo "Error: Mac OS is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  CYGWIN*|MINGW*) echo "Error: Windows is not supported. This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
  *) echo "Error: Unsupported operating system: $(uname -s). This script requires Ubuntu/Linux for IsaacSim." >&2; exit 1 ;;
esac

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
ACTION_PRESET_ARGS=()
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    USE_DELTA_ACTION=True
    DEFAULT_DATASET_NAME=sub3_largebox_003_w_hands_contact_traj_dr_delta
    DELTA_ACTION_CLI=--use-delta-action
    ACTION_PRESET_ARGS+=(action:g1-29dof-joint-pos-delta)
    ;;
  false|0|no|n)
    USE_DELTA_ACTION=False
    DEFAULT_DATASET_NAME=sub3_largebox_003_w_hands_contact_traj_dr
    DELTA_ACTION_CLI=--no-use-delta-action
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
DATASET_NAME="${DATASET_NAME:-$DEFAULT_DATASET_NAME}"
DATA="${DATA:-data/collect/processed/$DATASET_NAME/data.tar}"
TRAJ_IDX="${TRAJ_IDX:-10}"
NUM_STEPS="${NUM_STEPS:-}"
DEVICE="${DEVICE:-}"
METRICS_JSON="${METRICS_JSON:-}"
USE_PC="${USE_PC:-True}"
REPLAY_MODE="${REPLAY_MODE:-state}"
STATE_REANCHOR_INTERVAL="${STATE_REANCHOR_INTERVAL:-1}"
DELTA_REPLAY_MODE="${DELTA_REPLAY_MODE:-recorded-target}"
DISABLE_TERMINATION="${DISABLE_TERMINATION:-True}"
LOG_INTERVAL="${LOG_INTERVAL:-10}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_DIR="${VIDEO_DIR:-data/collect/processed/replay_videos}"
VIDEO_LENGTH="${VIDEO_LENGTH:-}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_MODE="${VIDEO_CAMERA_MODE:-fixed}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"
VIDEO_CAMERA_OFFSET="${VIDEO_CAMERA_OFFSET:-2.0,2.0,1.0}"
VIDEO_CAMERA_TARGET_OFFSET="${VIDEO_CAMERA_TARGET_OFFSET:-0.0,0.0,0.3}"
VIDEO_TRACKING_BODY="${VIDEO_TRACKING_BODY:-auto}"
VIDEO_CAMERA_SMOOTHING="${VIDEO_CAMERA_SMOOTHING:-0.95}"
VISUALIZE_CONDITION_PC="${VISUALIZE_CONDITION_PC:-False}"
CONDITION_PC_POINT_RADIUS="${CONDITION_PC_POINT_RADIUS:-0.006}"

EXP_PRESET="${EXP_PRESET:-exp:g1-29dof-wbt-w-object}"
LOGGER_PRESET="${LOGGER_PRESET:-logger:disabled}"
VIEWER_CAMERA_PRESET="${VIEWER_CAMERA_PRESET:-simulator.config.viewer.camera:fixed-camera-config}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-none}"
CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz}"
CONTACT_FILE="${CONTACT_FILE:-}"
HIDE_SOURCE_TEMPLATE_INFO="${HIDE_SOURCE_TEMPLATE_INFO:-False}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"
NUM_ENVS="${NUM_ENVS:-1}"
HEADLESS="${HEADLESS:-True}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
VIEWER_ENABLE_TRACKING="${VIEWER_ENABLE_TRACKING:-True}"
VIEWER_CAMERA_POS="${VIEWER_CAMERA_POS:-$VIDEO_CAMERA_POS}"
VIEWER_CAMERA_TARGET="${VIEWER_CAMERA_TARGET:-$VIDEO_CAMERA_TARGET}"
INIT_AT_RANDOM_EP_LEN="${INIT_AT_RANDOM_EP_LEN:-False}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.9,1.1)}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

case "${HEADLESS,,}" in
  true|1|yes|y)
    HEADLESS_TYRO=True
    export HEADLESS=1
    ;;
  false|0|no|n)
    HEADLESS_TYRO=False
    export HEADLESS=0
    ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

bool_flag() {
  local value="${1,,}"
  local flag="$2"
  local no_flag="$3"
  case "$value" in
    true|1|yes|y) printf '%s\0' "$flag" ;;
    false|0|no|n) printf '%s\0' "$no_flag" ;;
    *) echo "Boolean value for $flag must be true/false or 1/0, got '$1'" >&2; exit 2 ;;
  esac
}

validate_vec3() {
  local name="$1"
  local value="$2"
  [[ "$(awk -F',' '{print NF}' <<< "$value")" -eq 3 ]] || { echo "Invalid $name: must be 3 comma-separated numbers" >&2; exit 2; }
}

for path in "$DATA" "$MOTION_FILE" "$OBJECT_URDF_FILE"; do
  [[ -e "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
validate_vec3 VIDEO_CAMERA_POS "$VIDEO_CAMERA_POS"
validate_vec3 VIDEO_CAMERA_TARGET "$VIDEO_CAMERA_TARGET"
validate_vec3 VIEWER_CAMERA_POS "$VIEWER_CAMERA_POS"
validate_vec3 VIEWER_CAMERA_TARGET "$VIEWER_CAMERA_TARGET"
if [[ "$VIDEO_CAMERA_MODE" == "tracking" ]]; then
  validate_vec3 VIDEO_CAMERA_OFFSET "$VIDEO_CAMERA_OFFSET"
  validate_vec3 VIDEO_CAMERA_TARGET_OFFSET "$VIDEO_CAMERA_TARGET_OFFSET"
elif [[ "$VIDEO_CAMERA_MODE" != "fixed" ]]; then
  echo "VIDEO_CAMERA_MODE must be fixed or tracking" >&2
  exit 2
fi

REPLAY_FLAGS=()
while IFS= read -r -d '' item; do REPLAY_FLAGS+=("$item"); done < <(bool_flag "$USE_PC" "--use-pc" "--no-use-pc")
while IFS= read -r -d '' item; do REPLAY_FLAGS+=("$item"); done < <(
  bool_flag "$DISABLE_TERMINATION" "--disable-termination" "--no-disable-termination"
)
if [[ -n "$NUM_STEPS" ]]; then
  [[ "$NUM_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_STEPS must be a positive integer" >&2; exit 2; }
  REPLAY_FLAGS+=(--num-steps "$NUM_STEPS")
fi
if [[ -n "$VIDEO_LENGTH" ]]; then
  [[ "$VIDEO_LENGTH" =~ ^[1-9][0-9]*$ ]] || { echo "VIDEO_LENGTH must be a positive integer" >&2; exit 2; }
  REPLAY_FLAGS+=(--video-length "$VIDEO_LENGTH")
fi
[[ "$STATE_REANCHOR_INTERVAL" =~ ^[0-9]+$ ]] || {
  echo "STATE_REANCHOR_INTERVAL must be a non-negative integer" >&2
  exit 2
}
case "$DELTA_REPLAY_MODE" in
  recorded-target|recorded-delta) ;;
  *) echo "DELTA_REPLAY_MODE must be recorded-target or recorded-delta" >&2; exit 2 ;;
esac
REPLAY_FLAGS+=(
  --replay-mode "$REPLAY_MODE"
  --state-reanchor-interval "$STATE_REANCHOR_INTERVAL"
  --delta-replay-mode "$DELTA_REPLAY_MODE"
  "$DELTA_ACTION_CLI"
)
if [[ "${RANDOMIZATION_MODE,,}" == "none" ]]; then
  REPLAY_FLAGS+=(--disable-randomization)
else
  REPLAY_FLAGS+=(--no-disable-randomization)
fi
if [[ "${VIDEO_ENABLED,,}" == "true" || "$VIDEO_ENABLED" == "1" ]]; then
  REPLAY_FLAGS+=(--video --video-dir "$VIDEO_DIR")
fi
case "${VISUALIZE_CONDITION_PC,,}" in
  true|1|yes|y)
    REPLAY_FLAGS+=(--visualize-condition-pc --condition-pc-point-radius "$CONDITION_PC_POINT_RADIUS")
    ;;
  false|0|no|n) ;;
  *) echo "VISUALIZE_CONDITION_PC must be true/false or 1/0" >&2; exit 2 ;;
esac
[[ -n "$DEVICE" ]] && REPLAY_FLAGS+=(--device "$DEVICE")
[[ -n "$METRICS_JSON" ]] && REPLAY_FLAGS+=(--metrics-json "$METRICS_JSON")

variant_args=()
case "${CONTACT_ENABLED,,}" in
  true|1)
    if [[ -z "$CONTACT_FILE" ]]; then
      CONTACT_FILE="${MOTION_FILE/\/converted_res\//\/contact_res\/}"
      [[ "$CONTACT_FILE" != "$MOTION_FILE" ]] || {
        echo "Cannot infer CONTACT_FILE because MOTION_FILE is not under converted_res" >&2
        exit 2
      }
    fi
    python - "$MOTION_FILE" "$CONTACT_FILE" <<'CHECK_CONTACT'
import sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=False) as motion, np.load(sys.argv[2], allow_pickle=False) as data:
    if "contact" not in data or data["contact"].shape[1:] != (15, 2):
        raise SystemExit(
            "Contact file has no canonical desired-contact labels [T, 15, 2]. "
            "Run scripts/retarget/run_process_contact.sh first."
        )
    if data["contact"].shape[0] != motion["joint_pos"].shape[0]:
        raise SystemExit("Motion/contact frame counts do not match")
CHECK_CONTACT
    variant_args+=(
      --simulator.config.use-contact-match True
      --command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE"
    )
    ;;
  false|0) ;;
  *) echo "CONTACT_ENABLED must be true/false or 1/0" >&2; exit 2 ;;
esac

case "$RANDOMIZATION_MODE" in
  none)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=False
    ;;
  object|both)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    [[ "$RANDOMIZATION_MODE" == both ]] && RANDOMIZE_ROBOT_INITIAL_POSE=True || RANDOMIZE_ROBOT_INITIAL_POSE=False
    variant_args+=(
      --randomization.setup-terms.scale-object-rigid-body-mass-startup.params.object-mass-scale-range "$OBJECT_MASS_SCALE_RANGE"
      --randomization.setup-terms.scale-object-rigid-body-friction-startup.params.object-friction-scale-range "$OBJECT_FRICTION_SCALE_RANGE"
      --simulator.config.randomize-object-scale True
      --simulator.config.object-scale-range.x "$OBJECT_SCALE_RANGE"
      --simulator.config.object-scale-range.y "$OBJECT_SCALE_RANGE"
      --simulator.config.object-scale-range.z "$OBJECT_SCALE_RANGE"
      --simulator.config.scene.replicate-physics False
    )
    ;;
  robot_init)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=True
    ;;
  *) echo "RANDOMIZATION_MODE must be none, object, robot_init, or both" >&2; exit 2 ;;
esac

variant_args+=(
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0.0
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)

ENV_ARGS=(
  "$EXP_PRESET"
  "$LOGGER_PRESET"
  "$VIEWER_CAMERA_PRESET"
  "$RANDOMIZATION_PRESET"
  "${ACTION_PRESET_ARGS[@]}"
  --robot.object.object_urdf_path "$OBJECT_URDF_FILE"
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE"
  --training.num-envs "$NUM_ENVS"
  --training.headless "$HEADLESS_TYRO"
  --training.export-onnx False
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING"
  --simulator.config.viewer.enable-tracking "$VIEWER_ENABLE_TRACKING"
  --simulator.config.viewer.camera.position "[$VIEWER_CAMERA_POS]"
  --simulator.config.viewer.camera.target "[$VIEWER_CAMERA_TARGET]"
  --algo.config.init-at-random-ep-len "$INIT_AT_RANDOM_EP_LEN"
  --logger.video.enabled "$VIDEO_ENABLED"
  --logger.video.interval 1
  --logger.video.width "$VIDEO_WIDTH"
  --logger.video.height "$VIDEO_HEIGHT"
  --logger.video.upload-to-wandb False
  "${variant_args[@]}"
)

echo "Replaying OHM processed distill data..."
echo "Dataset name: $DATASET_NAME"
echo "Data: $DATA"
echo "Action mode: $([[ "$USE_DELTA_ACTION" == True ]] && echo joint_position_delta_action || echo absolute_action)"
echo "Trajectory: $TRAJ_IDX; steps: ${NUM_STEPS:-all recorded frames}; envs: $NUM_ENVS; headless: $HEADLESS_TYRO"
case "${HIDE_SOURCE_TEMPLATE_INFO,,}" in
  true|1|yes|y) HIDE_SOURCE_TEMPLATE_INFO_ENABLED=true ;;
  false|0|no|n) HIDE_SOURCE_TEMPLATE_INFO_ENABLED=false ;;
  *) echo "HIDE_SOURCE_TEMPLATE_INFO must be true/false or 1/0" >&2; exit 2 ;;
esac
if [[ "$HIDE_SOURCE_TEMPLATE_INFO_ENABLED" != true ]]; then
  echo "Motion file: $MOTION_FILE"
fi
echo "Object URDF: $OBJECT_URDF_FILE"
if [[ "$HIDE_SOURCE_TEMPLATE_INFO_ENABLED" == true ]]; then
  echo "Contact enabled: $CONTACT_ENABLED"
else
  echo "Contact enabled: $CONTACT_ENABLED${CONTACT_FILE:+; contact file: $CONTACT_FILE}"
fi
echo "Randomization mode: $RANDOMIZATION_MODE"
echo "Processed trajectory randomization: inferred from processed dataset metadata"
echo "Use PC env: $USE_PC; replay mode: $REPLAY_MODE"
echo "Condition-PC comparison: $VISUALIZE_CONDITION_PC (radius=$CONDITION_PC_POINT_RADIUS)"
if [[ "$REPLAY_MODE" == "action" && "$STATE_REANCHOR_INTERVAL" -gt 0 ]]; then
  echo "Action replay: recorded-state re-anchor every $STATE_REANCHOR_INTERVAL frame(s)"
elif [[ "$REPLAY_MODE" == "action" ]]; then
  echo "Action replay: fully open-loop (contact/dynamics drift may accumulate)"
fi
echo "Termination disabled: $DISABLE_TERMINATION"
if [[ "$USE_DELTA_ACTION" == True ]]; then
  echo "Delta replay mode: $DELTA_REPLAY_MODE"
fi
echo "Viewer camera: pos=$VIEWER_CAMERA_POS target=$VIEWER_CAMERA_TARGET tracking=$VIEWER_ENABLE_TRACKING"
echo "Video: $VIDEO_ENABLED; length=${VIDEO_LENGTH:-auto}; dir=$VIDEO_DIR; camera=$VIDEO_CAMERA_MODE pos=$VIDEO_CAMERA_POS target=$VIDEO_CAMERA_TARGET offset=$VIDEO_CAMERA_OFFSET target_offset=$VIDEO_CAMERA_TARGET_OFFSET"

python scripts/distill/replay_distill_data.py \
  --data "$DATA" \
  --traj-idx "$TRAJ_IDX" \
  --log-interval "$LOG_INTERVAL" \
  --video-width "$VIDEO_WIDTH" \
  --video-height "$VIDEO_HEIGHT" \
  --video-camera-mode "$VIDEO_CAMERA_MODE" \
  --video-camera-position "$VIDEO_CAMERA_POS" \
  --video-camera-target "$VIDEO_CAMERA_TARGET" \
  --video-camera-offset "$VIDEO_CAMERA_OFFSET" \
  --video-camera-target-offset "$VIDEO_CAMERA_TARGET_OFFSET" \
  --video-tracking-body "$VIDEO_TRACKING_BODY" \
  --video-camera-smoothing "$VIDEO_CAMERA_SMOOTHING" \
  "${REPLAY_FLAGS[@]}" \
  "${ENV_ARGS[@]}" \
  "$@"
