#!/usr/bin/env bash
set -euo pipefail

# Standalone multi-sequence WBT collector. This file intentionally does not
# source or execute another collection shell script.

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [ -h "$SOURCE" ]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  # hssim's CUDA activation hook appends to this variable and is not safe
  # under `set -u` when entered from a clean non-interactive shell.
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

CHECKPOINT="${CHECKPOINT:-logs/rl/WholeBodyTracking/20260824_063716-g1_29dof_wbt_largebox_multi_10seq_traj_dr-locomotion/model_08000.pt}"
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
MOTION_FILES="${MOTION_FILES:-$DEFAULT_MOTION_FILES}"
CONTACT_FILES="${CONTACT_FILES:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-assets/objects/largebox/largebox.urdf}"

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
    if [[ "$value" == *"'"* || "$value" == *'\'* ]]; then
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
  echo "Multi-sequence collection requires at least two MOTION_FILES" >&2
  exit 2
fi
contact_files=()
if [[ -n "$CONTACT_FILES" ]]; then
  split_csv "$CONTACT_FILES" contact_files
else
  for motion_file in "${motion_files[@]}"; do
    contact_file="${motion_file/\/converted_res\//\/contact_res\/}"
    if [[ "$contact_file" == "$motion_file" ]]; then
      echo "Cannot infer contact file; motion is not under converted_res: $motion_file" >&2
      exit 2
    fi
    contact_files+=("$contact_file")
  done
fi
if (( ${#motion_files[@]} != ${#contact_files[@]} )); then
  echo "CONTACT_FILES and MOTION_FILES must have the same number of entries" >&2
  exit 2
fi
for path in "$CHECKPOINT" "$OBJECT_URDF_FILE" "${motion_files[@]}" "${contact_files[@]}"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
motion_files_literal="$(python_string_list "${motion_files[@]}")"
contact_files_literal="$(python_string_list "${contact_files[@]}")"
MOTION_FILE="${motion_files[0]}"
CONTACT_FILE="${contact_files[0]}"
CONTACT_ENABLED="${CONTACT_ENABLED:-True}"
RANDOMIZATION_MODE="${RANDOMIZATION_MODE:-both}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-1.0}"
MIN_LEN_RATIO="${MIN_LEN_RATIO:-0.3}"

# This is intentionally explicit and defaults to the legacy collection mode.
# Set RANDOMIZE_TRAJECTORY=True to collect diverse, fully validated references.
RANDOMIZE_TRAJECTORY="${RANDOMIZE_TRAJECTORY:-True}"
if [[ -z "${VALIDATE_TRAJECTORY+x}" ]]; then
  VALIDATE_TRAJECTORY="$RANDOMIZE_TRAJECTORY"
fi
USE_VIS_TRAJ="${USE_VIS_TRAJ:-False}"
TRAJECTORY_GLOBAL_ROTATION_RANGE="${TRAJECTORY_GLOBAL_ROTATION_RANGE:-0.05}"
TRAJECTORY_GLOBAL_TRANSLATION_RANGE="${TRAJECTORY_GLOBAL_TRANSLATION_RANGE:-[0.02,0.02,0.0]}"
TRAJECTORY_ROTATION_RANGE="${TRAJECTORY_ROTATION_RANGE:-0.1}"
TRAJECTORY_TRANSLATION_RANGE="${TRAJECTORY_TRANSLATION_RANGE:-[0.04,0.04,0.0]}"
TRAJECTORY_ROOT_ROTATION_RANGE="${TRAJECTORY_ROOT_ROTATION_RANGE:-0.015}"
TRAJECTORY_ROOT_TRANSLATION_RANGE="${TRAJECTORY_ROOT_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
TRAJECTORY_ANKLE_ROTATION_RANGE="${TRAJECTORY_ANKLE_ROTATION_RANGE:-0.015}"
TRAJECTORY_ANKLE_TRANSLATION_RANGE="${TRAJECTORY_ANKLE_TRANSLATION_RANGE:-[0.005,0.005,0.0]}"
TRAJECTORY_VALIDATION_THRESHOLD="${TRAJECTORY_VALIDATION_THRESHOLD:-0.08}"
TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD:-0.05}"
TRAJECTORY_MAX_VALIDATION_ATTEMPTS="${TRAJECTORY_MAX_VALIDATION_ATTEMPTS:-3}"
TRAJECTORY_VALIDATION_IK_ITERATIONS="${TRAJECTORY_VALIDATION_IK_ITERATIONS:-8}"
TRAJECTORY_VALIDATION_IK_DAMPING="${TRAJECTORY_VALIDATION_IK_DAMPING:-0.05}"
TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD:-0.2}"
TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD="${TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD:-0.15}"
TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT="${TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT:-0.25}"
TRAJECTORY_VALIDATION_POSTURE_GAIN="${TRAJECTORY_VALIDATION_POSTURE_GAIN:-0.1}"
TRAJECTORY_ORIGINAL_REFERENCE_FRACTION="${TRAJECTORY_ORIGINAL_REFERENCE_FRACTION:-0.05}"

OBJECT_SCALE_RANGE="${OBJECT_SCALE_RANGE:-(0.9,1.1)}"
OBJECT_MASS_SCALE_RANGE="${OBJECT_MASS_SCALE_RANGE:-[0.9,1.1]}"
OBJECT_FRICTION_SCALE_RANGE="${OBJECT_FRICTION_SCALE_RANGE:-[0.8,1.2]}"
ROBOT_POSITION_NOISE="${ROBOT_POSITION_NOISE:-[0.01,0.01,0.01]}"
ROBOT_POSITION_NOISE_LIMIT="${ROBOT_POSITION_NOISE_LIMIT:-[0.03,0.03,0.03]}"
ROBOT_ROTATION_NOISE="${ROBOT_ROTATION_NOISE:-0.03}"
ROBOT_ROTATION_NOISE_LIMIT="${ROBOT_ROTATION_NOISE_LIMIT:-0.1}"

case "${RANDOMIZE_TRAJECTORY,,}" in
  true|1|yes|y|on) ;;
  false|0|no|n|off) ;;
  *) echo "RANDOMIZE_TRAJECTORY must be true/false or 1/0" >&2; exit 2 ;;
esac
DATASET_NAME="${DATASET_NAME:-test_sub7_8_largebox_10trajs_multi_w_hands_contact_traj_dr_dynamics_d435_213x120_norm2m}"
OUTPUT_DIR="${OUTPUT_DIR:-data/collect/raw/$DATASET_NAME}"
TOTAL_STEPS="${TOTAL_STEPS:-8000}"
MAX_SIM_STEPS="${MAX_SIM_STEPS:-}"
NUM_ENVS="${NUM_ENVS:-50}"
HEADLESS="${HEADLESS:-True}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-}"
COLLECT_CAMERA_TIMESERIES="${COLLECT_CAMERA_TIMESERIES:-False}"
COLLECT_OBSERVATION_POINTCLOUD="${COLLECT_OBSERVATION_POINTCLOUD:-True}"
USE_DEPTH="${USE_DEPTH:-True}"
DEPTH_STORAGE_SOURCE="${DEPTH_STORAGE_SOURCE:-${DEPTH_SOURCE:-noised}}"
DEPTH_NORMALIZATION_MAX_M="${DEPTH_NORMALIZATION_MAX_M:-2.0}"
COLLECT_DEBUG_CHANNELS="${COLLECT_DEBUG_CHANNELS:-False}"
ANONYMIZE_SOURCE_ROUTING="${ANONYMIZE_SOURCE_ROUTING:-True}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
SAVE_EGO_CAMERA_SAMPLED_FRAMES="${SAVE_EGO_CAMERA_SAMPLED_FRAMES:-True}"
EGO_CAMERA_SAMPLE_INTERVAL="${EGO_CAMERA_SAMPLE_INTERVAL:-10}"
EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX="${EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX:-0}"
INCLUDE_TERRAIN="${INCLUDE_TERRAIN:-${USE_TERRAIN:-False}}"
USE_D435_CAMERA="${USE_D435_CAMERA:-True}"
CAMERA_EXTRINSICS_RANDOMIZATION="${CAMERA_EXTRINSICS_RANDOMIZATION:-False}"
CAMERA_EXTRINSICS_POSITION_RANGE="${CAMERA_EXTRINSICS_POSITION_RANGE:-[0.01,0.05,0.01]}"
CAMERA_EXTRINSICS_ROTATION_RANGE="${CAMERA_EXTRINSICS_ROTATION_RANGE:-[0.05,0.1,0.05]}"
INCLUDE_ROBOT_ALL="${INCLUDE_ROBOT_ALL:-True}"
INCLUDE_HANDS="${INCLUDE_HANDS:-True}"
INCLUDE_FOOTS="${INCLUDE_FOOTS:-False}"

case "${INCLUDE_TERRAIN,,}" in
  true|1|yes|y|false|0|no|n) ;;
  *) echo "INCLUDE_TERRAIN must be true/false or 1/0" >&2; exit 2 ;;
esac
NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-2048}"
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-150}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-2000}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"

if ! [[ "$NUM_ENVS" =~ ^[1-9][0-9]*$ ]] || (( NUM_ENVS < ${#motion_files[@]} )); then
  echo "NUM_ENVS must be an integer >= number of motions (${#motion_files[@]})" >&2
  exit 2
fi

case "${HEADLESS,,}" in
  true|1) HEADLESS_TYRO=True; export HEADLESS=1 ;;
  false|0) HEADLESS_TYRO=False; export HEADLESS=0 ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

for value_name in TOTAL_STEPS NUM_OBSERVATION_POINTS VIDEO_LENGTH VIDEO_INTERVAL EGO_CAMERA_SAMPLE_INTERVAL; do
  value="${!value_name}"
  if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$value_name must be a positive integer, got '$value'" >&2
    exit 2
  fi
done
if [[ -n "$MAX_SIM_STEPS" ]] && ! [[ "$MAX_SIM_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_SIM_STEPS must be empty or a positive integer" >&2
  exit 2
fi
case "${DEPTH_STORAGE_SOURCE,,}" in
  raw|noised) DEPTH_STORAGE_SOURCE="${DEPTH_STORAGE_SOURCE,,}" ;;
  *) echo "DEPTH_STORAGE_SOURCE must be raw or noised" >&2; exit 2 ;;
esac
python - "$DEPTH_NORMALIZATION_MAX_M" <<'PY'
import math
import sys

try:
    value = float(sys.argv[1])
except ValueError as exc:
    raise SystemExit("DEPTH_NORMALIZATION_MAX_M must be a positive number") from exc
if not math.isfinite(value) or value <= 0:
    raise SystemExit("DEPTH_NORMALIZATION_MAX_M must be a positive number")
PY
if ! [[ "$EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX" =~ ^[0-9]+$ ]]; then
  echo "EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX must be a non-negative integer" >&2
  exit 2
fi
python - "$START_AT_TIMESTEP_ZERO_PROB" "$MIN_LEN_RATIO" <<'PY'
import math
import sys

for name, text in zip(("START_AT_TIMESTEP_ZERO_PROB", "MIN_LEN_RATIO"), sys.argv[1:], strict=True):
    try:
        value = float(text)
    except ValueError as exc:
        raise SystemExit(f"{name} must be a number in [0, 1], got {text!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise SystemExit(f"{name} must be in [0, 1], got {text!r}")
PY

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

normalize_bool_tyro() {
  case "${1,,}" in
    true|1|yes|y|on) echo True ;;
    false|0|no|n|off) echo False ;;
    *) echo "Expected a boolean value, got '$1'" >&2; return 2 ;;
  esac
}

RANDOMIZE_TRAJECTORY_TYRO="$(normalize_bool_tyro "$RANDOMIZE_TRAJECTORY")"
VALIDATE_TRAJECTORY_TYRO="$(normalize_bool_tyro "$VALIDATE_TRAJECTORY")"
USE_VIS_TRAJ_TYRO="$(normalize_bool_tyro "$USE_VIS_TRAJ")"
CONTACT_ENABLED_TYRO="$(normalize_bool_tyro "$CONTACT_ENABLED")"
USE_D435_CAMERA_TYRO="$(normalize_bool_tyro "$USE_D435_CAMERA")"
CAMERA_EXTRINSICS_RANDOMIZATION_TYRO="$(normalize_bool_tyro "$CAMERA_EXTRINSICS_RANDOMIZATION")"
INCLUDE_ROBOT_ALL_TYRO="$(normalize_bool_tyro "$INCLUDE_ROBOT_ALL")"
INCLUDE_HANDS_TYRO="$(normalize_bool_tyro "$INCLUDE_HANDS")"
INCLUDE_FOOTS_TYRO="$(normalize_bool_tyro "$INCLUDE_FOOTS")"
if [[ "$RANDOMIZE_TRAJECTORY_TYRO" == True && "$VALIDATE_TRAJECTORY_TYRO" != True ]]; then
  echo "RANDOMIZE_TRAJECTORY=True collection requires VALIDATE_TRAJECTORY=True." >&2
  exit 2
fi

case "${RANDOMIZATION_MODE,,}" in
  none)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=False
    ;;
  object|both)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-simple-w-object"
    if [[ "${RANDOMIZATION_MODE,,}" == both ]]; then
      RANDOMIZE_ROBOT_INITIAL_POSE=True
    else
      RANDOMIZE_ROBOT_INITIAL_POSE=False
    fi
    ;;
  robot_init)
    RANDOMIZATION_PRESET="randomization:g1-29dof-wbt-minimal"
    RANDOMIZE_ROBOT_INITIAL_POSE=True
    ;;
  *)
    echo "RANDOMIZATION_MODE must be none, object, robot_init, or both" >&2
    exit 2
    ;;
esac

COLLECT_FLAGS=()
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_CAMERA_TIMESERIES" "--collect.collect-ego-camera-timeseries" "--collect.no-collect-ego-camera-timeseries")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_OBSERVATION_POINTCLOUD" "--collect.collect-observation-pointcloud" "--collect.no-collect-observation-pointcloud")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$USE_DEPTH" "--collect.use-depth" "--collect.no-use-depth")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_DEBUG_CHANNELS" "--collect.collect-debug-channels" "--collect.no-collect-debug-channels")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$ANONYMIZE_SOURCE_ROUTING" "--collect.anonymize-source-routing" "--collect.no-anonymize-source-routing")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$USE_DELTA_ACTION" "--collect.use-delta-action" "--collect.no-use-delta-action")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$SAVE_EGO_CAMERA_SAMPLED_FRAMES" "--collect.save-ego-camera-sampled-frames" "--collect.no-save-ego-camera-sampled-frames")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$VIDEO_ENABLED" "--collect.record-video" "--collect.no-record-video")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$INCLUDE_TERRAIN" "--collect.include-terrain" "--collect.no-include-terrain")

ENV_OVERRIDE_ARGS=()
[[ -n "$MOTION_FILE" ]] && ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE")
if [[ "$CONTACT_ENABLED_TYRO" == True ]]; then
  ENV_OVERRIDE_ARGS+=(--simulator.config.use-contact-match True)
  if [[ -z "$CONTACT_FILE" && -n "$MOTION_FILE" ]]; then
    CONTACT_FILE="${MOTION_FILE/\/converted_res\//\/contact_res\/}"
    if [[ "$CONTACT_FILE" == "$MOTION_FILE" ]]; then
      echo "Cannot infer CONTACT_FILE because MOTION_FILE is not under converted_res." >&2
      exit 2
    fi
  fi
  [[ -n "$CONTACT_FILE" ]] && ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE")
else
  ENV_OVERRIDE_ARGS+=(--simulator.config.use-contact-match False)
fi
[[ -n "$OBJECT_URDF_FILE" ]] && ENV_OVERRIDE_ARGS+=(--robot.object.object_urdf_path "$OBJECT_URDF_FILE")
ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob "$START_AT_TIMESTEP_ZERO_PROB")
ENV_OVERRIDE_ARGS+=(
  --simulator.config.scene.ego-pointcloud.use-d435-camera "$USE_D435_CAMERA_TYRO"
  --simulator.config.scene.ego-pointcloud.extrinsics-randomization.enabled "$CAMERA_EXTRINSICS_RANDOMIZATION_TYRO"
  --simulator.config.scene.ego-pointcloud.extrinsics-randomization.position-noise-range "$CAMERA_EXTRINSICS_POSITION_RANGE"
  --simulator.config.scene.ego-pointcloud.extrinsics-randomization.rotation-noise-range "$CAMERA_EXTRINSICS_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.randomize-trajectory "$RANDOMIZE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.validate-trajectory "$VALIDATE_TRAJECTORY_TYRO"
  --command.setup-terms.motion-command.params.motion-config.use-vis-traj "$USE_VIS_TRAJ_TYRO"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-rotation-range "$TRAJECTORY_GLOBAL_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-global-translation-range "$TRAJECTORY_GLOBAL_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-rotation-range "$TRAJECTORY_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-translation-range "$TRAJECTORY_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-rotation-range "$TRAJECTORY_ROOT_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-root-translation-range "$TRAJECTORY_ROOT_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-rotation-range "$TRAJECTORY_ANKLE_ROTATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-ankle-translation-range "$TRAJECTORY_ANKLE_TRANSLATION_RANGE"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-threshold "$TRAJECTORY_VALIDATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-threshold "$TRAJECTORY_VALIDATION_PROJECTION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-max-validation-attempts "$TRAJECTORY_MAX_VALIDATION_ATTEMPTS"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-iterations "$TRAJECTORY_VALIDATION_IK_ITERATIONS"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-ik-damping "$TRAJECTORY_VALIDATION_IK_DAMPING"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-threshold "$TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-projection-orientation-threshold "$TRAJECTORY_VALIDATION_PROJECTION_ORIENTATION_THRESHOLD"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-orientation-weight "$TRAJECTORY_VALIDATION_ORIENTATION_WEIGHT"
  --command.setup-terms.motion-command.params.motion-config.trajectory-validation-posture-gain "$TRAJECTORY_VALIDATION_POSTURE_GAIN"
  --command.setup-terms.motion-command.params.motion-config.trajectory-original-reference-fraction "$TRAJECTORY_ORIGINAL_REFERENCE_FRACTION"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.overall-noise-scale 0.0
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.randomize-robot-initial-pose "$RANDOMIZE_ROBOT_INITIAL_POSE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise "$ROBOT_POSITION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-position-noise-limit "$ROBOT_POSITION_NOISE_LIMIT"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise "$ROBOT_ROTATION_NOISE"
  --command.setup-terms.motion-command.params.motion-config.noise-to-initial-pose.robot-rotation-noise-limit "$ROBOT_ROTATION_NOISE_LIMIT"
)
if [[ "${RANDOMIZATION_MODE,,}" == object || "${RANDOMIZATION_MODE,,}" == both ]]; then
  ENV_OVERRIDE_ARGS+=(
    --randomization.setup-terms.scale-object-rigid-body-mass-startup.params.object-mass-scale-range "$OBJECT_MASS_SCALE_RANGE"
    --randomization.setup-terms.scale-object-rigid-body-friction-startup.params.object-friction-scale-range "$OBJECT_FRICTION_SCALE_RANGE"
    --simulator.config.randomize-object-scale True
    --simulator.config.object-scale-range.x "$OBJECT_SCALE_RANGE"
    --simulator.config.object-scale-range.y "$OBJECT_SCALE_RANGE"
    --simulator.config.object-scale-range.z "$OBJECT_SCALE_RANGE"
    --simulator.config.scene.replicate-physics False
  )
else
  ENV_OVERRIDE_ARGS+=(--simulator.config.randomize-object-scale False)
fi
[[ -n "$ISAAC_ENV_SPACING" ]] && ENV_OVERRIDE_ARGS+=(--simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING")
[[ -n "$MAX_SIM_STEPS" ]] && ENV_OVERRIDE_ARGS+=(--collect.config.max-sim-steps "$MAX_SIM_STEPS")

[[ -f "$CHECKPOINT" ]] || { echo "Missing checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -z "$MOTION_FILE" || -f "$MOTION_FILE" ]] || { echo "Missing motion file: $MOTION_FILE" >&2; exit 1; }
[[ -z "$CONTACT_FILE" || -f "$CONTACT_FILE" ]] || { echo "Missing contact file: $CONTACT_FILE" >&2; exit 1; }
[[ -z "$OBJECT_URDF_FILE" || -f "$OBJECT_URDF_FILE" ]] || {
  echo "Missing object URDF: $OBJECT_URDF_FILE" >&2
  exit 1
}

echo "Collecting PC rollouts..."
echo "Checkpoint: $CHECKPOINT"
echo "Standalone multi-sequence launcher: ${#motion_files[@]} templates / $NUM_ENVS independent references"
echo "Environment/contact/randomization: restored from the expert checkpoint config"
echo "Dataset name: $DATASET_NAME"
echo "Motion file: ${MOTION_FILE:-from checkpoint config}"
echo "Object URDF: ${OBJECT_URDF_FILE:-from checkpoint config}"
echo "Contact: $CONTACT_ENABLED_TYRO${CONTACT_FILE:+; file=$CONTACT_FILE}"
echo "Basic randomization: $RANDOMIZATION_MODE"
if [[ "${RANDOMIZATION_MODE,,}" == object || "${RANDOMIZATION_MODE,,}" == both ]]; then
  echo "Object DR: xyz-scale=$OBJECT_SCALE_RANGE mass-scale=$OBJECT_MASS_SCALE_RANGE friction-scale=$OBJECT_FRICTION_SCALE_RANGE"
fi
if [[ "${RANDOMIZATION_MODE,,}" == robot_init || "${RANDOMIZATION_MODE,,}" == both ]]; then
  echo "Robot initial-pose DR: position std/limit=$ROBOT_POSITION_NOISE/$ROBOT_POSITION_NOISE_LIMIT yaw std/limit=$ROBOT_ROTATION_NOISE/$ROBOT_ROTATION_NOISE_LIMIT"
fi
echo "Trajectory randomization / validation: $RANDOMIZE_TRAJECTORY_TYRO / $VALIDATE_TRAJECTORY_TYRO"
echo "Trajectory ranges: global(rot=$TRAJECTORY_GLOBAL_ROTATION_RANGE, trans=$TRAJECTORY_GLOBAL_TRANSLATION_RANGE), interaction(rot=$TRAJECTORY_ROTATION_RANGE, trans=$TRAJECTORY_TRANSLATION_RANGE)"
echo "Trajectory residual ranges: root(rot=$TRAJECTORY_ROOT_ROTATION_RANGE, trans=$TRAJECTORY_ROOT_TRANSLATION_RANGE), ankles(rot=$TRAJECTORY_ANKLE_ROTATION_RANGE, trans=$TRAJECTORY_ANKLE_TRANSLATION_RANGE)"
echo "Trajectory validation: position=$TRAJECTORY_VALIDATION_THRESHOLD orientation=$TRAJECTORY_VALIDATION_ORIENTATION_THRESHOLD attempts=$TRAJECTORY_MAX_VALIDATION_ATTEMPTS"
echo "Start at motion timestep zero probability: $START_AT_TIMESTEP_ZERO_PROB"
echo "Minimum accepted rollout/motion length ratio: $MIN_LEN_RATIO"
echo "Output dir: $OUTPUT_DIR"
echo "Total steps: $TOTAL_STEPS"
echo "Max sim steps: ${MAX_SIM_STEPS:-auto from total target and motion lengths}"
echo "Num envs: $NUM_ENVS"
echo "Headless: $HEADLESS_TYRO"
echo "Camera calibration/pose timeseries: $COLLECT_CAMERA_TIMESERIES"
echo "Observation pointcloud: $COLLECT_OBSERVATION_POINTCLOUD"
echo "Depth observation data: $USE_DEPTH (stored source: $DEPTH_STORAGE_SOURCE, camera-frame compact 1x18x32 float16, normalization max=${DEPTH_NORMALIZATION_MAX_M}m)"
echo "Debug channels: $COLLECT_DEBUG_CHANNELS"
echo "Trajectory identity: $([[ "${ANONYMIZE_SOURCE_ROUTING,,}" =~ ^(true|1|yes|y)$ ]] && echo traj_id-only || echo source-routing-preserved)"
echo "Use delta action: $USE_DELTA_ACTION"
echo "Sampled normalized depth frames: enabled=$SAVE_EGO_CAMERA_SAMPLED_FRAMES trajectory=$EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX interval=$EGO_CAMERA_SAMPLE_INTERVAL (source=$DEPTH_STORAGE_SOURCE, normalization max=${DEPTH_NORMALIZATION_MAX_M}m, camera-resolution uint16 PNG)"
echo "Include terrain: $INCLUDE_TERRAIN"
echo "D435 camera profile: $USE_D435_CAMERA_TYRO"
if [[ "$USE_D435_CAMERA_TYRO" == True ]]; then
  echo "Camera extrinsics randomization: $CAMERA_EXTRINSICS_RANDOMIZATION_TYRO (position=$CAMERA_EXTRINSICS_POSITION_RANGE rotation=$CAMERA_EXTRINSICS_ROTATION_RANGE)"
elif [[ "$CAMERA_EXTRINSICS_RANDOMIZATION_TYRO" == True ]]; then
  echo "Camera extrinsics randomization: ignored for the legacy camera profile"
else
  echo "Camera extrinsics randomization: False"
fi
echo "Include all InstinctLab G1 robot meshes: $INCLUDE_ROBOT_ALL_TYRO"
if [[ "$INCLUDE_ROBOT_ALL_TYRO" == True ]]; then
  echo "Include hands/foots: ignored because INCLUDE_ROBOT_ALL=True"
else
  echo "Include hands: $INCLUDE_HANDS_TYRO"
  echo "Include foots: $INCLUDE_FOOTS_TYRO"
fi
echo "Observation points: total=$NUM_OBSERVATION_POINTS (merged valid ray hits, global FPS)"
echo "Video enabled: $VIDEO_ENABLED"
echo "Video length/interval: $VIDEO_LENGTH/$VIDEO_INTERVAL steps"

IFS=',' read -r -a video_camera_pos <<< "$VIDEO_CAMERA_POS"
IFS=',' read -r -a video_camera_target <<< "$VIDEO_CAMERA_TARGET"
if [[ "${#video_camera_pos[@]}" -ne 3 || "${#video_camera_target[@]}" -ne 3 ]]; then
  echo "VIDEO_CAMERA_POS and VIDEO_CAMERA_TARGET must each contain 3 comma-separated numbers." >&2
  exit 2
fi

python -m ohm.collect.play_collect_data_with_pc \
  --checkpoint "$CHECKPOINT" \
  "$RANDOMIZATION_PRESET" \
  --collect.config.output-dir "$OUTPUT_DIR" \
  --collect.config.total-steps "$TOTAL_STEPS" \
  --collect.min-len-ratio "$MIN_LEN_RATIO" \
  "${COLLECT_FLAGS[@]}" \
  --collect.num-observation-points "$NUM_OBSERVATION_POINTS" \
  --collect.depth-storage-source "$DEPTH_STORAGE_SOURCE" \
  --collect.depth-normalization-max-m "$DEPTH_NORMALIZATION_MAX_M" \
  --collect.ego-camera-sample-interval "$EGO_CAMERA_SAMPLE_INTERVAL" \
  --collect.ego-camera-sample-trajectory-index "$EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX" \
  --collect.video-length "$VIDEO_LENGTH" \
  --collect.video-interval "$VIDEO_INTERVAL" \
  --collect.video-width "$VIDEO_WIDTH" \
  --collect.video-height "$VIDEO_HEIGHT" \
  --collect.video-camera-position "${video_camera_pos[@]}" \
  --collect.video-camera-target "${video_camera_target[@]}" \
  --training.num-envs "$NUM_ENVS" \
  --training.headless "$HEADLESS_TYRO" \
  --training.export-onnx False \
  --simulator.config.scene.ego-pointcloud.include-robot-all "$INCLUDE_ROBOT_ALL_TYRO" \
  --simulator.config.scene.ego-pointcloud.include-hands "$INCLUDE_HANDS_TYRO" \
  --simulator.config.scene.ego-pointcloud.include-foots "$INCLUDE_FOOTS_TYRO" \
  "${ENV_OVERRIDE_ARGS[@]}" \
  --env-class ohm.rl.envs.wbt.wbt_pointcloud_manager_multi.WholeBodyTrackingPointCloudManagerMulti \
  --command.setup-terms.motion-command.params.motion-config.motion-files "$motion_files_literal" \
  --command.setup-terms.motion-command.params.motion-config.contact-files "$contact_files_literal" \
  "$@"
