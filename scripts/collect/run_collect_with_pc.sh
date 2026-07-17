#!/usr/bin/env bash
set -euo pipefail

# Collect WBT expert rollouts in a compact Vid2Dex-style format. Camera tensors
# are consumed online to build observation_pointcloud but are not saved by default.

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
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

CHECKPOINT="${CHECKPOINT:-logs/experts/sub3_woodchair_002_mj_w_obj_w_c_random/model_16000.pt}"
MOTION_FILE="${MOTION_FILE:-}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-}"
START_AT_TIMESTEP_ZERO_PROB="${START_AT_TIMESTEP_ZERO_PROB:-0.5}"
MIN_LEN_RATIO="${MIN_LEN_RATIO:-0.4}"

DATASET_NAME="${DATASET_NAME:-V3_woodchair_002_w_hands_contact_dr}"
OUTPUT_DIR="${OUTPUT_DIR:-data/collect/raw/$DATASET_NAME}"
TOTAL_STEPS="${TOTAL_STEPS:-5000}"
MAX_SIM_STEPS="${MAX_SIM_STEPS:-}"
NUM_ENVS="${NUM_ENVS:-100}"
HEADLESS="${HEADLESS:-True}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-}"
COLLECT_CAMERA_TIMESERIES="${COLLECT_CAMERA_TIMESERIES:-False}"
COLLECT_OBSERVATION_POINTCLOUD="${COLLECT_OBSERVATION_POINTCLOUD:-True}"
COLLECT_DEBUG_CHANNELS="${COLLECT_DEBUG_CHANNELS:-False}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
SAVE_EGO_CAMERA_SAMPLED_FRAMES="${SAVE_EGO_CAMERA_SAMPLED_FRAMES:-False}"
EGO_CAMERA_SAMPLE_INTERVAL="${EGO_CAMERA_SAMPLE_INTERVAL:-10}"
EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX="${EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX:-0}"
INCLUDE_TERRAIN="${INCLUDE_TERRAIN:-${USE_TERRAIN:-False}}"
INCLUDE_HANDS="${INCLUDE_HANDS:-True}"
INCLUDE_FOOTS="${INCLUDE_FOOTS:-False}"

NUM_ROBOT_OBSERVATION_POINTS="${NUM_ROBOT_OBSERVATION_POINTS:-1024}"
case "${INCLUDE_TERRAIN,,}" in
  true|1|yes|y)
    NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-1024}"
    NUM_OBJECT_OBSERVATION_POINTS="${NUM_OBJECT_OBSERVATION_POINTS:-512}"
    NUM_TERRAIN_OBSERVATION_POINTS="${NUM_TERRAIN_OBSERVATION_POINTS:-512}"
    ;;
  false|0|no|n)
    NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-1024}"
    NUM_OBJECT_OBSERVATION_POINTS="${NUM_OBJECT_OBSERVATION_POINTS:-1024}"
    NUM_TERRAIN_OBSERVATION_POINTS=0
    ;;
  *) echo "INCLUDE_TERRAIN must be true/false or 1/0" >&2; exit 2 ;;
esac
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_LENGTH="${VIDEO_LENGTH:-150}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-2000}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"

case "${HEADLESS,,}" in
  true|1) HEADLESS_TYRO=True; export HEADLESS=1 ;;
  false|0) HEADLESS_TYRO=False; export HEADLESS=0 ;;
  *) echo "HEADLESS must be true/false or 1/0" >&2; exit 2 ;;
esac

for value_name in TOTAL_STEPS VIDEO_LENGTH VIDEO_INTERVAL EGO_CAMERA_SAMPLE_INTERVAL; do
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

COLLECT_FLAGS=()
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_CAMERA_TIMESERIES" "--collect.collect-ego-camera-timeseries" "--collect.no-collect-ego-camera-timeseries")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_OBSERVATION_POINTCLOUD" "--collect.collect-observation-pointcloud" "--collect.no-collect-observation-pointcloud")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_DEBUG_CHANNELS" "--collect.collect-debug-channels" "--collect.no-collect-debug-channels")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$USE_DELTA_ACTION" "--collect.use-delta-action" "--collect.no-use-delta-action")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$SAVE_EGO_CAMERA_SAMPLED_FRAMES" "--collect.save-ego-camera-sampled-frames" "--collect.no-save-ego-camera-sampled-frames")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$VIDEO_ENABLED" "--collect.record-video" "--collect.no-record-video")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$INCLUDE_TERRAIN" "--collect.include-terrain" "--collect.no-include-terrain")

ENV_OVERRIDE_ARGS=()
[[ -n "$MOTION_FILE" ]] && ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE")
[[ -n "$OBJECT_URDF_FILE" ]] && ENV_OVERRIDE_ARGS+=(--robot.object.object_urdf_path "$OBJECT_URDF_FILE")
ENV_OVERRIDE_ARGS+=(--command.setup-terms.motion-command.params.motion-config.start-at-timestep-zero-prob "$START_AT_TIMESTEP_ZERO_PROB")
[[ -n "$ISAAC_ENV_SPACING" ]] && ENV_OVERRIDE_ARGS+=(--simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING")
[[ -n "$MAX_SIM_STEPS" ]] && ENV_OVERRIDE_ARGS+=(--collect.config.max-sim-steps "$MAX_SIM_STEPS")

echo "Collecting PC rollouts..."
echo "Checkpoint: $CHECKPOINT"
echo "Environment/contact/randomization: restored from the expert checkpoint config"
echo "Dataset name: $DATASET_NAME"
echo "Motion file: ${MOTION_FILE:-from checkpoint config}"
echo "Object URDF: ${OBJECT_URDF_FILE:-from checkpoint config}"
echo "Start at motion timestep zero probability: $START_AT_TIMESTEP_ZERO_PROB"
echo "Minimum accepted rollout/motion length ratio: $MIN_LEN_RATIO"
echo "Output dir: $OUTPUT_DIR"
echo "Total steps: $TOTAL_STEPS"
echo "Max sim steps: ${MAX_SIM_STEPS:-auto from total target and motion lengths}"
echo "Num envs: $NUM_ENVS"
echo "Headless: $HEADLESS_TYRO"
echo "Camera timeseries: $COLLECT_CAMERA_TIMESERIES"
echo "Observation pointcloud: $COLLECT_OBSERVATION_POINTCLOUD"
echo "Debug channels: $COLLECT_DEBUG_CHANNELS"
echo "Use delta action: $USE_DELTA_ACTION"
echo "Sampled depth frames: enabled=$SAVE_EGO_CAMERA_SAMPLED_FRAMES trajectory=$EGO_CAMERA_SAMPLE_TRAJECTORY_INDEX interval=$EGO_CAMERA_SAMPLE_INTERVAL"
echo "Include terrain: $INCLUDE_TERRAIN"
echo "Include hands: $INCLUDE_HANDS"
echo "Include foots: $INCLUDE_FOOTS"
echo "Observation points: total=$((NUM_OBSERVATION_POINTS + NUM_ROBOT_OBSERVATION_POINTS)) object=$NUM_OBJECT_OBSERVATION_POINTS terrain=$NUM_TERRAIN_OBSERVATION_POINTS robot=$NUM_ROBOT_OBSERVATION_POINTS"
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
  --collect.config.output-dir "$OUTPUT_DIR" \
  --collect.config.total-steps "$TOTAL_STEPS" \
  --collect.min-len-ratio "$MIN_LEN_RATIO" \
  "${COLLECT_FLAGS[@]}" \
  --collect.num-observation-points "$NUM_OBSERVATION_POINTS" \
  --collect.num-object-observation-points "$NUM_OBJECT_OBSERVATION_POINTS" \
  --collect.num-robot-observation-points "$NUM_ROBOT_OBSERVATION_POINTS" \
  --collect.num-terrain-observation-points "$NUM_TERRAIN_OBSERVATION_POINTS" \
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
  --simulator.config.scene.ego-pointcloud.include-hands "$INCLUDE_HANDS" \
  --simulator.config.scene.ego-pointcloud.include-foots "$INCLUDE_FOOTS" \
  "${ENV_OVERRIDE_ARGS[@]}" \
  "$@"
