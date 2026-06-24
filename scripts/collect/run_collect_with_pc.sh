#!/usr/bin/env bash
set -euo pipefail

# Collect WBT rollouts with the point-cloud/raycaster environment. Raw data keeps
# camera depth, valid mask, intrinsics, camera pose, segmentation labels, and an
# optional sampled observation_pointcloud for downstream offline PC reconstruction.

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

CHECKPOINT="${CHECKPOINT:-logs/rl/largebox/model_12000.pt}"
MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-data/collect/raw/largebox_pc_smoke}"
TOTAL_STEPS="${TOTAL_STEPS:-300}"
NUM_ENVS="${NUM_ENVS:-4}"
HEADLESS="${HEADLESS:-True}"
ISAAC_ENV_SPACING="${ISAAC_ENV_SPACING:-2.5}"
COLLECT_CAMERA_TIMESERIES="${COLLECT_CAMERA_TIMESERIES:-True}"
COLLECT_OBSERVATION_POINTCLOUD="${COLLECT_OBSERVATION_POINTCLOUD:-True}"
SAVE_EGO_CAMERA_FIRST_FRAME="${SAVE_EGO_CAMERA_FIRST_FRAME:-True}"
USE_TERRAIN="${USE_TERRAIN:-False}"
NUM_OBJECT_OBSERVATION_POINTS="${NUM_OBJECT_OBSERVATION_POINTS:-1024}"
NUM_TERRAIN_OBSERVATION_POINTS="${NUM_TERRAIN_OBSERVATION_POINTS:-1024}"
case "${USE_TERRAIN,,}" in
  true|1|yes|y) NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-2048}" ;;
  false|0|no|n) NUM_OBSERVATION_POINTS="${NUM_OBSERVATION_POINTS:-1024}" ;;
  *) echo "USE_TERRAIN must be true/false or 1/0" >&2; exit 2 ;;
esac
VIDEO_ENABLED="${VIDEO_ENABLED:-True}"
VIDEO_INTERVAL="${VIDEO_INTERVAL:-1}"
VIDEO_WIDTH="${VIDEO_WIDTH:-1280}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-720}"
VIDEO_CAMERA_POS="${VIDEO_CAMERA_POS:-2.5,-2.5,1.6}"
VIDEO_CAMERA_TARGET="${VIDEO_CAMERA_TARGET:-0.0,0.0,0.8}"

case "${HEADLESS,,}" in
  true|1) HEADLESS_TYRO=True; export HEADLESS=1 ;;
  false|0) HEADLESS_TYRO=False; export HEADLESS=0 ;;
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

COLLECT_FLAGS=()
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_CAMERA_TIMESERIES" "--collect.collect-ego-camera-timeseries" "--collect.no-collect-ego-camera-timeseries")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$COLLECT_OBSERVATION_POINTCLOUD" "--collect.collect-observation-pointcloud" "--collect.no-collect-observation-pointcloud")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$SAVE_EGO_CAMERA_FIRST_FRAME" "--collect.save-ego-camera-first-frame" "--collect.no-save-ego-camera-first-frame")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$VIDEO_ENABLED" "--collect.record-video" "--collect.no-record-video")
while IFS= read -r -d '' item; do COLLECT_FLAGS+=("$item"); done < <(bool_flag "$USE_TERRAIN" "--collect.use-terrain" "--collect.no-use-terrain")

echo "Collecting PC rollouts..."
echo "Checkpoint: $CHECKPOINT"
echo "Motion file: $MOTION_FILE"
echo "Output dir: $OUTPUT_DIR"
echo "Total steps: $TOTAL_STEPS"
echo "Num envs: $NUM_ENVS"
echo "Headless: $HEADLESS_TYRO"
echo "Camera timeseries: $COLLECT_CAMERA_TIMESERIES"
echo "Observation pointcloud: $COLLECT_OBSERVATION_POINTCLOUD"
echo "Use terrain: $USE_TERRAIN"
echo "Observation points: total=$NUM_OBSERVATION_POINTS object=$NUM_OBJECT_OBSERVATION_POINTS terrain=$NUM_TERRAIN_OBSERVATION_POINTS"
echo "Video enabled: $VIDEO_ENABLED"

IFS=',' read -r -a video_camera_pos <<< "$VIDEO_CAMERA_POS"
IFS=',' read -r -a video_camera_target <<< "$VIDEO_CAMERA_TARGET"
if [[ "${#video_camera_pos[@]}" -ne 3 || "${#video_camera_target[@]}" -ne 3 ]]; then
  echo "VIDEO_CAMERA_POS and VIDEO_CAMERA_TARGET must each contain 3 comma-separated numbers." >&2
  exit 2
fi

python -m ohm.collect.play_collect_data_with_pc \
  --checkpoint "$CHECKPOINT" \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --collect.config.output-dir "$OUTPUT_DIR" \
  --collect.config.total-steps "$TOTAL_STEPS" \
  "${COLLECT_FLAGS[@]}" \
  --collect.num-observation-points "$NUM_OBSERVATION_POINTS" \
  --collect.num-object-observation-points "$NUM_OBJECT_OBSERVATION_POINTS" \
  --collect.num-terrain-observation-points "$NUM_TERRAIN_OBSERVATION_POINTS" \
  --collect.video-interval "$VIDEO_INTERVAL" \
  --collect.video-width "$VIDEO_WIDTH" \
  --collect.video-height "$VIDEO_HEIGHT" \
  --collect.video-camera-position "${video_camera_pos[@]}" \
  --collect.video-camera-target "${video_camera_target[@]}" \
  --training.num-envs "$NUM_ENVS" \
  --training.headless "$HEADLESS_TYRO" \
  --training.export-onnx False \
  --simulator.config.scene.env-spacing "$ISAAC_ENV_SPACING" \
  "$@"
