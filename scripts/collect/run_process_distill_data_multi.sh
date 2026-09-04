#!/usr/bin/env bash
set -euo pipefail

# Standalone multi-sequence processor. This file intentionally does not source
# or execute another processing shell script.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

DATASET_NAME="${DATASET_NAME:-sub7_8_largebox_torso_0904}"
INPUT_DIR="${INPUT_DIR:-data/collect/raw/$DATASET_NAME}"
OUTPUT_DATASET_NAME="${OUTPUT_DATASET_NAME:-$DATASET_NAME}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"
USE_JOINTS_CONDITION="${USE_JOINTS_CONDITION:-True}"
case "${USE_JOINTS_CONDITION,,}" in
  true|1|yes|y|on) JOINTS_ENABLED=true; JOINTS_SUFFIX="_joints" ;;
  false|0|no|n|off) JOINTS_ENABLED=false; JOINTS_SUFFIX="" ;;
  *) echo "USE_JOINTS_CONDITION must be true/false" >&2; exit 2 ;;
esac
USE_DEPTH="${USE_DEPTH:-True}"
DEPTH_SOURCE="${DEPTH_SOURCE:-noised}"
DEPTH_NORMALIZATION_MAX_M="${DEPTH_NORMALIZATION_MAX_M:-2.0}"
case "${USE_DELTA_ACTION,,}" in
  true|1|yes|y)
    DELTA_ACTION_ENABLED=true
    ACTION_SUFFIX="_delta"
    ;;
  false|0|no|n)
    DELTA_ACTION_ENABLED=false
    ACTION_SUFFIX=""
    ;;
  *) echo "USE_DELTA_ACTION must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${USE_DEPTH,,}" in
  true|1|yes|y|on) DEPTH_ENABLED=true; DEPTH_SUFFIX="_depth" ;;
  false|0|no|n|off) DEPTH_ENABLED=false; DEPTH_SUFFIX="" ;;
  *) echo "USE_DEPTH must be true/false or 1/0" >&2; exit 2 ;;
esac
case "${DEPTH_SOURCE,,}" in
  raw|noised) DEPTH_SOURCE="${DEPTH_SOURCE,,}" ;;
  *) echo "DEPTH_SOURCE must be raw or noised" >&2; exit 2 ;;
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
DEFAULT_PROCESSED_DATASET_NAME="${OUTPUT_DATASET_NAME}${ACTION_SUFFIX}${DEPTH_SUFFIX}${JOINTS_SUFFIX}"
OUTPUT="${OUTPUT:-${OUTPUT_DIR:-data/collect/processed/$DEFAULT_PROCESSED_DATASET_NAME/data.tar}}"
NUM_CONDITION_POINTS="${NUM_CONDITION_POINTS:-1024}"
NUM_OBJECT_CONDITION_POINTS="${NUM_OBJECT_CONDITION_POINTS:-1024}"
NUM_TERRAIN_CONDITION_POINTS="${NUM_TERRAIN_CONDITION_POINTS:-}"
OBJECT_POINTCLOUD_PATHS="${OBJECT_POINTCLOUD_PATHS:-${OBJECT_MESH_PATHS:-assets/objects/largebox/largebox_pc.npz}}"
TERRAIN_MESH_PATHS="${TERRAIN_MESH_PATHS:-}"
USE_ACTUAL_CONDITION="${USE_ACTUAL_CONDITION:-True}"
USE_SYNTHETIC_ROBOT_POINTCLOUD="${USE_SYNTHETIC_ROBOT_POINTCLOUD:-False}"
WITH_BASE="${WITH_BASE:-True}"
RELATIVE_POSE_TO_BASE="${RELATIVE_POSE_TO_BASE:-True}"
PC_FRAME="${PC_FRAME:-cam}"
NUM_ROBOT_POINTS="${NUM_ROBOT_POINTS:-1024}"
# ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-both}"
ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-hands}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
ACTION_FIELD="${ACTION_FIELD:-action}"
MIN_EPI_LEN="${MIN_EPI_LEN:-15}"
ANONYMIZE_SOURCE_ROUTING="${ANONYMIZE_SOURCE_ROUTING:-True}"
INCLUDE_VEL="${INCLUDE_VEL:-True}"
INCLUDE_PREV="${INCLUDE_PREV:-True}"

normalize_bool() {
  case "${1,,}" in
    true|1|yes|y|on) echo true ;;
    false|0|no|n|off) echo false ;;
    *) echo "Expected a boolean value, got '$1'" >&2; return 2 ;;
  esac
}

WITH_BASE_ENABLED="$(normalize_bool "$WITH_BASE")"
RELATIVE_POSE_TO_BASE_ENABLED="$(normalize_bool "$RELATIVE_POSE_TO_BASE")"
ANONYMIZE_SOURCE_ROUTING_ENABLED="$(normalize_bool "$ANONYMIZE_SOURCE_ROUTING")"
INCLUDE_VEL_ENABLED="$(normalize_bool "$INCLUDE_VEL")"
INCLUDE_PREV_ENABLED="$(normalize_bool "$INCLUDE_PREV")"
USE_ACTUAL_CONDITION_ENABLED="$(normalize_bool "$USE_ACTUAL_CONDITION")"
USE_SYNTHETIC_ROBOT_POINTCLOUD_ENABLED="$(normalize_bool "$USE_SYNTHETIC_ROBOT_POINTCLOUD")"
if [[ "$RELATIVE_POSE_TO_BASE_ENABLED" == true && "$WITH_BASE_ENABLED" != true ]]; then
  echo "RELATIVE_POSE_TO_BASE=True requires WITH_BASE=True" >&2
  exit 2
fi
case "${PC_FRAME,,}" in
  cam) PC_FRAME=cam; POINTCLOUD_COORDINATE_FRAME=ego_camera ;;
  base) PC_FRAME=base; POINTCLOUD_COORDINATE_FRAME=torso ;;
  *) echo "PC_FRAME must be cam or base" >&2; exit 2 ;;
esac
if [[ "$RELATIVE_POSE_TO_BASE_ENABLED" == true ]]; then
  MOTION_CONDITION_FRAME=torso
else
  MOTION_CONDITION_FRAME=ego_camera
fi

if ! [[ "$MIN_EPI_LEN" =~ ^[0-9]+$ ]]; then
  echo "MIN_EPI_LEN must be a non-negative integer, got '$MIN_EPI_LEN'" >&2
  exit 2
fi

extra_args=(--min-epi-len "$MIN_EPI_LEN")
extra_args+=(--use-joints-condition "$JOINTS_ENABLED")
if [[ "$JOINTS_ENABLED" == true ]] && { [[ "$WITH_BASE_ENABLED" != true ]] || [[ "$INCLUDE_VEL_ENABLED" != true ]] || [[ "$INCLUDE_PREV_ENABLED" != true ]]; }; then
  echo "USE_JOINTS_CONDITION=True requires WITH_BASE/INCLUDE_VEL/INCLUDE_PREV=True" >&2
  exit 2
fi
extra_args+=(
  --with-base "$WITH_BASE_ENABLED"
  --relative-pose-to-base "$RELATIVE_POSE_TO_BASE_ENABLED"
  --pc-frame "$PC_FRAME"
)
if [[ -n "$NUM_CONDITION_POINTS" ]]; then
  extra_args+=(--num-condition-points "$NUM_CONDITION_POINTS")
fi
if [[ "$USE_ACTUAL_CONDITION_ENABLED" == true ]]; then
  extra_args+=(--use-actual-condition)
fi
if [[ "$USE_SYNTHETIC_ROBOT_POINTCLOUD_ENABLED" == true ]]; then
  [[ -f "$ROBOT_POINTCLOUD_PATH" ]] || { echo "Missing robot point cloud: $ROBOT_POINTCLOUD_PATH" >&2; exit 1; }
  extra_args+=(
    --use-synthetic-robot-pointcloud
    --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH"
    --num-robot-points "$NUM_ROBOT_POINTS"
    --robot-pointcloud-mode "$ROBOT_POINTCLOUD_MODE"
  )
else
  extra_args+=(--no-use-synthetic-robot-pointcloud)
fi
if [[ -n "$NUM_OBJECT_CONDITION_POINTS" ]]; then
  extra_args+=(--num-object-condition-points "$NUM_OBJECT_CONDITION_POINTS")
fi
if [[ -n "$NUM_TERRAIN_CONDITION_POINTS" ]]; then
  extra_args+=(--num-terrain-condition-points "$NUM_TERRAIN_CONDITION_POINTS")
fi
if [[ -n "$OBJECT_POINTCLOUD_PATHS" ]]; then
  read -r -a object_pointcloud_paths <<< "$OBJECT_POINTCLOUD_PATHS"
  for object_pointcloud_path in "${object_pointcloud_paths[@]}"; do
    [[ -f "$object_pointcloud_path" ]] || { echo "Missing object point cloud: $object_pointcloud_path" >&2; exit 1; }
    extra_args+=(--object-pointcloud-path "$object_pointcloud_path")
  done
fi
if [[ -n "$TERRAIN_MESH_PATHS" ]]; then
  read -r -a terrain_mesh_paths <<< "$TERRAIN_MESH_PATHS"
  for terrain_mesh_path in "${terrain_mesh_paths[@]}"; do
    extra_args+=(--terrain-mesh-path "$terrain_mesh_path")
  done
fi
if [[ "$DELTA_ACTION_ENABLED" == "true" ]]; then
  extra_args+=(--use-delta-action)
fi
if [[ "$ANONYMIZE_SOURCE_ROUTING_ENABLED" == "true" ]]; then
  extra_args+=(--anonymize-source-routing)
fi
if [[ "$INCLUDE_VEL_ENABLED" == "true" ]]; then
  extra_args+=(--include-vel)
fi
if [[ "$INCLUDE_PREV_ENABLED" == "true" ]]; then
  extra_args+=(--include-prev)
fi
if [[ "$DEPTH_ENABLED" == "true" ]]; then
  extra_args+=(
    --use-depth
    --depth-source "$DEPTH_SOURCE"
    --depth-normalization-max-m "$DEPTH_NORMALIZATION_MAX_M"
  )
else
  extra_args+=(--no-use-depth)
fi

echo "Processing distillation data..."
echo "Dataset name: $DATASET_NAME"
echo "Input: $INPUT_DIR"
echo "Output tar: $OUTPUT"
echo "Trajectory randomization: inferred from raw metadata and recorded reference channels"
if [[ "$JOINTS_ENABLED" == true ]]; then
  base_proprio_dim=36
elif [[ "$WITH_BASE_ENABLED" == true ]]; then
  base_proprio_dim=64
else
  base_proprio_dim=57
fi
proprio_dim=$base_proprio_dim
proprio_suffix=""
if [[ "$INCLUDE_VEL_ENABLED" == true ]]; then
  proprio_dim=$((proprio_dim + 35))
  proprio_suffix+=" + torso angular velocity + joint velocity + projected gravity"
fi
if [[ "$INCLUDE_PREV_ENABLED" == true ]]; then
  proprio_dim=$((proprio_dim + 29))
  proprio_suffix+=" + previous action"
fi
if [[ "$JOINTS_ENABLED" == true ]]; then
  echo "Joint layout: proprio=100D; motion=65D (torso pose + q + qvel); actual condition=$USE_ACTUAL_CONDITION"
else
  echo "Proprio: base/end-effector poses + joint positions${proprio_suffix} (${proprio_dim}D)"
fi
if [[ "$JOINTS_ENABLED" == true ]]; then
  echo "Motion condition: same-timestep torso pose + joint q/qvel (65D)"
elif [[ "$WITH_BASE_ENABLED" == true ]]; then
  echo "Motion condition: recorded final reference torso + wrists/ankles + remaining tracked bodies (62D)"
else
  echo "Motion condition: recorded final reference wrists/ankles + remaining tracked bodies (58D)"
fi
echo "With base / relative endpoint poses: $WITH_BASE_ENABLED / $RELATIVE_POSE_TO_BASE_ENABLED"
echo "Shared PC frame (observation/robot/condition): $PC_FRAME ($POINTCLOUD_COORDINATE_FRAME)"
echo "Remaining motion-condition position frame: $MOTION_CONDITION_FRAME"
echo "Condition points: total=$NUM_CONDITION_POINTS object=$NUM_OBJECT_CONDITION_POINTS terrain=${NUM_TERRAIN_CONDITION_POINTS:-0}"
echo "Use actual condition: $USE_ACTUAL_CONDITION"
echo "Object condition point cloud: $OBJECT_POINTCLOUD_PATHS"
echo "Synthetic robot PC: $USE_SYNTHETIC_ROBOT_POINTCLOUD ($NUM_ROBOT_POINTS points, mode=$ROBOT_POINTCLOUD_MODE, $ROBOT_POINTCLOUD_PATH)"
echo "Action field: $ACTION_FIELD"
echo "Use delta action: $USE_DELTA_ACTION"
echo "Minimum processed episode length: $MIN_EPI_LEN"
echo "Trajectory identity: $([[ "$ANONYMIZE_SOURCE_ROUTING_ENABLED" == true ]] && echo traj_id-only || echo source-routing-preserved)"
echo "Include dynamics / previous action: $INCLUDE_VEL_ENABLED / $INCLUDE_PREV_ENABLED"
echo "Depth observation data: $DEPTH_ENABLED (source=$DEPTH_SOURCE, frame=ego_camera_projective_x_forward, normalization max=${DEPTH_NORMALIZATION_MAX_M}m, 1x18x32)"

echo "Validating traj_id-only raw trajectories..."
python "$SCRIPT_DIR/multi_dataset_info.py" "$INPUT_DIR" --anonymous --quiet

python -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT" \
  --action-field "$ACTION_FIELD" \
  "${extra_args[@]}"

echo "Validating processed traj_id-only dataset..."
python "$SCRIPT_DIR/multi_dataset_info.py" "$OUTPUT" --anonymous
