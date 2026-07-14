#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
elif [[ -f "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh" ]]; then
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/scripts/source_isaacsim_setup.sh"
fi

INPUT_DIR="${INPUT_DIR:-data/collect/raw/woodchair_002_w_hands}"
OUTPUT="${OUTPUT:-${OUTPUT_DIR:-data/collect/processed/woodchair_002_w_hands/data.tar}}"
NUM_CONDITION_POINTS="${NUM_CONDITION_POINTS:-1024}"
NUM_OBJECT_CONDITION_POINTS="${NUM_OBJECT_CONDITION_POINTS:-1024}"
NUM_TERRAIN_CONDITION_POINTS="${NUM_TERRAIN_CONDITION_POINTS:-}"
OBJECT_MESH_PATHS="${OBJECT_MESH_PATHS:-}"
TERRAIN_MESH_PATHS="${TERRAIN_MESH_PATHS:-}"
USE_ACTUAL_OBJECT_CONDITION="${USE_ACTUAL_OBJECT_CONDITION:-True}"
USE_SYNTHETIC_ROBOT_POINTCLOUD="${USE_SYNTHETIC_ROBOT_POINTCLOUD:-True}"
NUM_ROBOT_POINTS="${NUM_ROBOT_POINTS:-1024}"
# ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-both}"
ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-hands}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-/home/salty/OHM_data/assets/robots/g1/main_mesh_collision_halfspherehand.urdf}"
ACTION_FIELD="${ACTION_FIELD:-action}"
USE_DELTA_ACTION="${USE_DELTA_ACTION:-False}"

extra_args=()
if [[ -n "$NUM_CONDITION_POINTS" ]]; then
  extra_args+=(--num-condition-points "$NUM_CONDITION_POINTS")
fi
if [[ "${USE_ACTUAL_OBJECT_CONDITION,,}" == "true" ]]; then
  extra_args+=(--use-actual-object-condition)
fi
if [[ "${USE_SYNTHETIC_ROBOT_POINTCLOUD,,}" == "true" ]]; then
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
if [[ -n "$OBJECT_MESH_PATHS" ]]; then
  read -r -a object_mesh_paths <<< "$OBJECT_MESH_PATHS"
  for object_mesh_path in "${object_mesh_paths[@]}"; do
    extra_args+=(--object-mesh-path "$object_mesh_path")
  done
fi
if [[ -n "$TERRAIN_MESH_PATHS" ]]; then
  read -r -a terrain_mesh_paths <<< "$TERRAIN_MESH_PATHS"
  for terrain_mesh_path in "${terrain_mesh_paths[@]}"; do
    extra_args+=(--terrain-mesh-path "$terrain_mesh_path")
  done
fi
if [[ "${USE_DELTA_ACTION,,}" == "true" ]]; then
  extra_args+=(--use-delta-action)
fi

echo "Processing distillation data..."
echo "Input: $INPUT_DIR"
echo "Output tar: $OUTPUT"
echo "Proprio: actual wrist/ankle camera-frame poses + robot joint positions (57D)"
echo "Motion condition: retargeted reference wrists/ankles pose + remaining tracked-body positions"
echo "Condition points: total=$NUM_CONDITION_POINTS object=$NUM_OBJECT_CONDITION_POINTS terrain=${NUM_TERRAIN_CONDITION_POINTS:-0}"
echo "Use actual object condition: $USE_ACTUAL_OBJECT_CONDITION"
echo "Synthetic robot PC: $USE_SYNTHETIC_ROBOT_POINTCLOUD ($NUM_ROBOT_POINTS points, mode=$ROBOT_POINTCLOUD_MODE, $ROBOT_POINTCLOUD_PATH)"
echo "Action field: $ACTION_FIELD"
echo "Use delta action: $USE_DELTA_ACTION"

python -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT" \
  --action-field "$ACTION_FIELD" \
  "${extra_args[@]}"
