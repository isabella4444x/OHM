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

INPUT_DIR="${INPUT_DIR:-data/collect/raw/woodchair_002}"
OUTPUT="${OUTPUT:-${OUTPUT_DIR:-data/collect/processed/woodchair_002/data.tar}}"
PROPRIO_FIELDS="${PROPRIO_FIELDS:-actor_obs robot_joint_pos}"
HAND_CONDITION_FIELDS="${HAND_CONDITION_FIELDS:-reference_command reference_body_pos_w}"
NUM_CONDITION_POINTS="${NUM_CONDITION_POINTS:-1024}"
NUM_OBJECT_CONDITION_POINTS="${NUM_OBJECT_CONDITION_POINTS:-1024}"
NUM_TERRAIN_CONDITION_POINTS="${NUM_TERRAIN_CONDITION_POINTS:-}"
OBJECT_MESH_PATHS="${OBJECT_MESH_PATHS:-}"
TERRAIN_MESH_PATHS="${TERRAIN_MESH_PATHS:-}"
USE_ACTUAL_OBJECT_CONDITION="${USE_ACTUAL_OBJECT_CONDITION:-False}"

read -r -a proprio_fields <<< "$PROPRIO_FIELDS"
read -r -a hand_condition_fields <<< "$HAND_CONDITION_FIELDS"
extra_args=()
if [[ -n "$NUM_CONDITION_POINTS" ]]; then
  extra_args+=(--num-condition-points "$NUM_CONDITION_POINTS")
fi
if [[ "${USE_ACTUAL_OBJECT_CONDITION,,}" == "true" ]]; then
  extra_args+=(--use-actual-object-condition)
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

echo "Processing distillation data..."
echo "Input: $INPUT_DIR"
echo "Output tar: $OUTPUT"
echo "Proprio fields: $PROPRIO_FIELDS"
echo "Hand/motion condition fields: $HAND_CONDITION_FIELDS"
echo "Condition points: total=$NUM_CONDITION_POINTS object=$NUM_OBJECT_CONDITION_POINTS terrain=${NUM_TERRAIN_CONDITION_POINTS:-0}"
echo "Use actual object condition: $USE_ACTUAL_OBJECT_CONDITION"

python -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT" \
  --proprio-fields "${proprio_fields[@]}" \
  --hand-condition-fields "${hand_condition_fields[@]}" \
  --action-field action \
  "${extra_args[@]}"
