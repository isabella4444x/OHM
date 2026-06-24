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

INPUT_DIR="${INPUT_DIR:-data/mocap/rollout}"
OUTPUT_DIR="${OUTPUT_DIR:-data/distill/processed}"
OBSERVATION_FIELDS="${OBSERVATION_FIELDS:-}"
CONDITION_FIELDS="${CONDITION_FIELDS:-}"
NUM_CONDITION_POINTS="${NUM_CONDITION_POINTS:-}"
NUM_OBJECT_CONDITION_POINTS="${NUM_OBJECT_CONDITION_POINTS:-}"
NUM_TERRAIN_CONDITION_POINTS="${NUM_TERRAIN_CONDITION_POINTS:-}"
OBJECT_MESH_PATHS="${OBJECT_MESH_PATHS:-}"
TERRAIN_MESH_PATHS="${TERRAIN_MESH_PATHS:-}"

if [[ -z "$OBSERVATION_FIELDS" || -z "$CONDITION_FIELDS" ]]; then
  echo "Set OBSERVATION_FIELDS and CONDITION_FIELDS after choosing the student data contract."
  echo "Example candidate only:"
  echo "  OBSERVATION_FIELDS='observation_actor_obs_base_ang_vel observation_actor_obs_dof_pos observation_actor_obs_dof_vel observation_actor_obs_actions'"
  echo "  CONDITION_FIELDS='reference_command reference_body_pos_relative_w reference_body_quat_relative_w'"
  exit 2
fi

read -r -a observation_fields <<< "$OBSERVATION_FIELDS"
read -r -a condition_fields <<< "$CONDITION_FIELDS"
extra_args=()
if [[ -n "$NUM_CONDITION_POINTS" ]]; then
  extra_args+=(--num-condition-points "$NUM_CONDITION_POINTS")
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

python -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --observation-fields "${observation_fields[@]}" \
  --condition-fields "${condition_fields[@]}" \
  --action-field action \
  "${extra_args[@]}"
