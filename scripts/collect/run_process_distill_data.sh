#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

INPUT_DIR="${INPUT_DIR:-data/mocap/rollout}"
OUTPUT_DIR="${OUTPUT_DIR:-data/distill/processed}"
OBSERVATION_FIELDS="${OBSERVATION_FIELDS:-}"
CONDITION_FIELDS="${CONDITION_FIELDS:-}"

if [[ -z "$OBSERVATION_FIELDS" || -z "$CONDITION_FIELDS" ]]; then
  echo "Set OBSERVATION_FIELDS and CONDITION_FIELDS after choosing the student data contract."
  echo "Example candidate only:"
  echo "  OBSERVATION_FIELDS='observation_actor_obs_base_ang_vel observation_actor_obs_dof_pos observation_actor_obs_dof_vel observation_actor_obs_actions'"
  echo "  CONDITION_FIELDS='reference_command reference_body_pos_relative_w reference_body_quat_relative_w'"
  exit 2
fi

read -r -a observation_fields <<< "$OBSERVATION_FIELDS"
read -r -a condition_fields <<< "$CONDITION_FIELDS"

python -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT_DIR" \
  --observation-fields "${observation_fields[@]}" \
  --condition-fields "${condition_fields[@]}" \
  --action-field action
