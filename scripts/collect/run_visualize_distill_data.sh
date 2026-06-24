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

# EPISODE="${EPISODE:-data/collect/processed/largebox_pc_check}"
EPISODE="${EPISODE:-data/collect/processed/largebox_with_terrain}"
ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
FPS="${FPS:-50}"

python -m ohm.collect.Viser_visualize_data "$EPISODE" --robot-urdf "$ROBOT_URDF" --fps "$FPS" "$@"
