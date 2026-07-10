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

EPISODE="${EPISODE:-data/collect/processed/woodchair_002_w_hands}"
ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/main_mesh_collision_halfspherehand.urdf}"
FPS="${FPS:-50}"

echo "Visualizing processed trajectories..."
echo "Input: $EPISODE"
echo "Robot URDF: $ROBOT_URDF"
echo "FPS: $FPS"

python -m ohm.collect.Viser_visualize_data "$EPISODE" --robot-urdf "$ROBOT_URDF" --fps "$FPS" "$@"
