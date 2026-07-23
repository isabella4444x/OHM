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

OBJECT_INPUTS="${OBJECT_INPUTS:-assets/objects/largebox/largebox.urdf}"
OBJECT_OUTPUTS="${OBJECT_OUTPUTS:-assets/objects/largebox/largebox_pc.npz}"
OBJECT_POINTS="${OBJECT_POINTS:-16384}"

# ROBOT_URDFS="${ROBOT_URDFS:-assets/robots/g1/main_mesh_collision_halfspherehand.urdf}"
# ROBOT_OUTPUTS="${ROBOT_OUTPUTS:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
# ROBOT_POINTS_PER_LINK="${ROBOT_POINTS_PER_LINK:-2048}"

SEED="${SEED:-42}"
OVERWRITE="${OVERWRITE:-False}"

IFS=':' read -r -a object_inputs <<< "$OBJECT_INPUTS"
IFS=':' read -r -a object_outputs <<< "$OBJECT_OUTPUTS"
# IFS=':' read -r -a robot_inputs <<< "$ROBOT_URDFS"
# IFS=':' read -r -a robot_outputs <<< "$ROBOT_OUTPUTS"

if [[ ${#object_inputs[@]} -ne ${#object_outputs[@]} ]]; then
  echo "OBJECT_INPUTS and OBJECT_OUTPUTS must contain the same number of colon-separated paths." >&2
  exit 2
fi

# if [[ ${#robot_inputs[@]} -ne ${#robot_outputs[@]} ]]; then
#   echo "ROBOT_URDFS and ROBOT_OUTPUTS must contain the same number of colon-separated paths." >&2
#   exit 2
# fi

overwrite_args=()
case "${OVERWRITE,,}" in
  true|1) overwrite_args=(--overwrite) ;;
  false|0) ;;
  *) echo "OVERWRITE must be true/false or 1/0" >&2; exit 2 ;;
esac

for index in "${!object_inputs[@]}"; do
  python scripts/distill/convert_mesh_to_pointcloud.py \
    --object-input "${object_inputs[$index]}" \
    --object-output "${object_outputs[$index]}" \
    --object-points "$OBJECT_POINTS" \
    --seed "$SEED" \
    "${overwrite_args[@]}"
done

# for index in "${!robot_inputs[@]}"; do
#   python scripts/distill/convert_mesh_to_pointcloud.py \
#     --robot-urdf "${robot_inputs[$index]}" \
#     --robot-output "${robot_outputs[$index]}" \
#     --robot-points-per-link "$ROBOT_POINTS_PER_LINK" \
#     --seed "$SEED" \
#     "${overwrite_args[@]}"
# done

echo "[INFO] Batch point-cloud conversion complete."
