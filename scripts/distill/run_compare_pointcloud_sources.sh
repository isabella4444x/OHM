#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
fi

DATA_TAR="${DATA_TAR:-data/collect/processed/woodchair_002_w_hands/data.tar}"
EPISODE="${EPISODE:-0}"
FRAMES="${FRAMES:-auto}"
OBJECT_POINTCLOUD_PATH="${OBJECT_POINTCLOUD_PATH:-assets/objects/woodchair/woodchair_pc.npz}"
ROBOT_POINTCLOUD_PATH="${ROBOT_POINTCLOUD_PATH:-assets/robots/g1/pointclouds/main_mesh_collision_halfspherehand_links_pc.npz}"
ROBOT_POINTCLOUD_MODE="${ROBOT_POINTCLOUD_MODE:-auto}"
OUTPUT_DIR="${OUTPUT_DIR:-data/collect/processed/pointcloud_source_comparison}"

python scripts/distill/compare_pointcloud_sources.py \
  --data-tar "$DATA_TAR" \
  --episode "$EPISODE" \
  --frames "$FRAMES" \
  --object-pointcloud-path "$OBJECT_POINTCLOUD_PATH" \
  --robot-pointcloud-path "$ROBOT_POINTCLOUD_PATH" \
  --robot-pointcloud-mode "$ROBOT_POINTCLOUD_MODE" \
  --output-dir "$OUTPUT_DIR" \
  "$@"
