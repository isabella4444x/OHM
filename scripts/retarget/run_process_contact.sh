#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
conda activate hsretargeting

MOTION_FILE="${MOTION_FILE:-data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz}"
SCENE_XML="${SCENE_XML:-}"
OUTPUT_FILE="${OUTPUT_FILE:-}"
CONTACT_THRESHOLD="${CONTACT_THRESHOLD:-0.03}"
OBJECT_CONTACT_THRESHOLD="${OBJECT_CONTACT_THRESHOLD:-$CONTACT_THRESHOLD}"
TERRAIN_CONTACT_THRESHOLD="${TERRAIN_CONTACT_THRESHOLD:-$CONTACT_THRESHOLD}"
DISTANCE_LIMIT="${DISTANCE_LIMIT:-0.25}"
HUMAN_WRIST_OBJECT_RADIUS="${HUMAN_WRIST_OBJECT_RADIUS:-0.04}"

args=(
  --motion-file "$MOTION_FILE"
  --object-contact-threshold "$OBJECT_CONTACT_THRESHOLD"
  --terrain-contact-threshold "$TERRAIN_CONTACT_THRESHOLD"
  --distance-limit "$DISTANCE_LIMIT"
  --human-wrist-object-radius "$HUMAN_WRIST_OBJECT_RADIUS"
)
if [[ -n "$OUTPUT_FILE" ]]; then
  args+=(--output-file "$OUTPUT_FILE")
fi
if [[ -n "$SCENE_XML" ]]; then
  args+=(--scene-xml "$SCENE_XML")
fi

echo "Computing motion contacts..."
echo "Motion: $MOTION_FILE"
echo "Scene: ${SCENE_XML:-auto}"
echo "Output: ${OUTPUT_FILE:-mirrored under data/retargeting/contact_res}"
echo "Thresholds: object=$OBJECT_CONTACT_THRESHOLD terrain=$TERRAIN_CONTACT_THRESHOLD"
echo "Human wrist object radius: $HUMAN_WRIST_OBJECT_RADIUS"

python -m ohm.retarget.data_conversion.process_contact "${args[@]}"
