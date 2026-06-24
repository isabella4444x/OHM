#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Retarget one OMOMO sequence to G1, then convert it to RL-ready WBT data.
SEQUENCE="${SEQUENCE:-sub5_whitechair_001}"
RAW_DATA_DIR="${RAW_DATA_DIR:-data/retargeting/demo_data/OMOMO_new}"
QPOS_DIR="${QPOS_DIR:-data/retargeting/demo_results/g1/robot_only}"
WBT_DIR="${WBT_DIR:-data/retargeting/converted_res/robot_only}"

OBJECT_DIR="${OBJECT_DIR:-data/retargeting/models}"
OBJECT_NAME="${OBJECT_NAME:-whitechair}"
mkdir -p "$QPOS_DIR" "$WBT_DIR"

# python -m ohm.retarget.examples.robot_retarget \
#   --task-type robot_only \
#   --robot g1 \
#   --data-format smplh \
#   --data-path "$RAW_DATA_DIR" \
#   --task-name "$SEQUENCE" \
#   --save-dir "$QPOS_DIR" \
#   --retargeter.debug \
#   --retargeter.visualize

python -m ohm.retarget.data_conversion.convert_data_format_mj \
  --input-file "$QPOS_DIR/$SEQUENCE.npz" \
  --data-format smplh \
  --object-name "$OBJECT_NAME" \
  --output-fps 50 \
  --output-name "$WBT_DIR/$SEQUENCE.npz" \
  --once
