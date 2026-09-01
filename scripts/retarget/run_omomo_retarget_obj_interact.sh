#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Retarget one OMOMO sequence to G1, then convert it to RL-ready WBT data.
TASK_NAME="${TASK_NAME:-sub12_largebox_045}"
RAW_DATA_DIR="${RAW_DATA_DIR:-data/retargeting/demo_data/OMOMO_new}"
QPOS_DIR="${QPOS_DIR:-data/retargeting/demo_results/g1/object_interaction}"
WBT_DIR="${WBT_DIR:-data/retargeting/converted_res/object_interaction}"
CONTACT_DIR="${CONTACT_DIR:-data/retargeting/contact_res/object_interaction}"

# OBJECT_DIR="${OBJECT_DIR:-data/retargeting/models}"
OBJECT_DIR="${OBJECT_DIR:-assets/objects}"
OBJECT_NAME="${OBJECT_NAME:-largebox}"
mkdir -p "$QPOS_DIR" "$WBT_DIR" "$CONTACT_DIR"

python -m ohm.retarget.examples.robot_retarget \
  --task-type object_interaction \
  --robot g1 \
  --data-format smplh \
  --data-path "$RAW_DATA_DIR" \
  --task-name "$TASK_NAME" \
  --save-dir "$QPOS_DIR" \
  --task-config.object-name "$OBJECT_NAME" \
  --task-config.object-dir "$OBJECT_DIR"
  # \
  # --retargeter.debug \
  # --retargeter.visualize

RETARGETED_FILE="$QPOS_DIR/${TASK_NAME}_original.npz"

CONVERTED_FILE="$WBT_DIR/${TASK_NAME}_mj_w_obj.npz"
CONTACT_FILE="$CONTACT_DIR/${TASK_NAME}_mj_w_obj.npz"

echo "RETARGETED_FILE=$RETARGETED_FILE"
echo "CONVERTED_FILE=$CONVERTED_FILE"
echo "CONTACT_FILE=$CONTACT_FILE"
echo "OBJECT_NAME=$OBJECT_NAME"
ls -lh "$RETARGETED_FILE"

python -m ohm.retarget.data_conversion.convert_data_format_mj \
  --input-file "$RETARGETED_FILE" \
  --data-format smplh \
  --object-name "$OBJECT_NAME" \
  --output-fps 50 \
  --output-name "$CONVERTED_FILE" \
  --has_dynamic_object \
  --once

python -m ohm.retarget.data_conversion.process_contact \
  --motion-file "$CONVERTED_FILE" \
  --output-file "$CONTACT_FILE"
