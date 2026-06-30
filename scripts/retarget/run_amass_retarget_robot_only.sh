#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"
# HumanEva_S3_Jog_1_stageii
# Retarget one OMOMO sequence to G1, then convert it to RL-ready WBT data.
TASK_NAME="${TASK_NAME:-ACCAD_Male2MartialArtsPunches_c3d_E13_-_body_cross_left_stageii}"
RAW_DATA_DIR="${RAW_DATA_DIR:-data/retargeting/demo_data/amass_smplx_processed}"
QPOS_DIR="${QPOS_DIR:-data/retargeting/demo_results/g1/robot_only/amass_smplx}"
WBT_DIR="${WBT_DIR:-data/retargeting/converted_res/robot_only}"

# OBJECT_DIR="${OBJECT_DIR:-data/retargeting/models}"
# OBJECT_NAME="${OBJECT_NAME:-whitechair}"
mkdir -p "$QPOS_DIR" "$WBT_DIR"

python -m ohm.retarget.examples.robot_retarget \
  --data_path "$RAW_DATA_DIR"  \
  --task-type robot_only \
  --task-name "$TASK_NAME"  \
  --data_format smplx \
  --task-config.ground-range -10 10 \
  --save_dir "$QPOS_DIR" \
  --retargeter.debug \
  --retargeter.visualize

RETARGETED_FILE="$QPOS_DIR/${TASK_NAME}.npz"
CONVERTED_FILE="$WBT_DIR/${TASK_NAME}_mj_fps50.npz"

echo "RETARGETED_FILE=$RETARGETED_FILE"
echo "CONVERTED_FILE=$CONVERTED_FILE"

python -m ohm.retarget.data_conversion.convert_data_format_mj \
  --input-file "$RETARGETED_FILE" \
  --data-format smplx \
  --object_name "ground" \
  --output-fps 50 \
  --output-name "$CONVERTED_FILE" \
  --once