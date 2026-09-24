#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

# Edit this array to select motions, or pass --file-list / --motion-files NAME...
# Command-line selection replaces this array. Use --all for the entire input dir.
# Names are relative to RAW_DATA_DIR; quote names containing spaces or parentheses.
MOTION_FILES=(
  ACCAD/ACCAD_crouch1_Female1
  ACCAD/ACCAD_crouch2_Female1
  ACCAD/ACCAD_crouch3_Male1
  ACCAD/ACCAD_crouch4_Male1
  ACCAD/ACCAD_crouch5_Male2
  ACCAD/ACCAD_crouch6_Male2
)

# Editable defaults; environment variables override these defaults, CLI wins last.
RAW_DATA_DIR="${RAW_DATA_DIR:-data/retargeting/demo_data/amass_smplx_processed}"
QPOS_DIR="${QPOS_DIR:-data/retargeting/demo_results/g1/robot_only/amass_smplx}"
WBT_DIR="${WBT_DIR:-data/retargeting/converted_res/robot_only}"
CONTACT_DIR="${CONTACT_DIR:-data/retargeting/contact_res/robot_only}"
LOG_DIR="${LOG_DIR:-}"  # Empty: logs/retarget/amass/<timestamp>_<pid>
MAX_WORKERS="${MAX_WORKERS:-8}"
POSTPROCESS_WORKERS="${POSTPROCESS_WORKERS:-8}"
OUTPUT_FPS="${OUTPUT_FPS:-50}"
CONTACT_THRESHOLD="${CONTACT_THRESHOLD:-0.03}"
PYTHON="${PYTHON:-python}"
# Remaining options: --postprocess-only, --overwrite, --skip-exist, --skip-error,
# --dry-run. Run with --help for all options. Existing outputs are reused by default.
# Example:
# bash scripts/retarget/run_amass_batch_retarget_robot_only.sh --file-list ACCAD_Male2General_c3d_A3-_Swing_arms_stageii --max-workers 4

ARGS=(
  --dataset amass
  --raw-data-dir "$RAW_DATA_DIR"
  --qpos-dir "$QPOS_DIR"
  --wbt-dir "$WBT_DIR"
  --contact-dir "$CONTACT_DIR"
  --max-workers "$MAX_WORKERS"
  --postprocess-workers "$POSTPROCESS_WORKERS"
  --output-fps "$OUTPUT_FPS"
  --contact-threshold "$CONTACT_THRESHOLD"
)
[[ -z "$LOG_DIR" ]] || ARGS+=(--log-dir "$LOG_DIR")
CLI_SELECTION=0
for ARG in "$@"; do
  case "$ARG" in
    --file-list|--file-list=*|--motion-files|--motion-files=*|--motion_files|--motion_files=*|--all)
      CLI_SELECTION=1 ;;
  esac
done
if (( !CLI_SELECTION && ${#MOTION_FILES[@]} )); then
  ARGS+=(--file-list "${MOTION_FILES[@]}")
fi
exec "$PYTHON" "$SCRIPT_DIR/batch_retarget.py" "${ARGS[@]}" "$@"
