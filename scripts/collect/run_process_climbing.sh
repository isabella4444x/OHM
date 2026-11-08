#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

CLIMBING_GROUP="${CLIMBING_GROUP:-mocap_climb_seq_1_mj_w_c_random}"
DATASET_NAME="${DATASET_NAME:-climbing_${CLIMBING_GROUP}_pc}"
INPUT_DIR="${INPUT_DIR:-data/collect/raw/$DATASET_NAME}"
OUTPUT="${OUTPUT:-data/collect/processed/$DATASET_NAME/data.tar}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ROOT:-$HOME/miniconda3}/envs/${CONDA_ENV_NAME:-hssim}/bin/python}"

[[ -f "$INPUT_DIR/data.tar" ]] || { echo "Missing raw data: $INPUT_DIR/data.tar" >&2; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { echo "Missing Python: $PYTHON_BIN" >&2; exit 1; }

"$PYTHON_BIN" "$SCRIPT_DIR/multi_dataset_info.py" "$INPUT_DIR" --anonymous --quiet

"$PYTHON_BIN" -m ohm.collect.process \
  --input "$INPUT_DIR" \
  --output "$OUTPUT" \
  --use-joints-condition true \
  --with-base true \
  --relative-pose-to-base true \
  --pc-frame cam \
  --include-vel \
  --include-prev \
  --no-use-depth \
  --no-use-synthetic-robot-pointcloud \
  --num-condition-points 1024 \
  --num-object-condition-points 1024 \
  --num-terrain-condition-points 0 \
  --anonymize-source-routing \
  --no-require-exact-state \
  --min-epi-len 15 \
  "$@"

"$PYTHON_BIN" "$SCRIPT_DIR/multi_dataset_info.py" "$OUTPUT" --anonymous
