#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

if [[ -f "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
  conda activate hssim
fi

INPUT="${INPUT:-data/collect/processed/woodchair_002_w_hands/data.tar}"
SAMPLE_IDX="${SAMPLE_IDX:-0}"
FPS="${FPS:-30}"

python scripts/distill/visualize_distill_data.py \
  --input "$INPUT" --sample-idx "$SAMPLE_IDX" --fps "$FPS" "$@"
