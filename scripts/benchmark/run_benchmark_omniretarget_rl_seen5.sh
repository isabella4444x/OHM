#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=results/benchmark/omniretarget_rl_seen5
MAPPING=benchmark/benchmark_omniretarget_rl_seen5_expert_groups.json
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hssim
set -u
PYTHON=python
mkdir -p "$ROOT"
cp "$MAPPING" "$ROOT/checkpoint_mapping.json"
for split in SEEN UNSEEN; do
  lower="${split,,}"
  echo "[omniretarget-rl-benchmark] starting $split on GPU 0"
  "$PYTHON" benchmark/benchmark_expert.py run \
    --manifest "benchmark/benchmark_manifest_all_obj_${split}.json" \
    --expert-groups "$MAPPING" \
    --output-dir "$ROOT/$lower" \
    --gpus 0 --num-workers 1 --num-envs 16 --num-eval-steps 2000 --overwrite-output-dir \
    2>&1 | tee -a "$ROOT/${lower}_launcher.log"
  echo "[omniretarget-rl-benchmark] completed $split"
done
