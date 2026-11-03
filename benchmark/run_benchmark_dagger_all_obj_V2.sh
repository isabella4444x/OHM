#!/usr/bin/env bash
set -eo pipefail
cd /home/jinxian/OHM
source /home/jinxian/miniconda3/etc/profile.d/conda.sh
conda activate hssim
ulimit -Sn 65536
python benchmark/benchmark_dp3.py run \
  --manifest benchmark/benchmark_dagger_all_obj_V2_manifest.json \
  --output-dir results/benchmark/student/all_obj_V2_20261029_latest \
  --gpus 5,6 --num-workers 2 \
  --video --video-length 500 --video-interval 1 \
  --overwrite-output-dir
