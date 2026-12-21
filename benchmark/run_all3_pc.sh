#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
task=${1:-all}
split=${2:-all}
case "$task" in all) tasks=(object_interaction climbing sitting);; object_interaction|climbing|sitting) tasks=("$task");; *) echo "Invalid task" >&2;exit 2;; esac
case "$split" in all) splits=(SEEN UNSEEN);; SEEN|UNSEEN) splits=("$split");; *) echo "Invalid split" >&2;exit 2;; esac
shift "$(( $#<2 ? $# : 2 ))"
ckpt=${CHECKPOINT:-checkpoints/ohm_all3_pc_epoch0250.ckpt}
[[ -f $ckpt ]] || { echo "Missing $ckpt" >&2;exit 1; }
out=${OUTPUT_DIR:-results/benchmark/all3_pc_$(date +%Y%m%d_%H%M%S)}
for t in "${tasks[@]}"; do
  flags=()
  if [[ $t == sitting ]];then
    flags=(--object-translation-m none --object-rotation-rad none --reference-height-m 0.3 --reference-gravity-error 0.8)
  fi
  for s in "${splits[@]}";do
    python benchmark/benchmark_dp3.py run --manifest "benchmark/all3_${t}_$s.json" \
      --checkpoint "$(realpath "$ckpt")" --output-dir "$out/$t/$s" --gpus "${GPUS:-0}" "${flags[@]}" "$@"
  done
done
