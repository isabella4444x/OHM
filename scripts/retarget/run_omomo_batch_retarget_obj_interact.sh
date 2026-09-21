#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

RAW_DATA_DIR="${RAW_DATA_DIR:-data/retargeting/demo_data/OMOMO_new}"
QPOS_DIR="${QPOS_DIR:-data/retargeting/demo_results/g1/object_interaction}"
WBT_DIR="${WBT_DIR:-data/retargeting/converted_res/object_interaction}"
CONTACT_DIR="${CONTACT_DIR:-data/retargeting/contact_res/object_interaction}"
OBJECT_DIR="${OBJECT_DIR:-assets/objects}"
OBJECT_NAME="${OBJECT_NAME:-monitor}"
MAX_WORKERS="${MAX_WORKERS:-8}"
POSTPROCESS_WORKERS="${POSTPROCESS_WORKERS:-8}"
OVERWRITE=0
SKIP_ERROR=0
POSTPROCESS_ONLY=0
SEQ_NAMES=()
declare -A SEEN_SEQ_NAMES=()

usage() {
  cat <<'EOF'
Usage: scripts/retarget/run_omomo_batch_retarget_obj_interact.sh [OPTIONS]

Batch-retarget the sequence names supplied on the command line, then convert results and compute contacts.
Existing outputs are skipped by default.

Options:
  --file-list NAME [NAME ...] Sequence names to process.
  --object-name NAME           Object name, e.g. smallbox, plasticbox, trashcan.
  --max-workers N              Parallel retarget workers (default: 8).
  --postprocess-workers N      Parallel conversion/contact workers (default: 8).
  --postprocess-only           Skip retarget and only fill converted/contact results.
  --overwrite                  Rebuild retarget, converted, and contact outputs.
  --skip-exist, --skip_exist   Skip existing outputs (default).
  --skip-error, --skip_error   Skip missing inputs and failed tasks.
  -h, --help                   Show this help.

Example:
  bash scripts/retarget/run_omomo_batch_retarget_obj_interact.sh --skip-error \
    --file-list sub2_monitor_002 sub2_monitor_005 sub2_monitor_007 sub2_monitor_009 sub3_monitor_006 sub3_monitor_015 sub3_monitor_016 sub4_suitcase_003 sub3_monitor_018 sub3_monitor_026 sub3_monitor_029 sub9_monitor_002 sub9_monitor_005 sub9_monitor_006 sub9_monitor_008 sub9_monitor_009

The data/output/object directories can also be overridden with RAW_DATA_DIR,
QPOS_DIR, WBT_DIR, CONTACT_DIR, OBJECT_DIR, and OBJECT_NAME.
EOF
}

append_seq_name() {
  local seq_name="${1%,}"
  seq_name="${seq_name#\"}"
  seq_name="${seq_name%\"}"
  seq_name="${seq_name#\'}"
  seq_name="${seq_name%\'}"
  seq_name="${seq_name##*/}"
  seq_name="${seq_name%.json}"
  seq_name="${seq_name%.pt}"
  [[ -n "$seq_name" ]] || return 0
  if [[ -z "${SEEN_SEQ_NAMES[$seq_name]+x}" ]]; then
    SEEN_SEQ_NAMES["$seq_name"]=1
    SEQ_NAMES+=("$seq_name")
  fi
}

while (($#)); do
  case "$1" in
    --file-list)
      shift
      (($#)) && [[ "$1" != --* ]] || { echo "Missing sequence names for --file-list" >&2; exit 2; }
      while (($#)) && [[ "$1" != --* ]]; do
        append_seq_name "$1"
        shift
      done
      ;;
    --object-name)
      (($# >= 2)) || { echo "Missing value for --object-name" >&2; exit 2; }
      OBJECT_NAME="$2"
      shift 2
      ;;
    --max-workers)
      (($# >= 2)) || { echo "Missing value for --max-workers" >&2; exit 2; }
      MAX_WORKERS="$2"
      shift 2
      ;;
    --postprocess-workers)
      (($# >= 2)) || { echo "Missing value for --postprocess-workers" >&2; exit 2; }
      POSTPROCESS_WORKERS="$2"
      shift 2
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    --skip-exist|--skip_exist)
      OVERWRITE=0
      shift
      ;;
    --skip-error|--skip_error)
      SKIP_ERROR=1
      shift
      ;;
    --postprocess-only|--postprocess_only)
      POSTPROCESS_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "$MAX_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "--max-workers must be a positive integer" >&2; exit 2; }
[[ "$POSTPROCESS_WORKERS" =~ ^[1-9][0-9]*$ ]] || {
  echo "--postprocess-workers must be a positive integer" >&2
  exit 2
}
((${#SEQ_NAMES[@]})) || { echo "At least one sequence name is required via --file-list" >&2; exit 2; }
if ((!POSTPROCESS_ONLY)); then
  [[ -d "$RAW_DATA_DIR" ]] || { echo "Raw data directory not found: $RAW_DATA_DIR" >&2; exit 2; }
fi

mkdir -p "$QPOS_DIR" "$WBT_DIR" "$CONTACT_DIR"

# Prevent each worker's numerical libraries from creating another large thread pool.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

retarget_args=(
  --task-type object_interaction
  --robot g1
  --data-format smplh
  --data-dir "$RAW_DATA_DIR"
  --save-dir "$QPOS_DIR"
  --task-config.object-name "$OBJECT_NAME"
  --task-config.object-dir "$OBJECT_DIR"
  --max-workers "$MAX_WORKERS"
)

if ((OVERWRITE)); then
  retarget_args+=(--overwrite)
fi
if ((SKIP_ERROR)); then
  retarget_args+=(--skip-error)
fi
retarget_args+=(--file-list "${SEQ_NAMES[@]}")

postprocess_one() {
  local task_name="$1"
  local raw_file="$RAW_DATA_DIR/${task_name}.pt"
  local retargeted_file="$QPOS_DIR/${task_name}_original.npz"
  local converted_file="$WBT_DIR/${task_name}_mj_w_obj.npz"
  local contact_file="$CONTACT_DIR/${task_name}_mj_w_obj.npz"

  if ((!POSTPROCESS_ONLY)) && [[ ! -f "$raw_file" ]]; then
    if ((SKIP_ERROR)); then
      echo "[$task_name] skipping: raw input is missing: $raw_file" >&2
      return 0
    fi
    echo "[$task_name] raw input is missing: $raw_file" >&2
    return 1
  fi

  if [[ ! -f "$retargeted_file" ]]; then
    if ((SKIP_ERROR)); then
      echo "[$task_name] skipping: retargeted result is missing: $retargeted_file" >&2
      return 0
    fi
    echo "[$task_name] retargeted result is missing: $retargeted_file" >&2
    return 1
  fi

  if ((OVERWRITE)) || [[ ! -f "$converted_file" ]]; then
    echo "[$task_name] converting retargeted result"
    if ! python -m ohm.retarget.data_conversion.convert_data_format_mj \
      --input-file "$retargeted_file" \
      --data-format smplh \
      --object-name "$OBJECT_NAME" \
      --output-fps 50 \
      --output-name "$converted_file" \
      --has_dynamic_object \
      --once; then
      if ((SKIP_ERROR)); then
        echo "[$task_name] skipping after conversion failure" >&2
        return 0
      fi
      return 1
    fi
  else
    echo "[$task_name] skipping existing converted result: $converted_file"
  fi

  if ((OVERWRITE)) || [[ ! -f "$contact_file" ]]; then
    echo "[$task_name] processing contacts"
    if ! python -m ohm.retarget.data_conversion.process_contact \
      --motion-file "$converted_file" \
      --output-file "$contact_file"; then
      if ((SKIP_ERROR)); then
        echo "[$task_name] skipping after contact-processing failure" >&2
        return 0
      fi
      return 1
    fi
  else
    echo "[$task_name] skipping existing contact result: $contact_file"
  fi
}

emit_task_names() {
  printf '%s\0' "${SEQ_NAMES[@]}"
}

export -f postprocess_one
export RAW_DATA_DIR QPOS_DIR WBT_DIR CONTACT_DIR OBJECT_NAME OVERWRITE SKIP_ERROR POSTPROCESS_ONLY

main() {
  echo "SEQUENCES=${#SEQ_NAMES[@]}"
  printf '  %s\n' "${SEQ_NAMES[@]}"
  echo "OBJECT_NAME=$OBJECT_NAME"
  echo "OVERWRITE=$OVERWRITE"
  echo "SKIP_ERROR=$SKIP_ERROR"

  if ((POSTPROCESS_ONLY)); then
    echo "=== Retargeting skipped (--postprocess-only) ==="
  else
    echo "=== Parallel retargeting ==="
    echo "MAX_WORKERS=$MAX_WORKERS"
    python -m ohm.retarget.examples.parallel_robot_retarget "${retarget_args[@]}"
  fi

  echo "=== Parallel conversion and contact processing ==="
  echo "POSTPROCESS_WORKERS=$POSTPROCESS_WORKERS"
  emit_task_names | xargs -0 -r -n 1 -P "$POSTPROCESS_WORKERS" bash -c 'postprocess_one "$1"' _

  echo "=== Batch processing complete ==="
}

main
