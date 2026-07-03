#!/usr/bin/env bash
set -euo pipefail

SOURCE="${BASH_SOURCE[0]:-${(%):-%x}}"
while [[ -h "$SOURCE" ]]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ $SOURCE != /* ]] && SOURCE="$DIR/$SOURCE"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

TASK="${TASK:-largebox}"
case "$TASK" in
  largebox)
    CHECKPOINT_DEFAULT="logs/experts/largebox/model_12000.pt"
    MOTION_FILE_DEFAULT="data/retargeting/converted_res/object_interaction/sub3_largebox_003_mj_w_obj.npz"
    OBJECT_URDF_DEFAULT="assets/objects/largebox/largebox.urdf"
    OBJECT_MESH_DEFAULT="assets/objects/largebox/largebox.obj"
    SCENE_XML_DEFAULT="assets/robots/g1/g1_29dof_w_largebox.xml"
    ;;
  trashcan)
    CHECKPOINT_DEFAULT="logs/experts/sub2_trashcan_010_mj_w_obj/model_12000.pt"
    MOTION_FILE_DEFAULT="data/retargeting/converted_res/object_interaction/sub2_trashcan_010_mj_w_obj.npz"
    OBJECT_URDF_DEFAULT="assets/objects/trashcan/trashcan.urdf"
    OBJECT_MESH_DEFAULT="assets/objects/trashcan/trashcan.obj"
    SCENE_XML_DEFAULT="assets/robots/g1/g1_29dof_w_trashcan.xml"
    ;;
  woodchair)
    CHECKPOINT_DEFAULT="logs/experts/sub3_woodchair_002_mj_w_obj/model_29999.pt"
    MOTION_FILE_DEFAULT="data/retargeting/converted_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz"
    OBJECT_URDF_DEFAULT="assets/objects/woodchair/woodchair.urdf"
    OBJECT_MESH_DEFAULT="assets/objects/woodchair/woodchair.obj"
    SCENE_XML_DEFAULT="assets/robots/g1/g1_29dof_w_woodchair.xml"
    ;;
  *)
    echo "TASK must be one of: largebox, trashcan, woodchair" >&2
    exit 2
    ;;
esac

CHECKPOINT="${CHECKPOINT:-$CHECKPOINT_DEFAULT}"
MOTION_FILE="${MOTION_FILE:-$MOTION_FILE_DEFAULT}"
CONTACT_FILE="${CONTACT_FILE:-${MOTION_FILE/\/converted_res\//\/contact_res\/}}"
OBJECT_URDF_FILE="${OBJECT_URDF_FILE:-$OBJECT_URDF_DEFAULT}"
OBJECT_MESH="${OBJECT_MESH:-$OBJECT_MESH_DEFAULT}"
SCENE_XML="${SCENE_XML:-$SCENE_XML_DEFAULT}"
PROCESS_CONTACT="${PROCESS_CONTACT:-True}"
NUM_ENVS="${NUM_ENVS:-4}"
MAX_EVAL_STEPS="${MAX_EVAL_STEPS:-}"
EVAL_PROGRESS_INTERVAL="${EVAL_PROGRESS_INTERVAL:-100}"
CONTACT_PHASE_START="${CONTACT_PHASE_START:-0.1}"
CONTACT_PHASE_END="${CONTACT_PHASE_END:-0.95}"

for path in "$CHECKPOINT" "$MOTION_FILE" "$OBJECT_URDF_FILE" "$OBJECT_MESH" "$SCENE_XML"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

case "${PROCESS_CONTACT,,}" in
  true|1)
    source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
    conda activate hsretargeting
    python -m ohm.retarget.data_conversion.process_contact \
      --motion-file "$MOTION_FILE" \
      --output-file "$CONTACT_FILE" \
      --scene-xml "$SCENE_XML" \
      --object-mesh "$OBJECT_MESH"
    ;;
  false|0) ;;
  *) echo "PROCESS_CONTACT must be true/false or 1/0" >&2; exit 2 ;;
esac

[[ -f "$CONTACT_FILE" ]] || { echo "Missing contact file: $CONTACT_FILE" >&2; exit 1; }

source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
conda activate hssim
if [[ -z "$MAX_EVAL_STEPS" ]]; then
  MOTION_FRAMES="$(python -c 'import numpy as np,sys; print(np.load(sys.argv[1])["joint_pos"].shape[0])' "$MOTION_FILE")"
  MAX_EVAL_STEPS="$((2 * MOTION_FRAMES))"
fi

echo "Running contact diagnostics"
echo "Task: $TASK"
echo "Checkpoint: $CHECKPOINT"
echo "Motion: $MOTION_FILE"
echo "Contact annotations: $CONTACT_FILE"
echo "Object URDF (IsaacSim collision/contact target): $OBJECT_URDF_FILE"
echo "Object mesh (offline desired-contact distance): $OBJECT_MESH"
echo "Scene XML (offline robot/object collision geometry): $SCENE_XML"
echo "Num envs: $NUM_ENVS; max eval steps: $MAX_EVAL_STEPS"
echo "Contact rewards: disabled (sensor recording only)"

python -m ohm.rl.eval_agent \
  --checkpoint "$CHECKPOINT" \
  --command.setup-terms.motion-command.params.motion-config.motion-file "$MOTION_FILE" \
  --command.setup-terms.motion-command.params.motion-config.contact-file "$CONTACT_FILE" \
  --robot.object.object-urdf-path "$OBJECT_URDF_FILE" \
  --simulator.config.use-contact-match True \
  --training.headless True \
  --training.num-envs "$NUM_ENVS" \
  --training.max-eval-steps "$MAX_EVAL_STEPS" \
  --training.eval-progress-interval "$EVAL_PROGRESS_INTERVAL" \
  --training.export-onnx False \
  --logger.video.enabled False \
  --contact-diagnostics.config.enabled \
  --contact-diagnostics.config.phase-start "$CONTACT_PHASE_START" \
  --contact-diagnostics.config.phase-end "$CONTACT_PHASE_END" \
  "$@"
