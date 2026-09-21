#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

source "$HOME/.holosoma_deps/miniconda3/etc/profile.d/conda.sh"
conda activate hsretargeting

TASK="${TASK:-object_interaction}"

case "$TASK" in
  object_interaction)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
    # OBJECT_URDF="${OBJECT_URDF:-assets/objects/trashcan/trashcan.urdf}"
    # QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub2_trashcan_010_original.npz}"
    # CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub2_trashcan_010_mj_w_obj.npz}"
    OBJECT_URDF="${OBJECT_URDF:-assets/objects/largetable/largetable.urdf}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub1_largetable_087_original.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub1_largetable_087_mj_w_obj.npz}"
    # OBJECT_URDF="${OBJECT_URDF:-assets/objects/woodchair/woodchair.urdf}"
    # QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub3_woodchair_002_original.npz}"
    # CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub3_woodchair_002_mj_w_obj.npz}"
    VIS_CONTACT="${VIS_CONTACT:-True}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-True}"
    ;;
  climbing)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof_spherehand.urdf}"
    OBJECT_URDF="${OBJECT_URDF:-data/retargeting/demo_data/climb/mocap_climb_seq_0/multi_boxes.urdf}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/climbing/mocap_climb/mocap_climb_seq_0_original.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/climbing/mocap_climb_seq_0_mj.npz}"
    VIS_CONTACT="${VIS_CONTACT:-True}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-False}"
    ;;
  robot_only)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
    OBJECT_URDF="${OBJECT_URDF:-}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/robot_only/sub5_whitechair_001.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-}"
    VIS_CONTACT="${VIS_CONTACT:-False}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-False}"
    ;;
  *)
    echo "Unknown TASK=$TASK. Use object_interaction, climbing, or robot_only." >&2
    exit 2
    ;;
esac

args=(
  --robot-urdf "$ROBOT_URDF"
  --qpos-npz "$QPOS_NPZ"
)

if [[ -n "$OBJECT_URDF" ]]; then
  args+=(--object-urdf "$OBJECT_URDF")
fi
if [[ -n "$CONTACT_NPZ" ]]; then
  args+=(--contact-npz "$CONTACT_NPZ")
fi
if [[ "$VIS_CONTACT" == "True" ]]; then
  args+=(--vis-contact)
else
  args+=(--no-vis-contact)
fi
if [[ "$ASSUME_OBJECT_IN_QPOS" == "True" ]]; then
  args+=(--assume-object-in-qpos)
else
  args+=(--no-assume-object-in-qpos)
fi

echo "Visualizing retarget result..."
echo "Task: $TASK"
echo "Motion: $QPOS_NPZ"
echo "Contact annotations: ${CONTACT_NPZ:-none}"
echo "Robot: $ROBOT_URDF"
echo "Object/terrain: ${OBJECT_URDF:-none}"
echo "Contact visualization: $VIS_CONTACT"

python -m ohm.retarget.viser_player "${args[@]}"
