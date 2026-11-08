#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." >/dev/null && pwd)"
cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hsretargeting

TASK="${TASK:-climbing}"

case "$TASK" in
  object_interaction)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
    # OBJECT_URDF="${OBJECT_URDF:-assets/objects/trashcan/trashcan.urdf}"
    # QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub2_trashcan_010_original.npz}"
    # CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub2_trashcan_010_mj_w_obj.npz}"
    # OBJECT_URDF="${OBJECT_URDF:-assets/objects/whitechair/whitechair.urdf}"
    # QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub4_whitechair_000_original.npz}"
    # CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub4_whitechair_000_mj_w_obj.npz}"
    OBJECT_URDF="${OBJECT_URDF:-assets/objects/largebox/largebox.urdf}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/object_interaction/sub3_largebox_004_original.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/object_interaction/sub3_largebox_004_mj_w_obj.npz}"
    VIS_CONTACT="${VIS_CONTACT:-True}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-True}"
    ;;
  climbing)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof_spherehand.urdf}"
    OBJECT_URDF="${OBJECT_URDF:-data/retargeting/demo_data/climb/mocap_climb_seq_0/multi_boxes.urdf}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/climbing/mocap_climb/mocap_climb_seq_0_original.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/climbing/mocap_climb_seq_0_mj.npz}"

    # OBJECT_URDF="${OBJECT_URDF:-data/retargeting/demo_results/g1/climbing/hf_short15_retarget/scenes/hf_climb_27/multi_boxes_scaled_0.74_0.74_0.74.urdf}"
    # QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/climbing/hf_short15_retarget/hf_climb_27_original.npz}"
    # CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/climbing/hf_short15_retarget/hf_climb_27_mj.npz}"

    VIS_CONTACT="${VIS_CONTACT:-True}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-False}"
    ;;
  robot_only)
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/g1_29dof.urdf}"
    OBJECT_URDF="${OBJECT_URDF:-}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/demo_results/g1/robot_only/omomo/sub3_largebox_003.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-}"
    VIS_CONTACT="${VIS_CONTACT:-False}"
    ASSUME_OBJECT_IN_QPOS="${ASSUME_OBJECT_IN_QPOS:-False}"
    ;;
  sitting|sit)
    OBJECT="${OBJECT:-four_leg_stool}"
    case "$OBJECT" in
      four_leg_stool_raised) OBJECT=four_leg_stool ;;
      woodchair_raised) OBJECT=woodchair ;;
      whitechair_raised) OBJECT=whitechair ;;
    esac
    SIT_SEQ="${SIT_SEQ:-CMU_SitHighStoolStandUp_13_01}"
    # SIT_SEQ accepts a source name or converted filename (with/without .npz).
    if [[ -n "${QPOS_NPZ:-}" ]]; then
      SIT_SEQ="$(basename -- "$QPOS_NPZ")"
    fi
    SIT_SEQ="${SIT_SEQ%.npz}"
    [[ "$SIT_SEQ" == *_mj_fps50 ]] || SIT_SEQ="${SIT_SEQ}_mj_fps50"
    ROBOT_URDF="${ROBOT_URDF:-assets/robots/g1/main_mesh_collision_halfspherehand.urdf}"
    QPOS_NPZ="${QPOS_NPZ:-data/retargeting/converted_res/sitting/${OBJECT}/${SIT_SEQ}.npz}"
    CONTACT_NPZ="${CONTACT_NPZ:-data/retargeting/contact_res/sitting/${OBJECT}/${SIT_SEQ}.npz}"
    case "$OBJECT" in
      four_leg_stool)
        if [[ -z "${OBJECT_URDF:-}" ]]; then
          OBJECT_URDF="assets/scenes/sitting/${SIT_SEQ}/four_leg_stool/four_leg_stool.urdf"
          if [[ ! -f "$OBJECT_URDF" ]]; then
            OBJECT_URDF="assets/scenes/sitting/${SIT_SEQ}/four_leg_stool.urdf"
          fi
        fi
        ;;
      woodchair|whitechair)
        OBJECT_URDF="${OBJECT_URDF:-assets/scenes/sitting/${SIT_SEQ}/${OBJECT}_candidate/${OBJECT}_fixed_decomposed.urdf}"
        ;;
      *)
        echo "Unknown OBJECT=$OBJECT. Use four_leg_stool, woodchair, or whitechair." >&2
        exit 2
        ;;
    esac
    VIS_CONTACT="${VIS_CONTACT:-True}"
    ASSUME_OBJECT_IN_QPOS="False"
    ;;
  *)
    echo "Unknown TASK=$TASK. Use object_interaction, climbing, robot_only, or sitting." >&2
    exit 2
    ;;
esac

[[ -f "$QPOS_NPZ" ]] || { echo "Missing motion file: $QPOS_NPZ" >&2; exit 3; }
[[ -z "${OBJECT_URDF:-}" || -f "$OBJECT_URDF" ]] || { echo "Missing object URDF: $OBJECT_URDF" >&2; exit 3; }

[[ -f "$ROBOT_URDF" ]] || { echo "Missing robot URDF: $ROBOT_URDF" >&2; exit 3; }
[[ -z "${CONTACT_NPZ:-}" || -f "$CONTACT_NPZ" ]] || { echo "Missing contact file: $CONTACT_NPZ" >&2; exit 3; }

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

# Validate assets and motion loading without opening a server.
if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
  python - "$ROBOT_URDF" "$OBJECT_URDF" "$QPOS_NPZ" "$CONTACT_NPZ" <<'PY_CHECK'
import sys
import yourdfpy
from ohm.retarget.viser_player import load_npz
robot, obj, motion, contact = sys.argv[1:]
yourdfpy.URDF.load(robot, load_meshes=True, build_scene_graph=True)
if obj:
    yourdfpy.URDF.load(obj, load_meshes=True, build_scene_graph=True)
qpos, fps, _, contacts = load_npz(motion, contact or None)
for source, data in contacts.items():
    if len(data["contact"]) != len(qpos):
        raise ValueError(f"{source} contact/motion frame count mismatch")
print(f"Validated: {len(qpos)} frames, {fps} FPS, qpos={qpos.shape}")
PY_CHECK
  exit 0
fi
python -m ohm.retarget.viser_player "${args[@]}"
