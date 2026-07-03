"""Canonical human/robot contact points shared by retargeting and RL."""

from __future__ import annotations

from typing import NamedTuple


CONTACT_PART_NAMES = (
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "L_Knee",
    "R_Knee",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Ankle",
    "R_Ankle",
    "L_Toe",
    "R_Toe",
    "L_Wrist",
    "R_Wrist",
)
CONTACT_TARGET_NAMES = ("object", "terrain")


class ContactPointSpec(NamedTuple):
    human_keypoint: str
    mujoco_body_candidates: tuple[str, ...]
    isaac_body: str
    part: str


# These are the points used by retarget tracking and available in all G1 asset
# variants. Fixed MuJoCo hand/foot points map to the rigid Isaac body into which
# their collision geometry is merged.
G1_TRACKED_POINT_SPECS = (
    ContactPointSpec("Pelvis", ("pelvis_contour_link", "pelvis"), "pelvis", "Pelvis"),
    ContactPointSpec("L_Hip", ("left_hip_pitch_link",), "left_hip_pitch_link", "L_Hip"),
    ContactPointSpec("R_Hip", ("right_hip_pitch_link",), "right_hip_pitch_link", "R_Hip"),
    ContactPointSpec("L_Knee", ("left_knee_link",), "left_knee_link", "L_Knee"),
    ContactPointSpec("R_Knee", ("right_knee_link",), "right_knee_link", "R_Knee"),
    ContactPointSpec(
        "L_Shoulder", ("left_shoulder_roll_link",), "left_shoulder_roll_link", "L_Shoulder"
    ),
    ContactPointSpec(
        "R_Shoulder", ("right_shoulder_roll_link",), "right_shoulder_roll_link", "R_Shoulder"
    ),
    ContactPointSpec("L_Elbow", ("left_elbow_link",), "left_elbow_link", "L_Elbow"),
    ContactPointSpec("R_Elbow", ("right_elbow_link",), "right_elbow_link", "R_Elbow"),
    ContactPointSpec(
        "L_Ankle", ("left_ankle_intermediate_1_link",), "left_ankle_pitch_link", "L_Ankle"
    ),
    ContactPointSpec(
        "R_Ankle", ("right_ankle_intermediate_1_link",), "right_ankle_pitch_link", "R_Ankle"
    ),
    ContactPointSpec(
        "L_Toe", ("left_ankle_roll_sphere_5_link",), "left_ankle_roll_link", "L_Toe"
    ),
    ContactPointSpec(
        "R_Toe", ("right_ankle_roll_sphere_5_link",), "right_ankle_roll_link", "R_Toe"
    ),
    ContactPointSpec(
        "L_Wrist",
        ("left_rubber_hand_link", "left_sphere_hand_link"),
        "left_wrist_yaw_link",
        "L_Wrist",
    ),
    ContactPointSpec(
        "R_Wrist",
        ("right_rubber_hand_link", "right_sphere_hand_link"),
        "right_wrist_yaw_link",
        "R_Wrist",
    ),
)

G1_CONTACT_POINT_SPECS = G1_TRACKED_POINT_SPECS

contact_sensor_body_names = [
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]

# Pelvis      -> pelvis
# L_Hip       -> left_hip_pitch_link
# R_Hip       -> right_hip_pitch_link
# L_Knee      -> left_knee_link
# R_Knee      -> right_knee_link
# L_Shoulder  -> left_shoulder_roll_link
# R_Shoulder  -> right_shoulder_roll_link
# L_Elbow     -> left_elbow_link
# R_Elbow     -> right_elbow_link
# L_Ankle     -> left_ankle_pitch_link
# R_Ankle     -> right_ankle_pitch_link
# L_Toe       -> left_ankle_roll_link
# R_Toe       -> right_ankle_roll_link
# L_Wrist     -> left_wrist_yaw_link
# R_Wrist     -> right_wrist_yaw_link