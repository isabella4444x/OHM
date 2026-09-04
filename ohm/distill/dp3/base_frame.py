"""Versioned student base-frame contract; distinct from the simulator root."""
from omegaconf import OmegaConf

BASE_BODY_NAME = "torso_link"
BASE_COORDINATE_FRAME = "torso"
BASE_FRAME_CONVENTION = "torso_full_v1"


def validate_dataset_base_frame(metadata):
    """Validate metadata even when only schema, not training arrays, is loaded."""
    if any(metadata.get(k, False) for k in ("with_base", "relative_pose_to_base", "include_vel")) or metadata.get("pc_frame") == "base":
        if metadata.get("base_frame_convention") != BASE_FRAME_CONVENTION or metadata.get("base_body_name") != BASE_BODY_NAME:
            raise ValueError(
                "Processed dataset has an old/unspecified base frame; expected "
                "torso_full_v1 with torso_link. Point to reprocessed/newly collected data."
            )


def simulator_torso_ang_vel_w(simulator):
    """Actual torso velocity; never substitute articulation-root velocity."""
    names = list(simulator.body_names)
    if BASE_BODY_NAME not in names:
        raise KeyError(f"Missing student base body {BASE_BODY_NAME!r}")
    return simulator._rigid_body_ang_vel[:, names.index(BASE_BODY_NAME)]


def validate_student_base_frame(cfg):
    def get(name, default=None):
        return OmegaConf.select(cfg, name, default=OmegaConf.select(cfg, "task." + name, default=default))
    if get("with_base", False) or get("relative_pose_to_base", False) or get("include_vel", False) or get("pc_frame") == "base":
        if get("base_frame_convention") != BASE_FRAME_CONVENTION or get("base_body_name", BASE_BODY_NAME) != BASE_BODY_NAME:
            raise ValueError(
                "Student checkpoint/config uses the old or unspecified base frame. "
                "Expected torso_full_v1 (torso_link, full roll/pitch/yaw). "
                "Reprocess/recollect as needed and retrain; do not relabel an old checkpoint."
            )
