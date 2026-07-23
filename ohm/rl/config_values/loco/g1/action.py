"""Locomotion action presets for the G1 robot."""

from ohm.rl.config_types.action import ActionManagerCfg, ActionTermCfg

g1_29dof_joint_pos = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="ohm.rl.managers.action.terms.joint_control:JointPositionActionTerm",
            params={},
            scale=1.0,
            clip=None,
        ),
    }
)

g1_29dof_joint_pos_delta = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="ohm.rl.managers.action.terms.joint_control:JointPositionDeltaActionTerm",
            params={},
            # Delta actions are normalized by the robot's per-DOF action scales.
            scale=1.0,
            clip=None,
        ),
    }
)

__all__ = ["g1_29dof_joint_pos", "g1_29dof_joint_pos_delta"]
