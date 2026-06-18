"""Locomotion action presets for the T1 robot."""

from ohm.rl.config_types.action import ActionManagerCfg, ActionTermCfg

t1_29dof_joint_pos = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="ohm.rl.managers.action.terms.joint_control:JointPositionActionTerm",
            params={},
            scale=1.0,
            clip=None,
        ),
    }
)

__all__ = ["t1_29dof_joint_pos"]
