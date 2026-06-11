"""Default task configurations for ohm.play."""

from __future__ import annotations

from ohm.play.config.config_types.task import TaskConfig

# Locomotion task
locomotion = TaskConfig(
    model_path="",  # Must be provided by user
    rl_rate=50,
    policy_action_scale=0.25,
    use_phase=True,
    gait_period=1.0,
    desired_base_height=0.75,
    residual_upper_body_action=False,
    domain_id=0,
    interface="lo",
    velocity_input="keyboard",
    state_input="keyboard",
    joystick_type="xbox",
    joystick_device=0,
)

# Whole-body tracking task
wbt = TaskConfig(
    model_path="",  # Must be provided by user
    rl_rate=50,
    policy_action_scale=1.0,
    action_scales_by_effort_limit_over_p_gain=True,
    use_phase=False,
    gait_period=1.0,
    desired_base_height=0.75,
    residual_upper_body_action=False,
    domain_id=0,
    interface="lo",
    velocity_input="keyboard",
    state_input="keyboard",
    joystick_type="xbox",
    joystick_device=0,
)

# Safety locomotion (FastSAC) — used as default secondary for dual-mode
safety_locomotion_g1 = TaskConfig(
    model_path="",
    rl_rate=50,
    policy_action_scale=0.25,
    use_phase=True,
    gait_period=1.0,
    desired_base_height=0.75,
    residual_upper_body_action=False,
    domain_id=0,
    interface="lo",
    velocity_input="keyboard",
    state_input="keyboard",
    joystick_type="xbox",
    joystick_device=0,
)

DEFAULTS = {
    "locomotion": locomotion,
    "wbt": wbt,
    "safety_locomotion_g1": safety_locomotion_g1,
}
