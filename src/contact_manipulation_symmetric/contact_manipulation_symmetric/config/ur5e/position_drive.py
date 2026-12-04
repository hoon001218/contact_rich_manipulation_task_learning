"""UR5e implicit position drive used by the controller comparison projects."""

from isaaclab.actuators import ImplicitActuatorCfg


def make_position_arm_drive(arm_joints, reference_actuator):
    # UR5e_CFG in examples/Sweeping-Policy-DRL-Sim-Train, ordered from shoulder to wrist.
    return ImplicitActuatorCfg(
        joint_names_expr=arm_joints,
        effort_limit_sim=reference_actuator.effort_limit_sim,
        velocity_limit_sim=reference_actuator.velocity_limit_sim,
        stiffness=dict(zip(arm_joints, (3328.7, 4989.4, 2394.2, 3500.2, 3174.8, 3032.4), strict=True)),
        damping=dict(zip(arm_joints, (368.8, 561.2, 274.1, 396.2, 363.1, 345.0), strict=True)),
    )
