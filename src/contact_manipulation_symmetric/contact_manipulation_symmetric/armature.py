"""Opt-in UR5e armature and speed termination settings shared by training and playback."""

ARMATURE = {
    "shoulder_pan_joint": 1.73119,
    "shoulder_lift_joint": 1.53147,
    "elbow_joint": 1.86773,
    "wrist_1_joint": 0.21349,
    "wrist_2_joint": 0.20968,
    "wrist_3_joint": 0.21081,
}


def configure_armature(env_cfg, *, use_armature=True):
    """Disable the arm speed reset for this launch and retain its threshold for logging."""
    if list(env_cfg.actions.arm_action.joint_names) != list(ARMATURE):
        raise ValueError("Armature override expects the six UR5e arm joints in observation order.")
    term = env_cfg.terminations.hand_velocity
    threshold = float(term.params["max_velocity"]) if term is not None else 1.0
    env_cfg.terminations.hand_velocity = None
    # None inherits the USD. Pin the comparison to zero even on other asset versions.
    env_cfg.scene.robot.actuators["arm"].armature = ARMATURE.copy() if use_armature else 0.0
    return threshold


def verify_armature(env, *, use_armature=True):
    """Check the physical joints in every environment once after simulator startup."""
    import torch

    robot = env.scene["robot"]
    ids, _ = robot.find_joints(list(ARMATURE), preserve_order=True)
    actual = robot.root_physx_view.get_dof_armatures()[:, ids]
    expected = actual.new_tensor(list(ARMATURE.values()) if use_armature else [0.0] * 6)
    matches = torch.isclose(actual, expected, rtol=1e-5, atol=1e-8).all(dim=1)
    if not matches.all():
        index = int((~matches).nonzero()[0, 0])
        raise RuntimeError(f"PhysX armature mismatch in env {index}: "
                           f"expected {expected.tolist()}, got {actual[index].tolist()}")
    active = env.termination_manager.active_terms
    if "hand_velocity" in active:
        raise RuntimeError("Velocity termination is still active.")
    print(f"[ARM] PhysX armature {actual[0].tolist()}, hand_velocity OFF, active terminations {active}", flush=True)
