"""Read-only row-0 snapshots for playback's pre-reset RecorderTerm callback.

Importing this helper starts no simulator and imports neither Isaac Lab nor
Torch. Existing tensor slices are copied to CPU; all diagnostic transforms use
NumPy. Sensor readers, task transitions, contact views and physics are never
advanced here. Returned arrays own their storage and contain no pickle objects.
"""

from __future__ import annotations

import sys

import numpy as np


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


def _row(value):
    return _numpy(value[0])


def _optional(owner, name, shape, *, dtype=np.float32):
    value = getattr(owner, name, None)
    if value is None:
        fill = False if np.issubdtype(dtype, np.bool_) else np.nan
        return np.full(shape, fill, dtype=dtype)
    return _row(value)


def _asset(env, name):
    try:
        return env.scene[name]
    except KeyError:
        return None


def _context(env):
    env = getattr(env, "unwrapped", env)
    state = getattr(env, "_contact_mdp", None)
    if state is None or not getattr(state, "ready", False) or state.bindings is None:
        raise RuntimeError("Capture playback state only after the task's first reset has initialized its bindings.")
    if state.last_step != env.common_step_counter:
        raise RuntimeError("Capture playback state after native reward/termination computation and before auto-reset.")
    return env, state, state.bindings


def _pad_names(env, reader):
    sensor = getattr(reader, "tactile", None) or _asset(env, "tactile_contact")
    names = list(getattr(sensor, "body_names", ()))
    ids = getattr(reader, "tactile_ids", None)
    if ids is not None:
        return [names[int(i)] for i in _numpy(ids).reshape(-1)]
    return names


def _quat_multiply(a, b):
    w = a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    xyz = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((w, xyz), axis=-1)


def _quat_apply(q, vector):
    cross = 2 * np.cross(q[..., 1:], vector)
    return vector + q[..., :1] * cross + np.cross(q[..., 1:], cross)


def capture_state(env, policy_action) -> dict[str, np.ndarray]:
    """Copy one completed control transition, including a terminal transition.

    Invoke from native ``RecorderTerm.record_post_step``: that callback runs
    after rewards/terminations and before automatic reset. Pool-indexed object
    arrays have fixed capacity; inactive OBB entries are NaN and explicitly
    masked. Raw reactions, calibrated measurements and observation F/T values
    are distinct. No GPU reduction or diagnostic kernel is launched here.
    """
    env, state, binding = _context(env)
    robot, objects = binding.robot, binding.objects
    data, object_data = robot.data, objects.data
    runtime = getattr(env, "_episode_reset", None)
    reader = getattr(env, "task_sensor_reader", None)
    sensor_batch = getattr(reader, "batch", None)
    contact = getattr(env, "_blocker_contact_hold", None)
    count, joints = objects.num_objects, len(robot.joint_names)
    history = _row(state.history)[0]
    policy = _numpy(policy_action)
    if policy.ndim == 2:
        policy = policy[0].copy()
    if policy.shape != (12,):
        raise ValueError(f"Playback policy action must have 12 channels, got {policy.shape}.")

    origin = _row(env.scene.env_origins)
    arrays = {
        "control_step": np.asarray(env.common_step_counter, dtype=np.int64),
        "simulation_time_s": np.asarray(env.sim.current_time, dtype=np.float64),
        "control_dt_s": np.asarray(env.step_dt, dtype=np.float64),
        "episode_step": _row(env.episode_length_buf),
        "episode_elapsed_s": _row(state.elapsed_time),
        "episode_reset_count": _optional(runtime, "reset_counts", (), dtype=np.float64),
        "scene_generation": np.asarray(getattr(runtime, "scene_generation", -1), dtype=np.int64),
        "env_origin_w": origin,
        "access_region_xy_w": _row(state.access_region) + origin[[0, 0, 1, 1]],
        "object_link_pose_w": _row(object_data.object_link_pose_w),
        "object_com_velocity_w": _row(object_data.object_com_vel_w),
        "object_active": np.zeros(count, dtype=bool),
        "object_target": np.zeros(count, dtype=bool),
        "object_blocker": np.zeros(count, dtype=bool),
        "object_obb_center_w": np.full((count, 3), np.nan, dtype=np.float32),
        "object_initial_obb_center_w": np.full((count, 3), np.nan, dtype=np.float32),
        "object_initial_obb_rotation_w": np.full((count, 4), np.nan, dtype=np.float32),
        "object_obb_rotation_w": np.full((count, 4), np.nan, dtype=np.float32),
        "object_obb_corners_w": np.full((count, 8, 3), np.nan, dtype=np.float32),
        "object_obb_valid": np.zeros(count, dtype=bool),
        "robot_root_pose_w": _row(data.root_link_pose_w),
        "robot_body_pose_w": _row(data.body_link_pose_w),
        "robot_joint_position": _row(data.joint_pos),
        "robot_joint_velocity": _row(data.joint_vel),
        "robot_joint_position_target": _optional(data, "joint_pos_target", (joints,)),
        "robot_joint_velocity_target": _optional(data, "joint_vel_target", (joints,)),
        "robot_joint_effort_target": _optional(data, "joint_effort_target", (joints,)),
        "robot_joint_computed_torque": _optional(data, "computed_torque", (joints,)),
        "robot_joint_applied_torque": _optional(data, "applied_torque", (joints,)),
        "shelf_pose_w": _row(binding.shelf.data.root_link_pose_w),
        "eef_pose_b": _row(state.tcp_pose_b),
        "ft_raw_reaction_sensor": _optional(sensor_batch, "ideal_wrench", (6,)),
        "ft_raw_valid": _optional(sensor_batch, "wrench_valid", (), dtype=bool),
        "ft_measured_sensor": _row(state.previous_wrench),
        "ft_compensated_observation_sensor": history[31:37] * _numpy(binding.ranges),
        "tactile_force_w": _optional(sensor_batch, "tactile_force", (17, 3)),
        "tactile_valid": _optional(sensor_batch, "tactile_valid", (17,), dtype=bool),
        "tactile_blocker_force_w": np.full((17, 3), np.nan, dtype=np.float32),
        "tactile_blocker_valid": np.zeros(17, dtype=bool),
        "tactile_blocker_contact": np.zeros(17, dtype=bool),
        "tactile_blocker_collection_index": np.full(17, -2, dtype=np.int64),
        "policy_action": policy,
        "manager_action": _row(env.action_manager.action),
        "accepted_action": history[54:66].copy(),
        "reward_total": _optional(env, "reward_buf", ()),
        "terminated": _optional(env, "reset_terminated", (), dtype=bool),
        "truncated": _optional(env, "reset_time_outs", (), dtype=bool),
        "done": _optional(env, "reset_buf", (), dtype=bool),
        "task_success": _row(state.success),
        "task_failure": _row(state.failure),
        "task_failure_reasons": _row(state.failure_reasons),
        "task_clearance_quality": _row(state.clearance_quality),
        "task_blocker_overlap_m2": _row(state.blocker_overlap),
        "task_target_protected": _row(state.target_protected),
        "task_raw_goal": _row(state.raw_goal),
        "task_completion_valid": _row(state.completion_valid),
        "task_stable_count": _row(state.stable_count),
    }

    # Match events.object_geometry on CPU, including off-center USD link
    # origins and each asset's canonical upright correction. Retain pool axes.
    ids = _row(binding.object_ids).astype(np.int64)
    active = _row(state.active).astype(bool)
    if np.any(active & ((ids < 0) | (ids >= count))):
        raise ValueError("Active task object refers to an invalid collection index.")
    slots = np.flatnonzero(active)
    pool = ids[slots]
    if np.unique(pool).size != pool.size:
        raise ValueError("Active task object slots must map to distinct collection indices.")
    arrays["object_active"][pool] = True
    arrays["object_target"][pool] = _row(state.target)[slots]
    arrays["object_blocker"][pool] = _row(state.blocker)[slots]
    poses = arrays["object_link_pose_w"][pool]
    upright_inverse = _row(binding.upright)[slots]
    upright_inverse[..., 1:] *= -1
    rotation = _quat_multiply(poses[..., 3:7], upright_inverse)
    centers = poses[..., :3] + _quat_apply(rotation, _row(binding.local_center)[slots])
    corners = poses[:, None, :3] + _quat_apply(rotation[:, None, :], _row(binding.local_corners)[slots])
    arrays["object_obb_center_w"][pool] = centers
    arrays["object_initial_obb_center_w"][pool] = _row(state.initial_center)[slots]
    arrays["object_initial_obb_rotation_w"][pool] = _row(state.initial_rotation)[slots]
    arrays["object_obb_rotation_w"][pool] = rotation
    arrays["object_obb_corners_w"][pool] = corners
    arrays["object_obb_valid"][pool] = np.isfinite(corners).all(axis=(1, 2)) & np.isfinite(centers).all(axis=1)

    body_pose = arrays["robot_body_pose_w"]
    arrays["eef_pose_w"] = body_pose[int(binding.tcp_id)].copy()
    arrays["ft_sensor_pose_w"] = body_pose[int(binding.sensor_id)].copy()
    body_index = {name: index for index, name in enumerate(robot.body_names)}
    pad_names = _pad_names(env, reader)
    pad_pose = np.full((17, 7), np.nan, dtype=np.float32)
    for i, name in enumerate(pad_names[:17]):
        if name in body_index:
            pad_pose[i] = body_pose[body_index[name]]
    arrays["tactile_pad_pose_w"] = pad_pose
    arrays["hand_palm_pose_w"] = (body_pose[body_index["right_plam_force_sensor"]].copy()
                                   if "right_plam_force_sensor" in body_index else np.full(7, np.nan, dtype=np.float32))
    threshold = float(state.cfg.tactile_threshold)
    arrays["tactile_contact"] = arrays["tactile_valid"] & (np.linalg.norm(arrays["tactile_force_w"], axis=-1) > threshold)
    # Read the existing cached pair force, never call blocker_force_w's lazy
    # property or create/rebind a native contact view for video diagnostics.
    sensor = getattr(contact, "sensor", None)
    force = getattr(sensor, "_blocker_force_w", None)
    if force is not None and getattr(contact, "last_step", -1) == env.common_step_counter:
        native_force = _row(force)
        pad_ids = _numpy(contact.pad_ids).astype(np.int64)
        pair = native_force[pad_ids]
        valid = arrays["tactile_valid"] & np.isfinite(pair).all(axis=-1)
        arrays["tactile_blocker_force_w"] = pair.copy()
        arrays["tactile_blocker_valid"] = valid
        arrays["tactile_blocker_contact"] = valid & (np.linalg.norm(pair, axis=-1) > threshold)
        arrays["tactile_blocker_collection_index"][valid] = -1
        arrays["tactile_blocker_collection_index"][arrays["tactile_blocker_contact"]] = int(contact.blocker_id)

    manager = getattr(env, "termination_manager", None)
    terms = list(getattr(manager, "active_terms", ()))
    arrays["termination_terms"] = np.asarray([bool(_row(manager.get_term(name))) for name in terms], dtype=bool)
    reward = getattr(env, "reward_manager", None)
    step_reward = getattr(reward, "_step_reward", None)
    arrays["reward_contributions"] = (_row(step_reward) * float(env.step_dt) if step_reward is not None
                                       else np.full(len(getattr(reward, "active_terms", ())), np.nan, dtype=np.float32))
    return arrays


def state_metadata(env) -> dict:
    """JSON-compatible schema/names shared by every captured row-0 frame."""
    env, state, binding = _context(env)
    reader = getattr(env, "task_sensor_reader", None)
    module = sys.modules.get(type(state).__module__)
    failure_names = getattr(module, "FAILURE_REASON_NAMES", ())
    if not failure_names:
        failure_names = [f"failure_{i}" for i in range(state.failure_reasons.shape[-1])]
    termination = getattr(env, "termination_manager", None)
    reward = getattr(env, "reward_manager", None)
    return {
        "schema_version": 2,
        "env_index": 0,
        "capture_phase": "native RecorderTerm.record_post_step, after reward/done computation and before auto-reset",
        "pose_layout": "xyz + quaternion wxyz; right-handed world axes; SI units",
        "object_indexing": "Fixed object-collection index; inactive OBB entries are NaN and object_active is false",
        "geometry_semantics": {
            "access_region_xy_w": "Recorded evaluation Access rectangle in world XY (xmin, xmax, ymin, ymax)",
            "object_initial_obb_center_w": "Reset center relative to env_origin_w (legacy field name)",
            "object_initial_obb_rotation_w": "Reset OBB orientation in world axes, quaternion wxyz",
            "object_obb_corners_w": "Order ---, --+, -+-, -++, +--, +-+, ++-, +++",
        },
        "object_names": list(binding.objects.object_names),
        "robot_joint_names": list(binding.robot.joint_names),
        "robot_body_names": list(binding.robot.body_names),
        "eef_body_name": binding.robot.body_names[int(binding.tcp_id)],
        "ft_sensor_body_name": binding.robot.body_names[int(binding.sensor_id)],
        "tactile_pad_names": _pad_names(env, reader),
        "tactile_threshold_N": float(state.cfg.tactile_threshold),
        "failure_reason_names": list(failure_names),
        "termination_term_names": list(getattr(termination, "active_terms", ())),
        "reward_term_names": list(getattr(reward, "active_terms", ())),
        "wrench_axis_names": ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"],
        "ft_sensor_ranges": _numpy(binding.ranges).tolist(),
        "units": {
            "position_and_obb": "m", "linear_velocity": "m/s", "angular_velocity": "rad/s",
            "joint_position": "rad", "joint_velocity": "rad/s", "joint_torque": "N m",
            "wrench": "N for force, N m for torque", "tactile_force_w": "N, world axes",
            "policy_action": "raw policy channels: sensor wrench 6 then independent hand positions 6",
            "accepted_action": "same raw-policy units after task clipping/native hand saturation, before wrench SI scaling",
            "reward_contributions": "weighted per-control-step reward; native _step_reward multiplied by control_dt",
        },
        "ft_semantics": {
            "ft_raw_reaction_sensor": "ideal incoming joint reaction in sensor axes; includes distal self-load; not calibrated or clipped",
            "ft_measured_sensor": "SI-200-8 clipped/quantized total reaction; includes distal self-load",
            "ft_compensated_observation_sensor": "policy observation after self-load compensation and final observation clipping, restored from normalized values to SI units",
            "missing_values": "NaN means unavailable; ft_raw_valid reports the reader's raw-reaction validity",
        },
        "contact_semantics": {
            "tactile_contact": "any-object net-force norm above threshold; no identity implied",
            "tactile_blocker_contact": "current cached pair-force norm above threshold only when tactile_blocker_valid is true",
            "tactile_blocker_collection_index": "Blocker pool index on identified contact; -1 means valid no Blocker contact; -2 means unavailable",
            "other_objects": "Other contacting-object identities are not exposed by the existing net-force reader",
        },
        "torque_semantics": "computed/applied torque and effort targets are native actuator values, not measured joint-torque sensors",
        "robot_targets": "All native target buffers are saved; a position target on an effort-controlled arm need not be active",
    }
