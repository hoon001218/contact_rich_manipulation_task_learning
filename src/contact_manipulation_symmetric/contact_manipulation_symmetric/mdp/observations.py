"""Batched policy measurements; scene roles and validity are never features.

Actor camera geometry is held in robot-base coordinates between scheduled ray
updates. The optional EEF representation follows the measured F/T sensor pose.
Slots 0/1 are target/blocker. Each current sample includes the last accepted
action. Legacy runs also include the previous sample. The critic receives exactly
the same cached visible geometry and history as the actor. Quaternion math and
the original EEF/OBB fields use WXYZ. Only the appended fingertip poses use XYZW.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import quat_apply as _lab_quat_apply, quat_conjugate, quat_mul as _lab_quat_mul, quat_unique

from ..sensor_masks import mask_sensor_history

__all__ = [
    "prepare_initial_geometry", "select_initial_geometry_indices", "geometry_in_eef_frame", "spaces_in_eef_frame",
    "pack_policy_observation",
    "dynamic_sample", "calibrate_wrench", "self_motion_wrench", "wrench_action_limits", "action_input_limits",
    "policy_observation", "initial_scene_geometry", "critic_observation", "critic_scene_geometry",
    "robot_observation", "current_robot_sample", "previous_robot_sample",
    "quat_apply", "quat_conjugate", "quat_mul",
]

SI_200_8_RANGES = (200.0, 200.0, 360.0, 8.0, 8.0, 8.0)
SI_200_8_RESOLUTION = (0.1, 0.1, 0.1, 0.005, 0.005, 0.005)
ACTION_DIM = 12  # Sensor-frame wrench 6, then independent hand positions 6.
ROBOT_SAMPLE_DIM = 54 + ACTION_DIM
FINGERTIP_POSE_DIM = 5 * 7


def wrench_action_limits(scale):
    """Resolve raw sensor-range bounds once, before any rollout tensor work."""
    if isinstance(scale, (int, float)) and not isinstance(scale, bool):
        scale = (scale,) * 6
    if (not isinstance(scale, (tuple, list)) or len(scale) != 6
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for value in scale)):
        raise ValueError("Wrench scale must contain six finite positive values, or one scalar.")
    limits = tuple(limit / value for limit, value in zip(SI_200_8_RANGES, scale))
    if not all(math.isfinite(limit) for limit in limits):
        raise ValueError("Wrench scale produces nonfinite raw sensor-range bounds.")
    return limits


def action_input_limits(wrench_scale, hand_scale):
    """Raw wrench bounds plus the native hand's scaled [-1, 1] saturation."""
    if (isinstance(hand_scale, bool) or not isinstance(hand_scale, (int, float))
            or not math.isfinite(hand_scale) or hand_scale <= 0
            or not math.isfinite(1.0 / hand_scale)):
        raise ValueError("Hand scale must be a finite positive scalar with finite raw bounds.")
    return (*wrench_action_limits(wrench_scale), *((1.0 / hand_scale,) * 6))


# Preserve broadcastable task tensors while using Isaac Lab's quaternion math.


def quat_apply(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    shape = torch.broadcast_shapes(quaternion.shape[:-1], vector.shape[:-1])
    return _lab_quat_apply(quaternion.expand(*shape, 4), vector.expand(*shape, 3))


def quat_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _lab_quat_mul(*torch.broadcast_tensors(left, right))


def fingertip_poses_b(body_position, body_rotation, root_position, inverse_root, tip_ids, offsets):
    """Five measured pad surface frames in robot base, thumb to little, XYZ + XYZW."""
    position = body_position.index_select(1, tip_ids)
    rotation = body_rotation.index_select(1, tip_ids)
    q = quat_unique(quat_mul(inverse_root[:, None], rotation))
    p = quat_apply(inverse_root[:, None], position - root_position[:, None]) + quat_apply(q, offsets)
    return torch.cat((p, q[..., 1:], q[..., :1]), dim=-1).flatten(1)


def select_initial_geometry_indices(
    geometry_b: torch.Tensor, valid: torch.Tensor, roles: torch.Tensor, capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select fixed role slots and nearest recognized objects, entirely on-device.

    The inputs have already been validated or produced by the visible-surface
    fitter. Distances use only observed OBB centers, to the nearer visible role.
    An unseen role contributes no reference point. With neither role visible,
    source order breaks the otherwise undefined proximity ranking. Ties also
    keep source order; hidden objects never fill an observation slot.
    """
    batch, source_capacity = valid.shape
    role_sources = roles.clamp_min(0)
    role_valid = (roles >= 0) & valid.gather(1, role_sources)
    role_centers = geometry_b[..., :3].gather(1, role_sources[..., None].expand(-1, -1, 3))
    distances = (geometry_b[:, :, None, :3] - role_centers[:, None]).square().sum(-1)
    distances = torch.where(role_valid[:, None], distances, float("inf")).amin(-1)
    distances = torch.where(role_valid.any(-1, keepdim=True), distances, 0.)
    source_indices = torch.arange(source_capacity, device=geometry_b.device).expand(batch, -1)
    distractor_valid = valid & (source_indices != roles[:, :1]) & (source_indices != roles[:, 1:2])
    nearest = torch.where(distractor_valid, distances, float("inf")).argsort(dim=-1, stable=True)
    nearest = nearest[:, :max(0, capacity - 2)]
    nearest_valid = distractor_valid.gather(1, nearest)
    selected = roles.new_full((batch, capacity), -1)
    selected_valid = valid.new_zeros((batch, capacity))
    selected[:, :2] = torch.where(role_valid, roles, -1)
    selected_valid[:, :2] = role_valid
    selected[:, 2:2 + nearest.shape[1]] = torch.where(nearest_valid, nearest, -1)
    selected_valid[:, 2:2 + nearest.shape[1]] = nearest_valid
    return selected, selected_valid


def prepare_initial_geometry(
    geometry_b: torch.Tensor,
    valid: torch.Tensor,
    target_indices: torch.Tensor,
    blocker_indices: torch.Tensor,
    *,
    capacity: int = 10,
    return_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reserve role slots and select nearby observed distractors once on reset.

    Inputs are ``[N, M, 10]`` geometry, ``[N, M]`` validity and ``[N]``
    source-slot indices. Index -1 denotes an unassociated role. An associated
    but invisible role also leaves its reserved slot zero. The remaining slots
    contain recognized objects nearest either visible role's observed OBB center.
    Excess recognized objects are omitted from the policy input, not physics or
    the ray scene. No hidden ground-truth position enters the ranking. Valid OBBs
    must be finite, have positive extents and unit quaternions (norm tolerance
    1e-3); accepted floating-point drift is normalized in the stored copy.

    Semantic checks synchronize the device here, at initial-snapshot acceptance;
    observation construction never repeats this sort or these checks. Optional
    source indices bind the critic to the exact same objects and slot order.
    """
    if geometry_b.ndim != 3 or geometry_b.shape[-1] != 10 or valid.shape != geometry_b.shape[:2]:
        raise ValueError("Expected geometry [N, M, 10] and validity [N, M].")
    if valid.dtype != torch.bool:
        raise ValueError("Geometry validity must be boolean.")
    if not geometry_b.is_floating_point():
        raise ValueError("Geometry must have floating-point dtype.")
    quaternion_norm = torch.linalg.vector_norm(geometry_b[..., 3:7], dim=-1)
    geometry_well_formed = (torch.isfinite(geometry_b).all(dim=-1)
                           & (geometry_b[..., 7:10] > 0).all(dim=-1)
                           & ((quaternion_norm - 1.0).abs() <= 1e-3))
    if bool((valid & ~geometry_well_formed).any()):
        raise ValueError("Valid geometry must be finite, with positive extents and unit quaternions.")
    geometry_b = torch.where(valid[..., None], geometry_b, 0.0)
    geometry_b[..., 3:7] /= torch.where(valid, quaternion_norm, 1.0)[..., None]
    batch, source_capacity = valid.shape
    if capacity < 2 or source_capacity < 1:
        raise ValueError("At least two output role slots and one source slot are required.")
    if target_indices.shape != (batch,) or blocker_indices.shape != (batch,):
        raise ValueError("Target and blocker indices must each have shape [N].")
    if target_indices.dtype != torch.long or blocker_indices.dtype != torch.long:
        raise ValueError("Target and blocker indices must use torch.long.")
    roles = torch.stack((target_indices, blocker_indices), dim=-1)
    if bool(((roles < -1) | (roles >= source_capacity)).any()):
        raise ValueError("Role indices must be -1 or refer to a source geometry slot.")
    if bool(((target_indices == blocker_indices) & (target_indices >= 0)).any()):
        raise ValueError("Target and blocker must be different objects.")
    indices, output_valid = select_initial_geometry_indices(geometry_b, valid, roles, capacity)
    output = geometry_b.gather(1, indices.clamp_min(0)[..., None].expand(-1, -1, 10))
    result = torch.where(output_valid[..., None], output, 0.0)
    return (result, output_valid, indices) if return_indices else (result, output_valid)


def geometry_in_eef_frame(
    geometry: torch.Tensor, valid: torch.Tensor, tcp_pose_b: torch.Tensor,
) -> torch.Tensor:
    """Re-express cached OBBs in the current EEF frame; leave padding zero."""
    inverse_rotation = quat_conjugate(tcp_pose_b[:, None, 3:7])
    position = quat_apply(inverse_rotation, geometry[..., :3] - tcp_pose_b[:, None, :3])
    orientation = quat_unique(quat_mul(inverse_rotation, geometry[..., 3:7]))
    transformed = torch.cat((position, orientation, geometry[..., 7:10]), dim=-1)
    return torch.where(valid[..., None], transformed, 0.0)


def spaces_in_eef_frame(spaces_b: torch.Tensor, tcp_pose_b: torch.Tensor) -> torch.Tensor:
    """Transform centers as points and the two half-edges as vectors, preserving zero padding."""
    center, width, depth = spaces_b.split(3, dim=-1)
    valid = width.ne(0).any(-1) & depth.ne(0).any(-1)
    vectors = torch.stack((center - tcp_pose_b[:, None, :3], width, depth), dim=-2)
    rotated = quat_apply(quat_conjugate(tcp_pose_b[:, None, None, 3:]), vectors)
    return torch.where(valid[..., None], rotated.flatten(-2), 0.)


def pack_policy_observation(
    geometry: torch.Tensor, history: torch.Tensor, spaces: torch.Tensor | None = None,
    *, setup: int | None = None,
) -> torch.Tensor:
    """Pack objects and optional spaces in one common frame, then newest-first robot history."""
    if geometry.ndim != 3 or geometry.shape[-1] != 10:
        raise ValueError("Geometry must have shape [N, M, 10].")
    if (history.ndim != 3 or history.shape[0] != geometry.shape[0] or history.shape[1] not in (1, 2)
            or history.shape[-1] not in (ROBOT_SAMPLE_DIM, ROBOT_SAMPLE_DIM + FINGERTIP_POSE_DIM)):
        raise ValueError("Expected current or current and previous robot samples with 66 or 101 values each.")
    parts = [geometry.flatten(1)]
    if spaces is not None:
        if spaces.shape != (geometry.shape[0], 6, 9):
            raise ValueError("Expected six initial space slots of nine features each.")
        parts.append(spaces.flatten(1))
    return torch.cat((*parts, mask_sensor_history(history, setup).flatten(1)), dim=-1)


def self_motion_wrench(masses, inertias, com_position, body_rotation, com_acceleration,
                       angular_velocity, sensor_position, sensor_rotation, gravity):
    """Sum distal Newton--Euler self-load at the sensor origin, in sensor axes.

    Masses are [N,B], COM inertias [N,B,3,3] in link axes, and all measured
    kinematics are in world axes. Native COM acceleration includes centripetal
    motion; use its physical-step value rather than differencing reset poses.
    The incoming parent-on-child reaction equals this self-load minus external
    loading on the hand. Subtracting this result preserves that reaction sign.
    """
    force = masses[..., None] * (com_acceleration[..., :3] - gravity)
    inverse_body = quat_conjugate(body_rotation)
    alpha = quat_apply(inverse_body, com_acceleration[..., 3:6])
    omega = quat_apply(inverse_body, angular_velocity)
    momentum = (inertias @ omega[..., None]).squeeze(-1)
    moment = ((inertias @ alpha[..., None]).squeeze(-1)
              + torch.cross(omega, momentum, dim=-1))
    moment = (quat_apply(body_rotation, moment)
              + torch.cross(com_position - sensor_position[:, None], force, dim=-1))
    inverse_sensor = quat_conjugate(sensor_rotation)
    return torch.cat((quat_apply(inverse_sensor, force.sum(-2)),
                      quat_apply(inverse_sensor, moment.sum(-2))), -1)


def dynamic_sample(
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    tcp_pose_b: torch.Tensor,
    measured_wrench: torch.Tensor,
    tactile_contacts: torch.Tensor,
    tactile_valid: torch.Tensor,
    previous_action: torch.Tensor,
    *,
    joint_position_scale: float = math.pi,
    joint_velocity_scale: float = 2.0,
    wrench_ranges: torch.Tensor | None = None,
    fingertip_poses: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble the original 66 values and optional 35 fingertip values on-device.

    The 12 independent joints are arm 6 then hand 6; mimic joints are excluded.
    F/T remains in the physical sensor frame, after distal self-load removal.
    ``previous_action`` is the command used by the completed transition, with
    wrench clipping and native hand saturation expressed in raw action units,
    before sensor-origin conversion or hand joint-limit mapping.
    Pass cached ``wrench_ranges`` in the environment hot path to avoid rebuilding
    a device constant. On reset,
    the caller supplies zero previous action and false tactile validity.
    """
    batch = joint_pos.shape[0]
    if joint_pos.shape != (batch, 12) or joint_vel.shape != (batch, 12):
        raise ValueError("Joint measurements must contain 12 independent joints.")
    if tcp_pose_b.shape != (batch, 7) or measured_wrench.shape != (batch, 6):
        raise ValueError("EEF pose and measured wrench must have shapes [N, 7] and [N, 6].")
    if tactile_contacts.shape != (batch, 17) or tactile_valid.shape != (batch, 17):
        raise ValueError("Tactile measurements and validity must each contain 17 channels.")
    if previous_action.shape != (batch, ACTION_DIM):
        raise ValueError("The preceding action must have 12 channels (wrench 6, hand 6).")
    if joint_position_scale <= 0 or joint_velocity_scale <= 0:
        raise ValueError("Joint normalization scales must be positive.")
    if wrench_ranges is None:
        wrench_ranges = measured_wrench.new_tensor(SI_200_8_RANGES)
    normalized_wrench = (measured_wrench / wrench_ranges).clamp(-5.0, 5.0)
    tactile = torch.where(tactile_valid, tactile_contacts.to(joint_pos.dtype), -1.0)
    fields = (joint_pos / joint_position_scale, joint_vel / joint_velocity_scale,
              tcp_pose_b, normalized_wrench, tactile, previous_action)
    if fingertip_poses is not None:
        fields += (fingertip_poses,)
    return torch.cat(fields, dim=-1)


def calibrate_wrench(
    ideal_wrench: torch.Tensor,
    ranges: torch.Tensor | None = None,
    resolution: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply SI-200-8 clipping and deterministic resolution to the joint reaction.

    Return measured raw wrench and per-axis overload flags. A sensor provider
    that already calibrated its reading must not apply this operation again.
    Cache ranges/resolution tensors in the runtime for parallel stepping.
    """
    if ranges is None:
        ranges = ideal_wrench.new_tensor(SI_200_8_RANGES)
    if resolution is None:
        resolution = ideal_wrench.new_tensor(SI_200_8_RESOLUTION)
    exceeded = ideal_wrench.abs() > ranges
    limited = ideal_wrench.clamp(min=-ranges, max=ranges)
    measured = torch.round(limited / resolution) * resolution
    return measured, exceeded


def policy_observation(env, *, refresh_vision=True) -> torch.Tensor:
    """Shared packed snapshot for native observation terms and timeout bootstrap."""
    from .events import get_task_state, refresh_actor_vision

    state = get_task_state(env)
    if refresh_vision:
        refresh_actor_vision(env, state)
    if state.observation is None:
        state.observation = state.pack_observation()
    return state.observation


def initial_scene_geometry(env) -> torch.Tensor:
    """Observed OBBs and optional initial spaces in the configured scene frame."""
    observation = policy_observation(env)
    return observation[:, :-env._contact_mdp.robot_observation_dim]


def critic_observation(env) -> torch.Tensor:
    """Use the Actor snapshot, including visibility, padding and scheduled updates."""
    return policy_observation(env)


def critic_scene_geometry(env) -> torch.Tensor:
    """Use the same visible-surface OBBs and scene frame as the Actor."""
    return initial_scene_geometry(env)


def robot_observation(env) -> torch.Tensor:
    """Current state and last action, with a second sample only for two-step models."""
    observation = policy_observation(env, refresh_vision=False)
    return observation[:, -env._contact_mdp.robot_observation_dim:]


def current_robot_sample(env) -> torch.Tensor:
    """Current robot, SI-200-8 F/T reaction, tactile and action measurements."""
    samples = robot_observation(env)
    return samples[:, :env._contact_mdp.history.shape[-1]]


def previous_robot_sample(env) -> torch.Tensor:
    """Legacy second sample, empty when only the current measurement is stored."""
    samples = robot_observation(env)
    return samples[:, env._contact_mdp.history.shape[-1]:]
