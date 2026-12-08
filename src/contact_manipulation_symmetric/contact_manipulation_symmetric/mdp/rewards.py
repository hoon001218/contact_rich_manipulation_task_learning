"""Task reward terms following the Sweeping-Policy ManagerBased examples.

Dense terms return an environment-sized raw score or positive cost. The native
RewardManager applies the configured weight and control dt. Only the one-time
terminal bonus is converted to a rate to preserve its fixed episode payment.
Shared physical snapshots avoid duplicate geometry, sensor reads and histories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from isaaclab.utils.math import matrix_from_quat, quat_error_magnitude

__all__ = [
    "clearance_quality", "clearance", "clearance_contact_progress",
    "clearance_contact_improvement", "clearance_regression",
    "shelf_collision", "shelf_proximity", "target_collision", "object_collision",
    "object_motion_cost", "shelf_motion_cost",
    "tactile_pad_points", "tactile_pad_frames", "blocker_distance_quality", "blocker_contact_hold", "blocker_distance",
    "blocker_normal_alignment_quality", "blocker_normal_alignment", "blocker_surface_normal_alignment",
    "blocker_min_distance", "relocation_distance", "blocker_relocation", "blocker_relocation_contact_progress",
    "blocker_relocation_distance_progress",
    "blocker_relocation_distance_improvement", "blocker_relocation_distance_regression",
    "blocker_pose_hold", "eef_access_front",
    "hand_action_l2", "hand_action_limits", "motion_action_rate", "motion_joint_velocity",
    "motion_force_growth", "motion_torque_growth",
    "object_stability",
    "singularity_margin", "singularity_penalty", "motion_singularity",
    "time_penalty", "terminal",
]


def _tactile_pad_geometry_binding(env):
    """Cache canonical pad IDs and contact-surface offsets once.

    The first call inspects env_0's enabled collision meshes, not the link
    origins. All supplied hand pads expose their local +Z side; their parent
    bodies sit on the -Z side. Select a triangle near the area centroid of that
    exposed surface and retain its centroid as an actual surface point. Geometry,
    scale and fixed channel ordering are cached once. Callers transform those
    offsets using native batched rigid-body poses on the scene device.
    """
    binding = getattr(env, "_tactile_reward_geometry", None)
    if binding is None:
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics
        from isaaclab.sim.utils import get_current_stage
        from ..config.ur5e.scene import TACTILE_BODY_NAMES

        robot = env.scene["robot"]
        indices, names = robot.find_bodies(list(TACTILE_BODY_NAMES), preserve_order=True)
        if tuple(names) != TACTILE_BODY_NAMES:
            raise RuntimeError("Reward surface points require all 17 canonical tactile bodies.")
        stage = get_current_stage()
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        offsets = []
        for index in indices:
            body = stage.GetPrimAtPath(robot.root_physx_view.link_paths[0][index])
            transform = np.asarray(cache.GetLocalToWorldTransform(body), dtype=np.float64)
            # Strip only rotation/translation from the body transform: inherited
            # mesh/body scale must remain in the physical offset, in meters.
            left, _, right = np.linalg.svd(transform[:3, :3])
            body_rotation = left @ right
            meshes = {}
            for collider in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if (not collider.HasAPI(UsdPhysics.CollisionAPI)
                        or UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() is False):
                    continue
                for prim in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()):
                    if prim.IsA(UsdGeom.Mesh):
                        meshes[str(prim.GetPath())] = prim
            triangles = []
            for prim in meshes.values():
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
                points = (points @ matrix[:3, :3] + matrix[3, :3] - transform[3, :3]) @ body_rotation.T
                vertex_ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
                start = 0
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = vertex_ids[start:start + count]
                    for corner in range(1, count - 1):
                        triangles.append(points[face[[0, corner, corner + 1]]])
                    start += count
            if not triangles:
                raise RuntimeError(f"Tactile body has no enabled collision triangles: {body.GetPath()}")
            triangles = np.asarray(triangles)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            double_area = np.linalg.norm(normals, axis=-1)
            front = normals[:, 2] > 0.5 * double_area
            if not np.any(front):
                raise RuntimeError(f"Tactile collision mesh has no exposed +Z surface: {body.GetPath()}")
            centers = triangles[front].mean(axis=1)
            surface_center = np.average(centers, weights=double_area[front], axis=0)
            offsets.append(centers[np.square(centers - surface_center).sum(-1).argmin()])
        position = robot.data.body_link_pos_w
        binding = (robot, torch.tensor(indices, device=env.device, dtype=torch.long),
                   torch.as_tensor(np.asarray(offsets), device=env.device, dtype=position.dtype))
        env._tactile_reward_geometry = binding
    return binding


def tactile_pad_points(env):
    """Return the 17 current contact-surface points in world coordinates."""
    from .observations import quat_apply

    robot, indices, offsets = _tactile_pad_geometry_binding(env)
    position = robot.data.body_link_pos_w.index_select(1, indices)
    rotation = robot.data.body_link_quat_w.index_select(1, indices)
    return position + quat_apply(rotation, offsets)


def tactile_pad_frames(env):
    """Current surface points and nominal outward pad normals, both world-frame.

    The exposed side is local +Z for every supplied tactile pad. This is the
    nominal pad face direction, not a force-derived or per-contact normal.
    Geometry parsing and the 17 local normal vectors are cached once; current
    native body poses are transformed on the scene device without host reads.
    """
    from .observations import quat_apply

    robot, indices, offsets = _tactile_pad_geometry_binding(env)
    local_normals = getattr(env, "_tactile_reward_normal_axis", None)
    if (local_normals is None or local_normals.device != offsets.device
            or local_normals.dtype != offsets.dtype):
        local_normals = torch.zeros_like(offsets)
        local_normals[:, 2] = 1.0
        env._tactile_reward_normal_axis = local_normals
    position = robot.data.body_link_pos_w.index_select(1, indices)
    rotation = robot.data.body_link_quat_w.index_select(1, indices)
    points = position + quat_apply(rotation, offsets)
    normals = quat_apply(rotation, local_normals)
    valid_rotation = torch.isfinite(rotation).all(-1) & (rotation.square().sum(-1) > 1.e-16)
    return points, torch.where(valid_rotation[..., None], normals, math.nan)


def blocker_normal_alignment_quality(pad_points, pad_normals, blocker_center,
                                     *, decay=math.log(2.0) / (1.0 - math.cos(math.pi / 4.0))):
    """Mean per-pad exp(-decay * (1-cosine)) toward the Blocker center.

    Points/normals are [N,P,3] and centers [N,3], all in the same frame. Each
    normal points out of its contact surface. Aligned/opposed normals have
    cosine +1/-1. Average per-pad scores, not normals or cosines before exp.
    Invalid or zero-length vectors contribute zero with the denominator fixed
    at P. No distance weighting, contact gate, history or device scalar reads.
    """
    if (pad_points.ndim != 3 or pad_points.shape[-1] != 3 or pad_points.shape[1] < 1
            or pad_normals.shape != pad_points.shape
            or blocker_center.shape != (pad_points.shape[0], 3)):
        raise ValueError("Expected pad points/normals [N,P,3], P > 0, and Blocker centers [N,3].")
    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Alignment decay must be finite and positive.")
    direction = blocker_center[:, None] - pad_points
    distance = torch.linalg.vector_norm(direction, dim=-1)
    normal_length = torch.linalg.vector_norm(pad_normals, dim=-1)
    valid = (torch.isfinite(direction).all(-1) & torch.isfinite(pad_normals).all(-1)
             & torch.isfinite(distance) & torch.isfinite(normal_length)
             & (distance > 1.e-8) & (normal_length > 1.e-8))
    unit_direction = direction / distance.clamp_min(1.e-8)[..., None]
    unit_normal = pad_normals / normal_length.clamp_min(1.e-8)[..., None]
    cosine = (unit_direction * unit_normal).sum(-1).clamp(-1.0, 1.0)
    quality = torch.exp(-decay * (1.0 - cosine))
    return torch.where(valid, quality, 0.0).mean(-1)


def blocker_normal_alignment(env, decay=math.log(2.0) / (1.0 - math.cos(math.pi / 4.0)),
                             exclude_fingertips=True, *, stop_on_success=False):
    """Pay facing quality for the 12 palmar pads, excluding five fingertip caps.

    Canonical points/normals still contain all 17 sensors. Only this reward
    selects a subset; contact observations and other rewards keep their own
    pad definitions. Native weight and dt apply once after the selected mean.
    """
    from .events import get_task_state

    if not isinstance(exclude_fingertips, bool):
        raise ValueError("exclude_fingertips must be boolean.")
    state = get_task_state(env)
    points, normals = tactile_pad_frames(env)
    if exclude_fingertips:
        indices = getattr(env, "_tactile_alignment_pad_indices", None)
        if indices is None or indices.device != points.device:
            from ..config.ur5e.scene import TACTILE_BODY_NAMES, FINGERTIP_BODY_NAMES

            if not set(FINGERTIP_BODY_NAMES).issubset(TACTILE_BODY_NAMES):
                raise RuntimeError("Fingertip exclusions must belong to the canonical tactile pads.")
            selected = [index for index, name in enumerate(TACTILE_BODY_NAMES)
                        if name not in FINGERTIP_BODY_NAMES]
            if not selected:
                raise RuntimeError("Normal alignment requires at least one non-fingertip pad.")
            indices = torch.tensor(selected, device=points.device, dtype=torch.long)
            env._tactile_alignment_pad_indices = indices
        points = points.index_select(1, indices)
        normals = normals.index_select(1, indices)
    # Transition geometry removes cloned environment origins, whereas native
    # pad body poses are world-frame. Restore the origin before subtracting.
    center_w = state.blocker_center + env.scene.env_origins
    quality = blocker_normal_alignment_quality(points, normals, center_w, decay=decay)
    return torch.where(state.success, 0.0, quality) if stop_on_success else quality


def blocker_surface_normal_alignment(env, decay=math.log(2.0) / (1.0 - math.cos(math.pi / 4.0))):
    """Average surface-facing quality across all 17 pads, including the fingertips."""
    points, normals = tactile_pad_frames(env)
    alignment = getattr(env, "_blocker_surface_alignment", None)
    if alignment is None:
        from .surface_alignment import BlockerSurfaceAlignment

        alignment = BlockerSurfaceAlignment(env, num_pads=points.shape[1])
        env._blocker_surface_alignment = alignment
    return alignment.compute(points, normals, env.task_scene_data.blocker_id, decay=decay)


def _blocker_pad_distances(pad_points, blocker_center, blocker_rotation, blocker_half_extent):
    """Current solid-OBB distances [N,17]; invalid pads/geometry become +inf."""
    from .observations import quat_apply, quat_conjugate

    if pad_points.ndim != 3 or pad_points.shape[1:] != (17, 3):
        raise ValueError("Expected 17 tactile points per environment, shaped [N, 17, 3].")
    batch = pad_points.shape[0]
    if (blocker_center.shape != (batch, 3) or blocker_rotation.shape != (batch, 4)
            or blocker_half_extent.shape != (batch, 3)):
        raise ValueError("Blocker center, wxyz rotation and half extents must have shapes [N, 3/4/3].")
    relative = quat_apply(quat_conjugate(blocker_rotation)[:, None],
                          pad_points - blocker_center[:, None])
    outside = (relative.abs() - blocker_half_extent[:, None]).clamp_min(0.0)
    distance = torch.linalg.vector_norm(outside, dim=-1)
    valid_blocker = (torch.isfinite(blocker_center).all(-1) & torch.isfinite(blocker_rotation).all(-1)
                     & torch.isfinite(blocker_half_extent).all(-1) & (blocker_half_extent > 0).all(-1)
                     & (blocker_rotation.square().sum(-1) > 0))
    valid = torch.isfinite(pad_points).all(-1) & torch.isfinite(distance) & valid_blocker[:, None]
    return torch.where(valid, distance, math.inf)


def blocker_distance_quality(pad_points, blocker_center, blocker_rotation, blocker_half_extent,
                             *, decay=math.log(2.0) / 0.10):
    """Mean per-pad exp quality to the current solid Blocker OBB.

    Points are [N, 17, 3]; center, wxyz rotation and half extents are [N, 3/4/3]
    in the same frame. Points inside or on the OBB have zero distance. Each pad
    contributes exp(-decay * distance) / 17; invalid pads contribute zero without
    changing the denominator. Return quality and mean distance, both [N]. Any
    invalid pad makes the mean distance infinite. An invalid Blocker gives zero
    quality. No simulator access or device scalar reads.
    """
    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Distance decay must be finite and positive.")
    distance = _blocker_pad_distances(pad_points, blocker_center, blocker_rotation, blocker_half_extent)
    return torch.exp(-decay * distance).mean(-1), distance.mean(-1)


def blocker_contact_hold(filtered_force, previous_contact, *, threshold=0.01, valid=None):
    """Return disjoint held/new Blocker contact counts and current pad flags.

    ``filtered_force`` is the current Blocker-only normal force [N, 17, 3], never
    the any-object force used by observations. ``previous_contact`` is [N, 17]
    bool, cleared only for reset rows by the caller. Invalid readings become
    false so they also break continuity when the caller caches the new flags.
    This pure helper does not update history or imply contact between samples.
    """
    if (filtered_force.ndim != 3 or filtered_force.shape[1:] != (17, 3)
            or previous_contact.shape != filtered_force.shape[:2] or previous_contact.dtype != torch.bool):
        raise ValueError("Expected Blocker force [N, 17, 3] and previous boolean contacts [N, 17].")
    if valid is not None and (valid.shape != previous_contact.shape or valid.dtype != torch.bool):
        raise ValueError("Optional contact validity must have shape [N, 17] and boolean dtype.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Contact threshold must be finite and nonnegative.")
    current = torch.isfinite(filtered_force).all(-1) & (
        torch.linalg.vector_norm(filtered_force, dim=-1) > threshold)
    if valid is not None:
        current = current & valid
    held = current & previous_contact
    new = current & ~previous_contact
    return held.sum(-1).to(filtered_force.dtype), new.sum(-1).to(filtered_force.dtype), current


def clearance_quality(blocked, initial_overlap):
    """Signed fraction of the initial Blocker obstruction removed.

    The reset overlap stays fixed for the episode. A larger current overlap
    produces a negative score without upper clipping. Missing/invalid initial
    obstruction provides no progress reward rather than inventing clearance.
    """
    valid = (torch.isfinite(initial_overlap) & (initial_overlap > 1.0e-12)
             & torch.isfinite(blocked) & (blocked >= 0.0))
    denominator = torch.where(valid, initial_overlap, 1.0)
    return torch.where(valid, 1.0 - blocked / denominator, 0.0)


def clearance(env):
    """Pay positive initial-overlap progress, independently of state gates."""
    from .events import get_task_state

    state = get_task_state(env)
    return state.clearance_quality.clamp_min(0.0)


def _current_blocker_contact_count(env, threshold):
    """Count valid pads touching the current Blocker, including new contacts.

    Pair-filtered native forces exclude shelf/other-object contacts. Reuse the
    sensor's one-column cache independently of the old contact-hold reward and
    its history, weight or evaluation order. The shared scene supplies a host
    Blocker ID, so binding needs no device scalar read during control steps.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Contact threshold must be finite and nonnegative.")
    sensor = env.scene["tactile_contact"]
    binding = getattr(env, "_blocker_progress_contact_binding", None)
    if binding is None or binding[0] is not sensor:
        from ..config.ur5e.scene import TACTILE_BODY_NAMES

        ids, names = sensor.find_bodies(list(TACTILE_BODY_NAMES), preserve_order=True)
        if tuple(names) != TACTILE_BODY_NAMES:
            raise RuntimeError("Blocker progress rewards require all 17 canonical tactile pads.")
        binding = (sensor, torch.tensor(ids, device=env.device, dtype=torch.long))
        env._blocker_progress_contact_binding = binding
    blocker_id = env._episode_reset.shared_sample.blocker_id
    contact_hold = getattr(env, "_blocker_contact_hold", None)
    if contact_hold is not None and sensor._blocker_id is None:
        # A timeline restart loses native views. Let the old hold term clear
        # its continuity before these earlier reward terms reconnect the view.
        contact_hold.configure_blocker(blocker_id)
    sensor.enable_blocker_filtering(
        env.scene["object_collection"], env.scene.env_prim_paths,
        blocker_id,
    )
    force = sensor.blocker_force_w.index_select(1, binding[1])
    current = (env.task_sensor_reader().tactile_valid & torch.isfinite(force).all(-1)
               & (torch.linalg.vector_norm(force, dim=-1) > threshold))
    return current.sum(-1).to(force.dtype)


def _blocker_contact_multiplier(env, threshold, contact_exponent):
    """Weight current Blocker contacts without changing the linear default."""
    if not math.isfinite(contact_exponent) or contact_exponent <= 0.0:
        raise ValueError("Contact exponent must be finite and positive.")
    count = _current_blocker_contact_count(env, threshold)
    return count if contact_exponent == 1.0 else count.pow(contact_exponent)


def _positive_improvement(current, previous):
    """Finite, positive one-control-step quality change; invalid pairs pay zero."""
    valid = torch.isfinite(current) & torch.isfinite(previous)
    return torch.where(valid, (current - previous).clamp_min(0.0), 0.0)


def _clearance_quality_change(env):
    """Read finite consecutive quality samples without consuming their history."""
    from .events import get_task_state

    state = get_task_state(env)
    quality = torch.where(torch.isfinite(state.blocker_overlap), state.clearance_quality, math.nan)
    previous = state.previous_clearance_quality
    valid = torch.isfinite(quality) & torch.isfinite(previous)
    return torch.where(valid, quality - previous, 0.0)


def clearance_contact_progress(env, threshold=0.01):
    """Current Blocker pad count times signed clearance-quality change.

    Quality is the existing signed initial-overlap score. Compare consecutive
    control samples, including noncontact samples; no historical contact gate
    or delayed payment applies. Improving clearance pays positively; worsening
    clearance pays negatively. Stationary or noncontact samples pay zero.
    Native RewardManager applies weight and control dt once.
    """
    progress = _clearance_quality_change(env)
    return _current_blocker_contact_count(env, threshold) * progress


def _before_success(env, score):
    from .events import get_task_state

    return torch.where(get_task_state(env).success, 0.0, score)


def clearance_contact_improvement(env, threshold=0.01, *, stop_on_success=False, contact_exponent=1.0):
    """Positive one-step clearance progress weighted by the current pad count raised to a power.

    The native RewardManager applies a positive weight and dt. The original
    signed function stays available for older reward configurations.
    """
    progress = _clearance_quality_change(env).clamp_min(0.0)
    reward = _blocker_contact_multiplier(env, threshold, contact_exponent) * progress
    return _before_success(env, reward) if stop_on_success else reward


def clearance_regression(env):
    """Nonnegative worsening cost independent of contact or its pad count.

    A fixed negative native term weight scales the quality regression, including
    changes after contact is lost. Finite consecutive geometry samples are still
    required; no change or improvement returns zero. History is read-only.
    """
    return (-_clearance_quality_change(env)).clamp_min(0.0)


def _current_blocker_pad_distances(env):
    """Read current native poses and share the same OBB geometry for both rewards."""
    from .observations import quat_apply, quat_conjugate, quat_mul

    scene = env.task_scene_data
    blocker = scene.blocker_id
    pose = env.scene["object_collection"].data.object_link_pose_w.gather(
        1, blocker[:, None, None].expand(-1, 1, 7)).squeeze(1)
    rotation = quat_mul(pose[:, 3:], quat_conjugate(scene.upright[blocker]))
    lower, upper = scene.lower[blocker], scene.upper[blocker]
    center = pose[:, :3] + quat_apply(rotation, (lower + upper) * .5)
    return _blocker_pad_distances(tactile_pad_points(env), center, rotation, (upper - lower) * .5)


def blocker_distance(env, decay=math.log(2.0) / 0.10, *, stop_on_success=False):
    """Original current-distance quality; pay only while Target remains protected."""
    from .events import get_task_state

    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Distance decay must be finite and positive.")
    state = get_task_state(env)
    quality = torch.exp(-decay * _current_blocker_pad_distances(env)).mean(-1)
    eligible = (state.target_protected & ~state.success) if stop_on_success else state.target_protected
    return torch.where(eligible, quality, 0.0)


@torch.no_grad()
def blocker_min_distance(env, decay=math.log(2.0) / 0.10):
    """Score each pad's closest sampled distance during this episode.

    Different pads may reach their minima at different steps. History updates
    even while Target protection gates payment. Invalid current pads earn zero
    without erasing valid history. TaskState.reset clears only reset rows.
    """
    from .events import get_task_state

    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Distance decay must be finite and positive.")
    state = get_task_state(env)
    distance = _current_blocker_pad_distances(env)
    torch.minimum(state.blocker_min_distance, distance, out=state.blocker_min_distance)
    quality = torch.where(torch.isfinite(distance),
                          torch.exp(-decay * state.blocker_min_distance), 0.0).mean(-1)
    return torch.where(state.target_protected, quality, 0.0)


def relocation_distance(points, regions, vertex_counts, valid):
    """Shortest XY distance to any valid convex relocation region, shaped [N].

    Points are [N,2], padded polygons [N,K,V,2], and counts/validity [N,K].
    Either polygon winding is accepted. A point inside a region or on its
    boundary has zero distance; no usable region produces +inf. Padding may
    contain nonfinite values without affecting valid vertices. This is a
    batched tensor calculation with no environment loops or device reads.
    """
    if (points.ndim != 2 or points.shape[-1] != 2 or regions.ndim != 4
            or regions.shape[0] != points.shape[0] or regions.shape[-1] != 2
            or vertex_counts.shape != regions.shape[:2] or valid.shape != regions.shape[:2]
            or valid.dtype != torch.bool or vertex_counts.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected points [N,2], polygons [N,K,V,2], integer counts and boolean validity [N,K].")
    if regions.shape[1] == 0 or regions.shape[2] < 3:
        return points.new_full((points.shape[0],), math.inf)

    count = vertex_counts.clamp(0, regions.shape[2])
    index = torch.arange(regions.shape[2], device=regions.device)
    used = index < count[..., None]
    usable = (valid & (vertex_counts >= 3) & (vertex_counts <= regions.shape[2])
              & (torch.isfinite(regions).all(-1) | ~used).all(-1))
    start = torch.where(used[..., None], torch.nan_to_num(regions, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    next_index = torch.where(index + 1 < count[..., None], index + 1, 0)
    end = start.gather(-2, next_index[..., None].expand(-1, -1, -1, 2))
    edge = end - start
    # Compute area in coordinates relative to the first vertex to avoid
    # cancellation when a small region is far from the world origin.
    local_start, local_end = start - start[..., :1, :], end - start[..., :1, :]
    area_cross = local_start[..., 0] * local_end[..., 1] - local_start[..., 1] * local_end[..., 0]
    usable = usable & (torch.where(used, area_cross, 0.0).sum(-1).abs() > 1.0e-12)

    point_valid = torch.isfinite(points).all(-1)
    offset = torch.nan_to_num(points, nan=0.0, posinf=0.0, neginf=0.0)[:, None, None] - start
    projection = (offset * edge).sum(-1) / edge.square().sum(-1).clamp_min(1.0e-20)
    displacement = offset - projection.clamp(0.0, 1.0)[..., None] * edge
    edge_distance = torch.linalg.vector_norm(displacement, dim=-1)
    boundary_distance = torch.where(used, edge_distance, math.inf).amin(-1)
    cross = edge[..., 0] * offset[..., 1] - edge[..., 1] * offset[..., 0]
    inside = (((cross >= 0.0) | ~used).all(-1) | ((cross <= 0.0) | ~used).all(-1))
    distance = torch.where(inside, 0.0, boundary_distance)
    return torch.where(usable & point_valid[:, None], distance, math.inf).amin(-1)


def blocker_relocation(env, decay=math.log(2.0) / 0.10):
    """Current Blocker-center proximity to initial empty relocation regions.

    Every region interior has quality one, regardless of the entry point.
    The closest region wins; missing regions give zero. The native reward
    manager applies dt and weight without an extra safety gate or history.
    """
    from .events import get_task_state

    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Relocation decay must be finite and positive.")
    state = get_task_state(env)
    distance = relocation_distance(state.blocker_center[:, :2], state.relocation_regions,
                                   state.relocation_vertex_counts, state.relocation_valid)
    return torch.exp(-decay * distance)


def blocker_relocation_contact_progress(env, decay=math.log(2.0) / 0.10, threshold=0.01, *, stop_on_success=False):
    """Current Blocker pad count times positive relocation-quality improvement.

    Preserve the original exp(-decay * distance) quality and fixed reset-time
    goal regions. Compare against the previous control sample even when it had
    no contacts. Staying inside a goal region earns no additional progress.
    """
    from .events import get_task_state

    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Relocation decay must be finite and positive.")
    state = get_task_state(env)
    current = blocker_relocation(env, decay=decay)
    previous_distance = relocation_distance(
        state.previous_blocker_center[:, :2], state.relocation_regions,
        state.relocation_vertex_counts, state.relocation_valid,
    )
    progress = _positive_improvement(current, torch.exp(-decay * previous_distance))
    valid = (torch.isfinite(state.blocker_center).all(-1)
             & torch.isfinite(state.previous_blocker_center).all(-1))
    if stop_on_success:
        valid = valid & ~state.success
    return _current_blocker_contact_count(env, threshold) * torch.where(valid, progress, 0.0)


def _relocation_distance_change(env, reference_speed):
    """Contact-independent normalized signed distance change, clipped to [-1,1].

    Read the shared consecutive centers and fixed goal polygons, including
    their front corridors when configured. Invalid samples and missing regions
    return zero. No history update, sensor query or additional dt division.
    """
    from .events import get_task_state

    if not math.isfinite(reference_speed) or reference_speed <= 0:
        raise ValueError("Relocation reference speed must be finite and positive.")
    dt = env.step_dt
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Relocation control step_dt must be finite and positive.")
    reference_distance = reference_speed * dt
    if not math.isfinite(reference_distance) or reference_distance <= 0:
        raise ValueError("Relocation reference distance must be finite and positive.")

    state = get_task_state(env)
    current = relocation_distance(state.blocker_center[:, :2], state.relocation_regions,
                                  state.relocation_vertex_counts, state.relocation_valid)
    previous = relocation_distance(state.previous_blocker_center[:, :2], state.relocation_regions,
                                   state.relocation_vertex_counts, state.relocation_valid)
    valid = (torch.isfinite(current) & torch.isfinite(previous)
             & torch.isfinite(state.blocker_center).all(-1)
             & torch.isfinite(state.previous_blocker_center).all(-1))
    progress = torch.where(valid, previous - current, 0.0) / reference_distance
    return progress.clamp(-1.0, 1.0)


def blocker_relocation_distance_progress(env, reference_speed=4.0, threshold=0.01):
    """Legacy signed progress: current Blocker pad count times distance change.

    Reference distance is ``reference_speed * env.step_dt``: 4 m/s gives 80 mm
    at 50 Hz. Clip the signed fraction before multiplying the pad count. The
    reference is a normalization, not a limit on actual object motion.
    Consecutive centers include noncontact steps, so recontact never pays old
    progress. Partial reset rebases only its rows; reward reads are read-only.
    Native RewardManager applies the configured weight and control dt once.
    """
    progress = _relocation_distance_change(env, reference_speed)
    return _current_blocker_contact_count(env, threshold) * progress


def blocker_relocation_distance_improvement(
    env, reference_speed=4.0, threshold=0.01, *, stop_on_success=False, contact_exponent=1.0,
):
    """Positive normalized approach progress weighted by the current pad count raised to a power."""
    progress = _relocation_distance_change(env, reference_speed).clamp_min(0.0)
    reward = _blocker_contact_multiplier(env, threshold, contact_exponent) * progress
    return _before_success(env, reward) if stop_on_success else reward


def blocker_relocation_distance_regression(env, reference_speed=4.0):
    """Nonnegative retreat cost independent of contact; use a negative weight.

    Retain the same reference distance and unit saturation as improvement.
    Losing contact does not waive worsening; pad count never scales this cost.
    """
    return (-_relocation_distance_change(env, reference_speed)).clamp_min(0.0)


def blocker_pose_hold(env, half_distance=0.001, *, success_confirmation_steps=0):
    """Score the mean OBB corner displacement after the success confirmation window."""
    from .events import get_task_state
    from .terminations import _success_duration_steps

    if not math.isfinite(half_distance) or half_distance <= 0.0:
        raise ValueError("Pose hold half distance must be finite and positive.")
    if type(success_confirmation_steps) is not int or success_confirmation_steps < 0:
        raise ValueError("Pose hold confirmation must be a nonnegative number of policy steps.")
    state = get_task_state(env)
    eligible = state.success
    contact_steps = state.cfg.finish_contact_confirmation_steps
    if contact_steps:
        eligible = eligible & (state.finish_contact_streak >= contact_steps)
    elif success_confirmation_steps:
        # This transition's action was chosen after confirmation only when the
        # streak already qualified at the preceding state. Current success is required too.
        required = _success_duration_steps(state.cfg, state.dt) + success_confirmation_steps
        eligible = eligible & (state.stable_count >= required)
    distance = state.blocker_pose_change
    quality = torch.exp(-math.log(2.0) * distance / half_distance)
    return torch.where(eligible & torch.isfinite(distance), quality, 0.0)


def eef_access_front(env, front_offset=0.06, half_distance=0.10, *,
                     blocker_half_distance=0.001, success_confirmation_steps=3):
    """Guide the OSC control-frame origin toward the cleared corridor entrance."""
    from .events import get_task_state

    if not math.isfinite(front_offset) or front_offset < 0.0:
        raise ValueError("EEF front offset must be finite and nonnegative.")
    if not math.isfinite(half_distance) or half_distance <= 0.0:
        raise ValueError("EEF front half distance must be finite and positive.")
    state = get_task_state(env)
    bindings = state.bindings
    eef_xy = bindings.robot.data.body_link_pos_w[:, bindings.tcp_id, :2] - state.env_origins[:, :2]
    access = state.access_region
    target_xy = torch.stack((access[:, 1] + front_offset, (access[:, 2] + access[:, 3]) * 0.5), dim=-1)
    distance = torch.linalg.vector_norm(eef_xy - target_xy, dim=-1)
    proximity = torch.exp(-math.log(2.0) * distance / half_distance)
    pose_hold = blocker_pose_hold(env, half_distance=blocker_half_distance,
                                  success_confirmation_steps=success_confirmation_steps)
    return torch.where(torch.isfinite(distance), proximity * pose_hold, 0.0)


def object_motion_cost(center, corners, velocity, active, blocker, target):
    """Sum surrounding-object mean OBB corner speeds, in meters per second.

    The linear velocity is measured at the OBB center, in the same fixed axes
    as the corners and angular velocity. Averaging the eight corners preserves
    the physical speed under pure translation; objects themselves are summed.
    No saturation is applied to valid costs. Nonfinite object measurements are
    unavailable costs; the existing physical-state termination handles them.
    """
    selected = active & ~blocker & ~target
    twist = torch.where(selected[..., None], velocity, 0.0)
    origin = torch.where(selected[..., None], center, 0.0)
    offset = torch.where(selected[..., None, None], corners, 0.0) - origin.unsqueeze(-2)
    corner_velocity = twist[..., None, :3] + torch.linalg.cross(twist[..., None, 3:], offset, dim=-1)
    speed = torch.linalg.vector_norm(corner_velocity, dim=-1).mean(-1)
    speed = torch.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.nan_to_num(speed.sum(-1), nan=0.0, posinf=0.0, neginf=0.0)


def object_collision(env):
    """Current non-role corner motion, including translation and rotation."""
    from .events import get_task_state

    state = get_task_state(env)
    return state.object_motion_cost


def shelf_motion_cost(pose, velocity, initial_pose, *, translation_threshold=0.005,
                      rotation_threshold=math.pi / 180.0, linear_velocity_threshold=0.005,
                      angular_velocity_threshold=0.05):
    """Example-style moved flag with separate, unit-consistent thresholds.

    Pose uses the shelf link frame; velocity is its COM twist. No old gripper
    link names, fixed shelf height or added contact sensor is required.
    """
    displacement = torch.linalg.vector_norm(pose[:, :3] - initial_pose[:, :3], dim=-1)
    rotation = quat_error_magnitude(pose[:, 3:], initial_pose[:, 3:])
    linear_speed = torch.linalg.vector_norm(velocity[:, :3], dim=-1)
    angular_speed = torch.linalg.vector_norm(velocity[:, 3:], dim=-1)
    finite = torch.isfinite(pose).all(-1) & torch.isfinite(velocity).all(-1)
    moved = ((displacement > translation_threshold) | (rotation > rotation_threshold)
             | (linear_speed > linear_velocity_threshold) | (angular_speed > angular_velocity_threshold))
    return (moved | ~finite).to(pose.dtype)


def shelf_collision(env, asset_cfg, *, translation_threshold=0.005,
                    rotation_threshold=math.pi / 180.0, linear_velocity_threshold=0.005,
                    angular_velocity_threshold=0.05):
    """Shelf pose/speed disturbance; the native manager assigns its negative weight."""
    from .events import get_task_state

    state = get_task_state(env)
    shelf = env.scene[asset_cfg.name]
    return shelf_motion_cost(
        shelf.data.root_link_pose_w, shelf.data.root_com_vel_w, state.initial_shelf_pose,
        translation_threshold=translation_threshold, rotation_threshold=rotation_threshold,
        linear_velocity_threshold=linear_velocity_threshold,
        angular_velocity_threshold=angular_velocity_threshold,
    )


@dataclass(frozen=True)
class _ShelfProximityGeometry:
    link_ids: torch.Tensor
    centers: torch.Tensor
    rotations: torch.Tensor
    half_extents: torch.Tensor
    group_sizes: tuple[int, int, int]
    panel_center: torch.Tensor
    panel_rotation: torch.Tensor
    panel_half_extents: torch.Tensor


def _shelf_proximity_geometry(env):
    """Bind enabled collider boxes in link frames once for the reward."""
    import numpy as np
    from ..config.ur5e.scene import FORCE_TORQUE_BODY_NAME, FORCE_TORQUE_PROXIMAL_BODY_NAME

    model = env.robot_pose_model
    sensor_links = {FORCE_TORQUE_BODY_NAME, FORCE_TORQUE_PROXIMAL_BODY_NAME}
    wrist_links = {"wrist_1_link", "wrist_2_link", "wrist_3_link"}
    groups = (
        [box for box in model.colliders if "/ROASRightHand/" in box.path],
        [box for box in model.colliders if box.body_name in sensor_links],
        [box for box in model.colliders if box.body_name in wrist_links],
    )
    if not all(groups):
        raise RuntimeError("Shelf proximity requires colliders on the Hand, F/T sensor, and wrist.")
    boxes = [box for group in groups for box in group]
    link_index = {name: index for index, name in enumerate(model.body_names)}

    # Select the full collision panel at the measured working height. The
    # spawn workspace clips around the posts and is narrower than this panel.
    top = env.spawn_rules.shelf_top + float(env.scene.env_origins[0, 2])
    panels = []
    for box in model.shelf_boxes:
        world_half_extents = np.abs(box.rotation) @ box.half_extents
        width, length = sorted(2.0 * world_half_extents[:2])
        thickness = 2.0 * world_half_extents[2]
        if width > 0.25 and length > 0.5 and thickness < 0.06:
            panels.append((abs(box.center[2] + world_half_extents[2] - top), box))
    if not panels:
        raise RuntimeError("Shelf proximity requires the working shelf collision panel.")
    panel = min(panels, key=lambda entry: entry[0])[1]
    world_to_shelf = model.shelf_root_rotation.T
    panel_center = world_to_shelf @ (panel.center - model.shelf_root_position)
    panel_rotation = world_to_shelf @ panel.rotation

    positions = env.scene["robot"].data.body_link_pos_w
    return _ShelfProximityGeometry(
        link_ids=torch.tensor([link_index[box.body_name] for box in boxes], device=positions.device),
        centers=positions.new_tensor(np.stack([box.center_local for box in boxes])),
        rotations=positions.new_tensor(np.stack([box.rotation_local for box in boxes])),
        half_extents=positions.new_tensor(np.stack([box.half_extents for box in boxes])),
        group_sizes=tuple(len(group) for group in groups),
        panel_center=positions.new_tensor(panel_center),
        panel_rotation=positions.new_tensor(panel_rotation),
        panel_half_extents=positions.new_tensor(panel.half_extents),
    )


def _collider_panel_gap(center, rotation, half_extents, panel_half_extents):
    """Conservative box clearance using the separating gaps in both local frames."""
    inverse = rotation.transpose(-1, -2)
    projected_collider = (rotation.abs() @ half_extents.unsqueeze(-1)).squeeze(-1)
    projected_panel = (inverse.abs() @ panel_half_extents.unsqueeze(-1)).squeeze(-1)
    panel_to_collider = (inverse @ center.unsqueeze(-1)).squeeze(-1)
    panel_gap = (center.abs() - panel_half_extents - projected_collider).clamp_min(0.0)
    collider_gap = (panel_to_collider.abs() - half_extents - projected_panel).clamp_min(0.0)
    return torch.maximum(
        torch.linalg.vector_norm(panel_gap, dim=-1),
        torch.linalg.vector_norm(collider_gap, dim=-1),
    )


def shelf_proximity(env, *, hand_margin=0.005, sensor_margin=0.020, wrist_margin=0.020):
    """Sum one linear approach cost per robot part against the finite working slab."""
    geometry = getattr(env, "_shelf_proximity_geometry", None)
    if geometry is None:
        geometry = _shelf_proximity_geometry(env)
        env._shelf_proximity_geometry = geometry

    robot = env.scene["robot"].data
    shelf_pose = env.scene["shelf"].data.root_link_pose_w
    shelf_rotation = matrix_from_quat(shelf_pose[:, 3:])
    panel_center = shelf_pose[:, :3] + shelf_rotation @ geometry.panel_center
    world_to_panel = (shelf_rotation @ geometry.panel_rotation).transpose(-1, -2).unsqueeze(1)
    link_positions = robot.body_link_pos_w.index_select(1, geometry.link_ids)
    link_rotations = matrix_from_quat(robot.body_link_quat_w.index_select(1, geometry.link_ids))
    link_to_panel = world_to_panel @ link_rotations
    center = ((world_to_panel @ (link_positions - panel_center.unsqueeze(1)).unsqueeze(-1))
              + (link_to_panel @ geometry.centers.unsqueeze(-1))).squeeze(-1)
    rotation = link_to_panel @ geometry.rotations
    gap = _collider_panel_gap(center, rotation, geometry.half_extents, geometry.panel_half_extents)
    gap = torch.nan_to_num(gap, nan=math.inf, posinf=math.inf, neginf=math.inf)
    hand, sensor, wrist = (group.amin(-1) for group in gap.split(geometry.group_sizes, dim=-1))
    return ((1.0 - hand / hand_margin).clamp(0.0, 1.0)
            + (1.0 - sensor / sensor_margin).clamp(0.0, 1.0)
            + (1.0 - wrist / wrist_margin).clamp(0.0, 1.0))


def target_collision(env, *, translation_threshold=0.005,
                     rotation_threshold=math.pi / 180.0, linear_velocity_threshold=0.005,
                     angular_velocity_threshold=0.05):
    """Apply the same shelf moved flag to the Target's world link pose/COM twist."""
    from .events import get_task_state

    state = get_task_state(env)
    data = env.scene["object_collection"].data
    ids = env.task_scene_data.target_id[:, None, None]
    pose = data.object_link_pose_w.gather(1, ids.expand(-1, 1, 7)).squeeze(1)
    velocity = data.object_com_vel_w.gather(1, ids.expand(-1, 1, 6)).squeeze(1)
    return shelf_motion_cost(
        pose, velocity, state.initial_target_pose,
        translation_threshold=translation_threshold, rotation_threshold=rotation_threshold,
        linear_velocity_threshold=linear_velocity_threshold,
        angular_velocity_threshold=angular_velocity_threshold,
    )


def motion_force_growth(env):
    """Squared positive force-norm increase per control step, in N squared."""
    from .events import get_task_state

    return get_task_state(env).force_growth.square()


def motion_torque_growth(env):
    """Squared positive torque-norm increase per control step, in (N*m) squared."""
    from .events import get_task_state

    return get_task_state(env).torque_growth.square()


def hand_action_l2(env):
    """Sum squared raw commands for the six Hand channels before position clipping."""
    action = env.action_manager.action
    if action.ndim != 2 or action.shape[1] != 12:
        raise ValueError("Hand action cost requires [N,12] wrench-hand actions.")
    cost = action[:, 6:].square().sum(-1)
    return torch.nan_to_num(cost, nan=0.0, posinf=0.0, neginf=0.0)


def hand_action_limits(env, *, soft_limit_fraction):
    """Sum distances outside the symmetric soft range of the raw Hand commands."""
    from .events import get_task_state

    action = env.action_manager.action
    if action.ndim != 2 or action.shape[1] != 12:
        raise ValueError("Hand action cost requires [N,12] wrench-hand actions.")
    clip_limits = get_task_state(env).bindings.action_limits[6:]
    soft_limits = soft_limit_fraction * clip_limits
    cost = (action[:, 6:].abs() - soft_limits).clamp_min(0.0).sum(-1)
    return torch.nan_to_num(cost, nan=0.0, posinf=0.0, neginf=0.0)


def motion_action_rate(env):
    """Sum squared changes of the six arm inputs in raw action units.

    Use input bounds matching the observation and the arm action term.
    Native RewardManager applies weight and dt once.
    """
    action, previous = env.action_manager.action, env.action_manager.prev_action
    if action.ndim != 2 or action.shape[1] != 12 or previous.shape != action.shape:
        raise ValueError("Action-rate requires matching [N,12] current/previous arm-hand actions.")
    from .events import get_task_state

    bindings = get_task_state(env).bindings
    projected_action = getattr(bindings, "projected_arm_action", None)
    if projected_action is None:
        limits = bindings.action_limits[:6]
        change = action[:, :6].clamp(-limits, limits) - previous[:, :6].clamp(-limits, limits)
    else:
        change = projected_action.accepted_normalized_actions - projected_action.previous_accepted_normalized_actions
    return torch.nan_to_num(change.square().sum(-1), nan=0.0, posinf=0.0, neginf=0.0)


def motion_joint_velocity(env, asset_cfg):
    """Native selected-joint L2 cost with the same invalid-state protection."""
    from isaaclab.envs.mdp.rewards import joint_vel_l2

    return torch.nan_to_num(joint_vel_l2(env, asset_cfg), nan=0.0, posinf=0.0, neginf=0.0)


def object_stability(env):
    """Blocker-only shelf-relative tilt cost after a five-degree allowance."""
    from .events import get_task_state

    state = get_task_state(env)
    tilt = torch.where(state.active & state.blocker, state.tilt_angle, 0.0)
    excess = (tilt - state.cfg.stability_tilt_slack).clamp_min(0.0)
    risk = state.cfg.stability_tilt_decay * excess
    risk = torch.nan_to_num(risk, nan=math.inf, posinf=math.inf, neginf=math.inf)
    return torch.expm1(-risk.amax(-1))


def singularity_margin(jacobian, *, characteristic_length=0.25):
    """Conservative weakest-direction margin for a batch of six-axis arm Jacobians.

    Scale linear rows by 1/L so linear/angular entries are dimensionless.
    L=0.25 m follows the existing IK position/orientation weighting convention.
    For invertible J_scaled, s=1/||inverse(J_scaled)||_F lies between
    sigma_min/sqrt(6) and sigma_min; it is NOT the exact minimum singular value.
    Native inv_ex(check_errors=False) keeps CUDA errors/results on the device,
    unlike svdvals' host error check. Failed/nonfinite rows conservatively get 0.
    This diagnostic never changes the OSC Jacobian, inverse, or effort targets.
    """
    if jacobian.ndim != 3 or jacobian.shape[-2:] != (6, 6):
        raise ValueError("Singularity requires six arm joints and a Jacobian shaped [N, 6, 6].")
    if not math.isfinite(characteristic_length) or characteristic_length <= 0:
        raise ValueError("Singularity characteristic length must be finite and positive.")
    scaled = torch.cat((jacobian[:, :3] / characteristic_length, jacobian[:, 3:]), dim=1)
    valid = torch.isfinite(scaled).all(dim=(-2, -1))
    identity = torch.eye(6, dtype=jacobian.dtype, device=jacobian.device)
    inverse, info = torch.linalg.inv_ex(torch.where(valid[:, None, None], scaled, identity), check_errors=False)
    norm = torch.linalg.vector_norm(inverse, dim=(-2, -1))
    valid = valid & (info == 0) & torch.isfinite(inverse).all(dim=(-2, -1)) & torch.isfinite(norm) & (norm > 0)
    return torch.where(valid, norm.reciprocal(), 0.0)


def singularity_penalty(margin, *, threshold=0.07, decay=math.log(2.0) / 0.03**2):
    """Zero above the warning margin; bounded exp-minus-one cost below it."""
    safe = torch.where(torch.isfinite(margin), margin.clamp_min(0.0), 0.0)
    cost = (threshold - safe).clamp_min(0.0).square()
    return torch.exp(-decay * cost) - 1.0


def motion_singularity(env):
    """Read the same post-physics arm margin used by the singularity termination."""
    from .events import get_task_state

    state = get_task_state(env)
    return singularity_penalty(
        state.singularity_margin, threshold=state.cfg.motion_singularity_threshold,
        decay=state.cfg.motion_singularity_decay,
    )


def time_penalty(env):
    """Native alive cost, waived only while the current valid success persists."""
    from isaaclab.envs.mdp.rewards import is_alive
    from .events import get_task_state

    state = get_task_state(env)
    return is_alive(env) * (~state.success)


def terminal(env):
    """One-time success/failure payment converted to a native reward rate."""
    from .events import get_task_state

    return get_task_state(env).terminal_reward / env.step_dt
