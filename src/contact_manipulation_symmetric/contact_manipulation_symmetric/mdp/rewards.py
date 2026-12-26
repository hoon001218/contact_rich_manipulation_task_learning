"""Task reward terms following the Sweeping-Policy ManagerBased examples.

Dense terms return an environment-sized raw score or positive cost. The native
RewardManager applies the configured weight and control dt.
Shared physical snapshots avoid duplicate geometry, sensor reads and histories.
"""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_error_magnitude

__all__ = [
    "clearance_quality", "clearance", "clearance_contact_progress",
    "clearance_contact_improvement", "clearance_wrap_improvement", "clearance_regression",
    "shelf_collision", "target_collision", "object_collision",
    "object_motion_cost", "shelf_motion_cost",
    "tactile_pad_points", "tactile_pad_frames", "blocker_distance_quality", "blocker_contact_hold", "blocker_distance",
    "blocker_normal_alignment_quality", "blocker_normal_alignment",
    "blocker_enclosure_quality", "blocker_enclosure", "blocker_unwrapped_motion", "blocker_reentry",
    "blocker_min_distance", "relocation_distance", "blocker_relocation", "blocker_relocation_contact_progress",
    "blocker_relocation_distance_progress",
    "blocker_relocation_distance_improvement", "blocker_relocation_wrap_improvement",
    "blocker_relocation_distance_regression",
    "hand_action_limits",
    "motion_action_rate", "motion_joint_velocity",
    "object_stability",
    "singularity_margin", "time_penalty",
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
                             exclude_fingertips=True):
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
    return blocker_normal_alignment_quality(points, normals, center_w, decay=decay)


def _check_pad_obb_shapes(pad_points, blocker_center, blocker_rotation, blocker_half_extent):
    if pad_points.ndim != 3 or pad_points.shape[1:] != (17, 3):
        raise ValueError("Expected 17 tactile points per environment, shaped [N, 17, 3].")
    batch = pad_points.shape[0]
    if (blocker_center.shape != (batch, 3) or blocker_rotation.shape != (batch, 4)
            or blocker_half_extent.shape != (batch, 3)):
        raise ValueError("Blocker center, wxyz rotation and half extents must have shapes [N, 3/4/3].")


def _blocker_pad_distances(pad_points, blocker_center, blocker_rotation, blocker_half_extent):
    """Current solid-OBB distances [N,17]; invalid pads/geometry become +inf."""
    from .observations import quat_apply, quat_conjugate

    _check_pad_obb_shapes(pad_points, blocker_center, blocker_rotation, blocker_half_extent)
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


def _blocker_pad_weights(env):
    """Share static pad weights across rewards, even if contact hold is disabled."""
    weights = getattr(env, "_blocker_pad_weights", None)
    if weights is None:
        values = getattr(env.cfg, "blocker_pad_weights", None)
        if values is None:
            values = (1.0,) * 17
        if len(values) != 17 or any(not math.isfinite(w) or w < 0 for w in values):
            raise ValueError("blocker_pad_weights must contain 17 finite nonnegative tactile pad weights.")
        with torch.inference_mode(False):
            weights = torch.tensor(values, device=env.device, dtype=torch.float32)
        env._blocker_pad_weights = weights
    return weights


def _current_blocker_contacts(env, threshold):
    """Return the canonical Blocker-only contact mask and native force dtype.

    Pair-filtered native forces exclude shelf/other-object contacts. Reuse the
    sensor's per-environment force cache independently of the contact-hold
    reward and its history, weight or evaluation order.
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
    independent = getattr(getattr(env, "cfg", None), "independent_scene_resets", False)
    blocker_id = (env.task_scene_data.blocker_id if independent
                  else env._episode_reset.shared_sample.blocker_id)
    if sensor._blocker_id is None:
        # A timeline restart loses native views. Let the old hold term clear
        # its continuity before these earlier reward terms reconnect the view.
        contact_hold = getattr(env, "_blocker_contact_hold", None)
        if contact_hold is not None:
            contact_hold.configure_blocker(blocker_id)
    if independent:
        if sensor._blocker_id is not blocker_id:
            sensor.enable_scene_blocker_filtering(env, blocker_id)
    else:
        sensor.enable_blocker_filtering(env.scene["object_collection"], env.scene.env_prim_paths, blocker_id)
    force = sensor.blocker_force_w.index_select(1, binding[1])
    current = (env.task_sensor_reader().tactile_valid & torch.isfinite(force).all(-1)
               & (torch.linalg.vector_norm(force, dim=-1) > threshold))
    return current, force.dtype


def _current_blocker_contact_count(env, threshold, *, weighted=False):
    """Sum valid Blocker pad credits, including full credit for new contacts."""
    current, dtype = _current_blocker_contacts(env, threshold)
    if weighted:
        return (current * _blocker_pad_weights(env)).sum(-1).to(dtype)
    return current.sum(-1).to(dtype)


def _progress_contact_factor(env, threshold):
    weighted = getattr(getattr(env, "cfg", None), "weight_progress_by_pad", False)
    return _current_blocker_contact_count(env, threshold, weighted=weighted)


def _wrap_state(env):
    """Return the shared grasp state even when the time cost is disabled."""
    from .events import get_task_state

    return _update_wrap_state(env, get_task_state(env))


def _update_wrap_state(env, state):
    """Compute the motion and progress gates once for each control interval.

    Any wrap term may run first or alone. A gap in evaluation breaks
    continuity. A partial reset clears only the affected rows in TaskState.
    """
    step = state.last_step
    if state.wrap_step != step:
        cfg = state.cfg
        contacts, dtype = _current_blocker_contacts(env, cfg.tactile_threshold)
        count = contacts.sum(-1).to(dtype)
        enclosed = blocker_enclosure(env) >= cfg.wrap_min_enclosure
        motion_qualified = enclosed & (count >= cfg.wrap_min_contacts)
        progress_qualified = motion_qualified
        if cfg.wrap_progress_requires_thumb or cfg.wrap_progress_thumb_or_palm:
            # Pad 0 (palm) may substitute for pads 1:5 (thumb) in C only.
            first_pad = 0 if cfg.wrap_progress_thumb_or_palm else 1
            thumb_or_palm = contacts[:, first_pad:5].any(dim=1)
            finger = contacts[:, 5:17].any(dim=1)
            progress_qualified = enclosed & thumb_or_palm & finger
        if state.wrap_step == step - 1:
            # Optional legacy weighting affects the multiplier only, never the gate.
            credit = ((contacts * _blocker_pad_weights(env)).sum(-1).to(dtype)
                      if getattr(env.cfg, "weight_progress_by_pad", False) else count)
            state.wrap_active.copy_(state.wrap_qualified & motion_qualified)
            progress_active = state.progress_wrap_qualified & progress_qualified
            state.wrap_factor.copy_(torch.where(progress_active, credit, 0.0))
            # Use the t-1 and t grasp gate even if there is no new progress
            # record to pay. Staying outside preserves the waiver after release.
            state.time_waived.logical_or_(state.blocker_exited_this_step & progress_active)
        else:
            state.wrap_active.zero_()
            state.wrap_factor.zero_()
        state.wrap_qualified.copy_(motion_qualified)
        state.progress_wrap_qualified.copy_(progress_qualified)
        state.wrap_step = step
    return state


@torch.no_grad()
def blocker_unwrapped_motion(env, free_distance=0.010, distance_scale=0.040, cost_scale=0.03, max_cost=0.09):
    """Charge only new peaks in planar displacement outside qualified wrap intervals.

    Distances are in meters. A wrap moves the reference to its latest endpoint
    and clears the segment peak. The episode budget survives every regrasp.
    Return a positive rate so RewardManager's weight of -1 and dt deduct the
    increment exactly once, regardless of how many steps the movement took.
    """
    if not (0.0 <= free_distance < math.inf and 0.0 < distance_scale < math.inf
            and 0.0 <= cost_scale < math.inf and 0.0 <= max_cost < math.inf):
        raise ValueError("Motion cost parameters must be finite and nonnegative with distance_scale > 0.")
    state = _wrap_state(env)
    if state.unwrapped_step != state.last_step:
        xy = state.blocker_center[:, :2]
        anchor = state.unwrapped_anchor_xy
        valid = torch.isfinite(xy).all(-1)
        rebase = valid & (state.wrap_active | ~torch.isfinite(anchor).all(-1))
        anchor.copy_(torch.where(rebase[:, None], xy, anchor))
        distance = torch.linalg.vector_norm(xy - anchor, dim=-1)
        # The quadratic is monotone, so tracking peak cost also tracks peak displacement.
        cost = cost_scale * ((distance - free_distance).clamp_min(0.0) / distance_scale).square()
        peak = state.unwrapped_peak_cost
        next_peak = torch.where(rebase, 0.0, torch.maximum(peak, torch.where(valid, cost, 0.0)))
        remaining = (max_cost - state.unwrapped_episode_cost).clamp_min(0.0)
        state.unwrapped_delta.copy_(torch.minimum((next_peak - peak).clamp_min(0.0), remaining))
        state.unwrapped_episode_cost.add_(state.unwrapped_delta)
        peak.copy_(next_peak)
        state.unwrapped_step = state.last_step
    return state.unwrapped_delta / state.dt


def _positive_improvement(current, previous):
    """Finite, positive one-control-step quality change; invalid pairs pay zero."""
    valid = torch.isfinite(current) & torch.isfinite(previous)
    return torch.where(valid, (current - previous).clamp_min(0.0), 0.0)


class ProgressRecords:
    """Per-environment geometric records, updated once by TaskState before gating."""

    def __init__(self, like):
        self.best_clearance = torch.zeros_like(like)
        self.min_distance = torch.full_like(like, math.inf)
        self.clearance_gain = torch.zeros_like(like)
        self.distance_gain = torch.zeros_like(like)
        self.clearance_valid = torch.zeros_like(like, dtype=torch.bool)
        self.distance_valid = torch.zeros_like(like, dtype=torch.bool)

    def reset(self, ids, distance):
        # The reset overlap defines zero clearance. All goals share one distance.
        self.best_clearance[ids] = 0.0
        self.min_distance[ids] = torch.where(torch.isfinite(distance), distance, math.inf)
        self.clearance_gain[ids] = 0.0
        self.distance_gain[ids] = 0.0
        self.clearance_valid[ids] = True
        self.distance_valid[ids] = torch.isfinite(distance)

    def advance(self, clearance, distance, clearance_valid, distance_valid):
        # Invalid samples cannot set records. The first valid sample after a gap
        # can update the record, but cannot earn progress across that gap.
        clearance_valid = clearance_valid & torch.isfinite(clearance)
        distance_valid = distance_valid & torch.isfinite(distance)
        self.clearance_gain.copy_(torch.where(
            self.clearance_valid & clearance_valid, (clearance - self.best_clearance).clamp_min(0.0), 0.0))
        self.distance_gain.copy_(torch.where(
            self.distance_valid & distance_valid, (self.min_distance - distance).clamp_min(0.0), 0.0))
        self.best_clearance.copy_(torch.where(
            clearance_valid, torch.maximum(self.best_clearance, clearance), self.best_clearance))
        self.min_distance.copy_(torch.where(
            distance_valid, torch.minimum(self.min_distance, distance), self.min_distance))
        self.clearance_valid.copy_(clearance_valid)
        self.distance_valid.copy_(distance_valid)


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


def clearance_contact_improvement(env, threshold=0.01):
    """Positive part of the existing contact-weighted one-step progress.

    The native RewardManager applies a positive weight and dt. The original
    signed function stays available for older reward configurations.
    """
    progress = _clearance_quality_change(env).clamp_min(0.0)
    return _progress_contact_factor(env, threshold) * progress


def clearance_wrap_improvement(env):
    """Gate the new clearance record gain, or the legacy one-step gain."""
    state = _wrap_state(env)
    if state.progress_records is not None:
        return state.wrap_factor * state.progress_records.clearance_gain
    return state.wrap_factor * _clearance_quality_change(env).clamp_min(0.0)


def clearance_regression(env):
    """Nonnegative worsening cost independent of contact or its pad count.

    A fixed negative native term weight scales the quality regression, including
    changes after contact is lost. Finite consecutive geometry samples are still
    required; no change or improvement returns zero. History is read-only.
    """
    return (-_clearance_quality_change(env)).clamp_min(0.0)


@torch.no_grad()
def blocker_reentry(env, clearance_scale=30.0, depth_scale=42.0, reference_speed=4.0, max_loss_ratio=3.0):
    """Charge inward XY depth increases only after the center has left the access rectangle.

    Depth is the distance to the nearest edge inside, zero outside. The cost
    depends only on the geometry, including when the hand releases the object.
    Bound the area component by depth to avoid charging rotation or tiny
    boundary crossings as a large return. RewardManager applies weight and dt.
    """
    from .events import get_task_state

    if not (0.0 < reference_speed < math.inf and 0.0 <= max_loss_ratio < math.inf
            and 0.0 <= clearance_scale < math.inf and 0.0 <= depth_scale < math.inf):
        raise ValueError("Re-entry scales must be finite and nonnegative, with positive reference speed.")
    state = get_task_state(env)
    lower, upper = state.access_region[:, ::2], state.access_region[:, 1::2]

    def depth(center):
        xy = center[:, :2]
        return torch.minimum(xy - lower, upper - xy).amin(dim=-1)

    previous = depth(state.previous_blocker_center)
    current = depth(state.blocker_center)
    valid = torch.isfinite(previous) & torch.isfinite(current)
    state.blocker_center_exited.logical_or_(torch.isfinite(current) & (current <= 0.0))
    delta = torch.where(valid & state.blocker_center_exited, current - previous.clamp_min(0.0), 0.0)
    distance = (delta / (reference_speed * env.step_dt)).clamp(0.0, 1.0)
    loss = torch.minimum(clearance_regression(env), (max_loss_ratio * distance).clamp_max(1.0))
    return clearance_scale * loss + depth_scale * distance


def _current_blocker_obb(env):
    """World-space OBB from the current native pose, including the asset's local center offset."""
    from .observations import quat_apply, quat_conjugate, quat_mul

    scene = env.task_scene_data
    blocker = scene.blocker_id
    pose = env.scene["object_collection"].data.object_link_pose_w.gather(
        1, blocker[:, None, None].expand(-1, 1, 7)).squeeze(1)
    rotation = quat_mul(pose[:, 3:], quat_conjugate(scene.upright[blocker]))
    lower, upper = scene.lower[blocker], scene.upper[blocker]
    center = pose[:, :3] + quat_apply(rotation, (lower + upper) * .5)
    return center, rotation, (upper - lower) * .5


def _current_blocker_pad_distances(env):
    return _blocker_pad_distances(tactile_pad_points(env), *_current_blocker_obb(env))


@torch.no_grad()
def blocker_enclosure_quality(pad_points, blocker_center, blocker_rotation, blocker_half_extent):
    """Fraction of the current 17-point hand hull occupied by the solid Blocker OBB.

    All poses share a frame, rotations are wxyz and lengths are meters. Each
    flat or invalid hull scores zero. No contact or center-in-hull condition.
    """
    from .enclosure import hand_occupancy
    from .observations import quat_apply, quat_conjugate

    _check_pad_obb_shapes(pad_points, blocker_center, blocker_rotation, blocker_half_extent)
    norm = torch.linalg.vector_norm(blocker_rotation, dim=-1, keepdim=True)
    rotation = blocker_rotation / norm.clamp_min(1.e-8)
    local = quat_apply(quat_conjugate(rotation)[:, None], pad_points - blocker_center[:, None])
    valid = (torch.isfinite(local).all(dim=(1, 2)) & (norm[:, 0] > 1.e-8) & torch.isfinite(norm[:, 0])
             & torch.isfinite(blocker_half_extent).all(-1) & (blocker_half_extent > 0).all(-1))
    # An axis of separation excludes the entire convex hull. Mask in place
    # in the batch so the device never needs to send a row count to Python.
    intersects = ((local.amin(1) < blocker_half_extent) & (local.amax(1) > -blocker_half_extent)).all(-1)
    points = torch.where((valid & intersects)[:, None, None], local, 0.)
    return hand_occupancy(points, blocker_half_extent)


def blocker_enclosure(env):
    """Continuous enclosure, also during approach. RewardManager integrates weight and dt."""
    state = getattr(env, "_contact_mdp", None)
    if state is not None and state.enclosure_step == env.common_step_counter:
        return state.enclosure_value
    points, normals = tactile_pad_frames(env)
    points = torch.where(torch.isfinite(normals).all(-1, keepdim=True), points, math.nan)
    value = blocker_enclosure_quality(points, *_current_blocker_obb(env))
    if state is not None:
        state.enclosure_value = value
        state.enclosure_step = env.common_step_counter
    return value


def blocker_distance(env, decay=math.log(2.0) / 0.10):
    """Average the current Blocker proximity score over all tactile pads."""
    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Distance decay must be finite and positive.")
    return torch.exp(-decay * _current_blocker_pad_distances(env)).mean(-1)


@torch.no_grad()
def blocker_min_distance(env, decay=math.log(2.0) / 0.10):
    """Score each pad's closest sampled distance during this episode.

    Allocate history only when this optional reward is used. Different pads
    may reach their minima at different steps. Invalid current pads earn zero
    without erasing valid history. TaskState.reset clears only reset rows.
    """
    from .events import get_task_state

    if not math.isfinite(decay) or decay <= 0:
        raise ValueError("Distance decay must be finite and positive.")
    state = get_task_state(env)
    distance = _current_blocker_pad_distances(env)
    if state.blocker_min_distance is None:
        with torch.inference_mode(False):
            state.blocker_min_distance = torch.full_like(distance, math.inf)
    torch.minimum(state.blocker_min_distance, distance, out=state.blocker_min_distance)
    return torch.where(torch.isfinite(distance),
                       torch.exp(-decay * state.blocker_min_distance), 0.0).mean(-1)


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


def blocker_relocation_contact_progress(env, decay=math.log(2.0) / 0.10, threshold=0.01):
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
    return _current_blocker_contact_count(env, threshold) * torch.where(valid, progress, 0.0)


def _relocation_reference_distance(env, reference_speed):
    if not math.isfinite(reference_speed) or reference_speed <= 0:
        raise ValueError("Relocation reference speed must be finite and positive.")
    dt = env.step_dt
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Relocation control step_dt must be finite and positive.")
    reference_distance = reference_speed * dt
    if not math.isfinite(reference_distance) or reference_distance <= 0:
        raise ValueError("Relocation reference distance must be finite and positive.")
    return reference_distance


def _relocation_distance_change(env, reference_speed):
    """Contact-independent normalized signed distance change, clipped to [-1,1].

    Read the shared consecutive centers and fixed goal polygons, including
    their front corridors when configured. Invalid samples and missing regions
    return zero. No history update, sensor query or additional dt division.
    """
    from .events import get_task_state

    reference_distance = _relocation_reference_distance(env, reference_speed)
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


def blocker_relocation_distance_improvement(env, reference_speed=4.0, threshold=0.01):
    """Positive normalized approach progress weighted by current contact pads."""
    progress = _relocation_distance_change(env, reference_speed).clamp_min(0.0)
    return _progress_contact_factor(env, threshold) * progress


def blocker_relocation_wrap_improvement(env, reference_speed=4.0):
    """Gate the shared nearest-region record gain, or the legacy one-step gain."""
    state = _wrap_state(env)
    if state.progress_records is not None:
        reference = _relocation_reference_distance(env, reference_speed)
        return state.wrap_factor * (state.progress_records.distance_gain / reference).clamp_max(1.0)
    return state.wrap_factor * _relocation_distance_change(env, reference_speed).clamp_min(0.0)


def blocker_relocation_distance_regression(env, reference_speed=4.0):
    """Nonnegative retreat cost independent of contact; use a negative weight.

    Retain the same reference distance and unit saturation as improvement.
    Losing contact does not waive worsening; pad count never scales this cost.
    """
    return (-_relocation_distance_change(env, reference_speed)).clamp_min(0.0)


def object_motion_cost(center, corners, velocity, active, blocker, target):
    """Sum surrounding-object mean OBB corner speeds, in meters per second.

    The linear velocity is measured at the OBB center, in the same fixed axes
    as the corners and angular velocity. Averaging the eight corners preserves
    the physical speed under pure translation; objects themselves are summed.
    Valid costs are unbounded. Nonfinite object measurements contribute zero.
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
    """Separate accepted wrench/hand input variation for the 12D action.

    Clip both samples with the observation's cached native-input bounds, while
    leaving the PPO/manager raw history untouched. The units remain raw action
    units; native RewardManager applies weight and dt once.
    """
    action, previous = env.action_manager.action, env.action_manager.prev_action
    if action.ndim != 2 or action.shape[1] != 12 or previous.shape != action.shape:
        raise ValueError("Action-rate requires matching [N,12] current/previous wrench-hand actions.")
    from .events import get_task_state

    limits = get_task_state(env).bindings.action_limits
    change = action.clamp(-limits, limits) - previous.clamp(-limits, limits)
    wrench_cost = change[:, :6].square().sum(-1)
    hand_cost = change[:, 6:12].square().sum(-1)
    return torch.nan_to_num(wrench_cost + hand_cost, nan=0.0, posinf=0.0, neginf=0.0)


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


def time_penalty(env):
    """Waive the native alive cost while a grasp-qualified exit stays clear."""
    from isaaclab.envs.mdp.rewards import is_alive
    from .events import get_task_state

    state = get_task_state(env)
    return is_alive(env) * (~state.time_waived)
