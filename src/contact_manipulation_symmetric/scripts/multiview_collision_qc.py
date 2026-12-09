"""Screen archived object trajectories for possible collider overlap on CPU."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ColliderFootprint:
    """The archived convex XY envelope and local bounds of one collider asset."""

    vertices_xy_m: np.ndarray
    bounds_m: np.ndarray

    @cached_property
    def _prisms(self):
        return _local_prisms(self)


@dataclass
class CollisionOverlap:
    """One contiguous interval with overlap in two convex collider proxies."""

    first_object: int
    second_object: int
    start_frame: int
    end_frame: int
    peak_frame: int
    peak_xy_overlap_m: float
    height_overlap_at_peak_m: float
    strongest_shared_slice_xy_overlap_m: float = 0.0
    shared_slice_frame: int | None = None


def load_collider_footprints(layout_assets_path):
    """Load the canonical collider geometry keyed by the recorded object name."""
    layout_assets = json.loads(Path(layout_assets_path).read_text())
    footprints = {}
    for geometry in layout_assets["geometries"]:
        name = geometry["name"]
        if name in footprints:
            raise ValueError(f"Duplicate collider footprint for {name!r}.")
        footprints[name] = ColliderFootprint(
            np.asarray(geometry["collision_footprint_vertices"], dtype=float),
            np.asarray((geometry["lower"], geometry["upper"]), dtype=float),
        )
    return footprints


def _polygon(points):
    if len(points) < 3:
        return None
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        return None


def _normals(polygon):
    edges = np.roll(polygon, -1, axis=0) - polygon
    length = np.linalg.norm(edges, axis=1)
    valid = length > 1.0e-12
    return edges[valid, ::-1] * (-1.0, 1.0) / length[valid, None]


def _depth(first, second):
    first_points, first_axes = first
    second_points, second_axes = second
    axes = np.concatenate((first_axes, second_axes))
    a = first_points @ axes.T
    b = second_points @ axes.T
    return float(np.minimum(a.max(0) - b.min(0), b.max(0) - a.min(0)).min())


def _outer_polygon(points):
    """A conservative low-vertex envelope of a dense sampled outline."""
    if len(points) <= 16:
        return points
    angle = np.arange(16) * (2 * np.pi / 16)
    axis = np.column_stack((np.cos(angle), np.sin(angle)))
    support = (points @ axis.T).max(axis=0) + 1.0e-10
    return np.linalg.solve(
        np.stack((axis, np.roll(axis, -1, axis=0)), axis=1),
        np.column_stack((support, np.roll(support, -1)))[..., None],
    )[..., 0]


def _local_prisms(footprint):
    bounds = np.asarray(footprint.bounds_m, dtype=float)
    vertices = np.asarray(footprint.vertices_xy_m, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("Collider bounds must contain finite lower and upper XYZ triples.")
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
        raise ValueError("Collider footprint must contain finite XY vertices.")
    vertices = _polygon(vertices)
    if vertices is None:
        raise ValueError("Collider footprint must have positive area.")
    center = bounds.mean(axis=0)
    height = bounds[:, 2] - center[2]

    def prism(outline):
        xy = np.broadcast_to(outline[None] - center[:2], (2, len(outline), 2))
        return np.concatenate((xy, np.broadcast_to(height[:, None, None], (*xy.shape[:2], 1))), axis=2)

    return prism(vertices), prism(_outer_polygon(vertices))


def _project(pose, keep_order):
    points = pose.reshape(-1, 3)
    xy = pose[0, :, :2] if keep_order else _polygon(points[:, :2])
    if xy is None:
        return None
    return (xy, _normals(xy)), float(points[:, 2].min()), float(points[:, 2].max())


def _horizontal_slice(pose, z):
    bottom, top = pose
    if max(bottom[:, 2]) <= z <= min(top[:, 2]):
        ratio = (z - bottom[:, 2]) / (top[:, 2] - bottom[:, 2])
        xy = bottom[:, :2] + (top[:, :2] - bottom[:, :2]) * ratio[:, None]
        return xy, _normals(xy)
    start = np.concatenate((bottom, top, bottom))
    end = np.concatenate((np.roll(bottom, -1, axis=0), np.roll(top, -1, axis=0), top))
    a, b = start[:, 2] - z, end[:, 2] - z
    crossed = (a < 0.0) != (b < 0.0)
    points = start[crossed] + (end[crossed] - start[crossed]) * (a[crossed] / (a[crossed] - b[crossed]))[:, None]
    xy = _polygon(np.concatenate((points[:, :2], start[abs(a) <= 1.0e-10, :2])))
    return (xy, _normals(xy)) if xy is not None else None


def _shared_slice_depth(first, second, lower, upper, flat, xy_depth):
    if flat:
        return xy_depth
    first_lower = max(first[0, :, 2].max(), second[0, :, 2].max(), lower)
    first_upper = min(first[1, :, 2].min(), second[1, :, 2].min(), upper)
    heights = ([0.5 * (first_lower + first_upper)] if first_lower < first_upper else
               [lower + fraction * (upper - lower) for fraction in (0.25, 0.5, 0.75)])
    best = 0.0
    for z in heights:
        a, b = _horizontal_slice(first, z), _horizontal_slice(second, z)
        if a is not None and b is not None:
            best = max(best, _depth(a, b))
    return best


def screen_scene_collisions(
    obb_corners_w,
    obb_centers_w,
    obb_rotations_wxyz,
    active,
    collider_footprints,
    *,
    frame_numbers=None,
    min_xy_overlap_m=0.005,
    min_vertical_overlap_m=0.005,
):
    """Group overlapping collider-proxy frames by object pair and contiguous frame.

    Corners, centers and canonical wxyz rotations have shapes (F,N,8,3), (F,N,3)
    and (F,N,4). The active mask has shape (N,) or (F,N). Supply N footprints
    in object-axis order. Use None only for slots that are always inactive.

    The recorded OBBs provide a broad phase. The narrow phase transforms the
    collider's canonical convex footprint extruded through its local Z bounds,
    and measures XY SAT overlap and shared height. A positive shared slice
    measures overlap of those conservative proxies at the same height. This
    screen supplies evidence to review. The source footprint and height alone
    cannot establish interpenetration of the original 3D collision meshes.
    """
    corners = np.asarray(obb_corners_w, dtype=float)
    centers = np.asarray(obb_centers_w, dtype=float)
    rotations = np.asarray(obb_rotations_wxyz, dtype=float)
    if corners.ndim != 4 or corners.shape[2:] != (8, 3):
        raise ValueError("Expected OBB corners shaped (frames, objects, 8, 3).")
    count, objects = corners.shape[:2]
    if centers.shape != (count, objects, 3) or rotations.shape != (count, objects, 4):
        raise ValueError("Centers and wxyz rotations must match the corners' frame and object axes.")
    mask = np.asarray(active, dtype=bool)
    if mask.shape == (objects,):
        mask = np.broadcast_to(mask, (count, objects))
    if mask.shape != (count, objects) or len(collider_footprints) != objects:
        raise ValueError("Collider footprints and activity must match the object axis.")
    numbers = np.arange(count) if frame_numbers is None else np.asarray(frame_numbers)
    if (numbers.shape != (count,) or not np.issubdtype(numbers.dtype, np.integer)
            or np.any(np.diff(numbers) <= 0)):
        raise ValueError("Frame numbers must be strictly increasing integers.")
    limits = np.array([min_xy_overlap_m, min_xy_overlap_m, min_vertical_overlap_m])
    if not np.isfinite(limits).all() or (limits < 0.0).any():
        raise ValueError("Overlap limits must be finite and nonnegative.")
    used = mask.any(axis=0)
    if any(collider_footprints[i] is None for i in np.flatnonzero(used)):
        raise ValueError("An active object is missing collider geometry.")
    prisms = [(footprint._prisms if relevant else None)
              for footprint, relevant in zip(collider_footprints, used)]
    first, second = np.triu_indices(objects, k=1)
    good = (mask & np.isfinite(corners).all(axis=(2, 3)) & np.isfinite(centers).all(axis=2)
            & np.isfinite(rotations).all(axis=2) & (np.linalg.norm(rotations, axis=2) > 1.0e-12))
    lo, hi = corners.min(axis=2), corners.max(axis=2)
    candidates = (good[:, first] & good[:, second] &
                  ((np.minimum(hi[:, first], hi[:, second]) -
                    np.maximum(lo[:, first], lo[:, second])) > limits).all(axis=2))
    accepted = {}
    events = []
    for frame in np.flatnonzero(candidates.any(axis=1)):
        indices = np.flatnonzero(candidates[frame])
        left, right = first[indices], second[indices]
        selected = np.unique(np.r_[left, right])
        matrices = Rotation.from_quat(rotations[frame, selected][:, [1, 2, 3, 0]]).as_matrix()
        geometry = {}
        for i, matrix in zip(selected, matrices):
            flat = np.max(np.abs(matrix[2, :2])) < 1.0e-10 and matrix[2, 2] > 0.0
            exact, outer = prisms[i]
            center = centers[frame, i]
            outer_pose = outer @ matrix.T + center
            geometry[i] = matrix, center, exact, flat, _project(outer_pose, flat)
        world = {}
        for i, j in zip(left, right):
            out_a, out_b = geometry[i][-1], geometry[j][-1]
            if (out_a is None or out_b is None or _depth(out_a[0], out_b[0]) <= min_xy_overlap_m):
                continue
            for k in (i, j):
                if k not in world:
                    matrix, center, local, flat, _ = geometry[k]
                    pose = local @ matrix.T + center
                    world[k] = pose, flat, _project(pose, flat)
            pose_a, flat_a, a = world[i]
            pose_b, flat_b, b = world[j]
            if a is None or b is None:
                continue
            floor, ceiling = max(a[1], b[1]), min(a[2], b[2])
            height = ceiling - floor
            if height <= min_vertical_overlap_m:
                continue
            xy = _depth(a[0], b[0])
            if xy <= min_xy_overlap_m:
                continue
            z_slice = _shared_slice_depth(pose_a, pose_b, floor, ceiling, flat_a and flat_b, xy)
            number = int(numbers[frame])
            pair = int(i), int(j)
            event = accepted.get(pair)
            if event is None or event.end_frame + 1 != number:
                event = CollisionOverlap(*pair, number, number, number, xy, height)
                events.append(event)
                accepted[pair] = event
            event.end_frame = number
            if xy > event.peak_xy_overlap_m:
                event.peak_frame = number
                event.peak_xy_overlap_m = xy
                event.height_overlap_at_peak_m = height
            if z_slice > event.strongest_shared_slice_xy_overlap_m:
                event.strongest_shared_slice_xy_overlap_m = z_slice
                event.shared_slice_frame = number
    return tuple(events)
