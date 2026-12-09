"""Plan and refine collision-checked planar Blocker paths for offline evaluation."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from multiview_geometry import convex_hull


_EPS = 1.0e-9
_TRANSLATIONS = tuple((dx, dy) for dx, dy in product((-1, 0, 1), repeat=2) if dx or dy)


@dataclass(frozen=True)
class RelocationPath:
    """Reference length, display samples, and the controls defining the continuous path."""

    length_m: float | None
    poses: np.ndarray
    status: str
    grid_step_m: float
    yaw_step_deg: float
    segments: tuple[np.ndarray, ...] = ()
    lattice_length_m: float | None = None


def _rotate(points, yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return points @ np.array(((cosine, sine), (-sine, cosine)))


def _clear_anchors(xs, ys, footprint, shelf, obstacles, gap=0.0):
    """Find grid centers where a footprint translated to that center is free."""
    lower, upper = footprint.min(axis=0), footprint.max(axis=0)
    keep_x = (xs + lower[0] >= shelf[0] - _EPS) & (xs + upper[0] <= shelf[1] + _EPS)
    keep_y = (ys + lower[1] >= shelf[2] - _EPS) & (ys + upper[1] <= shelf[3] + _EPS)
    valid = keep_x[:, None] & keep_y[None, :]
    for obstacle in obstacles:
        # A moving footprint intersects an obstacle iff its center lies in
        # this Minkowski difference. Distance to it is the footprint gap.
        forbidden = convex_hull((obstacle[:, None] - footprint[None, :]).reshape(-1, 2))
        lower = forbidden.min(axis=0) - gap
        upper = forbidden.max(axis=0) + gap
        x0, x1 = np.searchsorted(xs, (lower[0] - _EPS, upper[0] + _EPS))
        y0, y1 = np.searchsorted(ys, (lower[1] - _EPS, upper[1] + _EPS))
        view = valid[x0:x1, y0:y1]
        if not view.any():
            continue
        local_x, local_y = np.nonzero(view)
        points = np.column_stack((xs[x0 + local_x], ys[y0 + local_y]))
        edges = np.roll(forbidden, -1, axis=0) - forbidden
        lens = np.linalg.norm(edges, axis=1)
        offsets = points[:, None, :] - forbidden[None, :, :]
        signed = (edges[None, :, 0] * offsets[..., 1] - edges[None, :, 1] * offsets[..., 0]) / lens
        inside = np.all(signed > _EPS, axis=1)
        if gap > 0.0:
            fraction = np.clip((offsets * edges).sum(axis=2) / lens**2, 0.0, 1.0)
            nearest = offsets - fraction[..., None] * edges
            inside |= np.min((nearest**2).sum(axis=2), axis=1) < (gap - min(gap, _EPS)) ** 2
        view[local_x[inside], local_y[inside]] = False
    return valid


def _swept_footprints(local, yaw, yaw_delta, movement):
    """Enclose the continuous motion between grid poses, including corner arcs."""
    intervals = max(1, math.ceil(abs(yaw_delta) / math.radians(5.0)))
    angle = yaw_delta / intervals
    radius = np.max(np.linalg.norm(local, axis=1))
    # The linear-interpolation error bound applies to each rotating corner;
    # center translation is already linear and adds no error.
    arc_padding = radius * angle**2 / 8.0
    padding = arc_padding * np.asarray(tuple(product((-1, 1), repeat=2)))
    previous = _rotate(local, yaw)
    for step in range(1, intervals + 1):
        blend = step / intervals
        current = _rotate(local, yaw + yaw_delta * blend) + movement * blend
        endpoints = np.concatenate((previous, current))
        yield convex_hull((endpoints[:, None] + padding[None]).reshape(-1, 2))
        previous = current


def _relaxed_distances(free, goals, step):
    """Lower bound from the XY graph after removing its yaw constraints."""
    nx, ny = free.shape
    indices = np.arange(nx * ny).reshape(nx, ny)
    starts, ends, costs = [], [], []
    for dx, dy in _TRANSLATIONS:
        x0, x1 = max(0, -dx), min(nx, nx - dx)
        y0, y1 = max(0, -dy), min(ny, ny - dy)
        start = (slice(x0, x1), slice(y0, y1))
        end = (slice(x0 + dx, x1 + dx), slice(y0 + dy, y1 + dy))
        allowed = free[start] & free[end]
        starts.append(indices[start][allowed])
        ends.append(indices[end][allowed])
        costs.append(np.full(np.count_nonzero(allowed), step * math.hypot(dx, dy)))
    graph = csr_matrix(
        (np.concatenate(costs), (np.concatenate(starts), np.concatenate(ends))),
        shape=(nx * ny, nx * ny),
    )
    return dijkstra(graph, indices=np.flatnonzero(goals), min_only=True).reshape(nx, ny)


def _grid_coordinates(origin, lower, upper, step):
    first = math.ceil((lower - origin - _EPS) / step)
    last = math.floor((upper - origin + _EPS) / step)
    return origin + step * np.arange(first, last + 1), -first


def _search(xs, ys, yaws, start, allowed, goals, local, shelf, obstacles, grid_step, yaw_step):
    nx, ny = len(xs), len(ys)
    layer_size = nx * ny
    lower = _relaxed_distances(allowed.any(axis=0), goals.any(axis=0), grid_step)
    if not np.isfinite(lower[start[1], start[2]]):
        return None, np.empty((0, 3))

    start_idx = (start[0] * nx + start[1]) * ny + start[2]
    distances = np.full(allowed.size, np.inf)
    distances[start_idx] = 0.0
    parents = np.full(allowed.size, -1, dtype=np.intp)
    heuristic = lower[start[1], start[2]]
    queue = [(heuristic, heuristic, 0.0, start_idx)]
    neighbors = [(dx, dy, turn, grid_step * math.hypot(dx, dy))
                 for (dx, dy), turn in product((*_TRANSLATIONS, (0, 0)), (0, -1, 1))
                 if dx or dy or turn]
    edges = {}
    finish = None

    while queue:
        _, _, distance, node = heapq.heappop(queue)
        if distance != distances[node]:
            continue
        angle, idx = divmod(node, layer_size)
        x, y = divmod(idx, ny)
        if goals[angle, x, y]:
            finish = node
            break
        for dx, dy, turn, cost in neighbors:
            xx, yy = x + dx, y + dy
            next_angle = (angle + turn) % len(yaws)
            if not (0 <= xx < nx and 0 <= yy < ny and allowed[next_angle, xx, yy]):
                continue
            other = (next_angle * nx + xx) * ny + yy
            tentative = distance + cost
            h = lower[xx, yy]
            if tentative >= distances[other] - _EPS or not np.isfinite(h):
                continue

            forward = angle, dx, dy, turn
            backward = next_angle, -dx, -dy, -turn
            if forward in edges:
                clear = edges[forward][x, y]
            elif backward in edges:
                clear = edges[backward][xx, yy]
            else:
                shift = grid_step * np.array((dx, dy))
                sweeps = _swept_footprints(local, yaws[angle], turn * yaw_step, shift)
                valid = np.logical_and.reduce([_clear_anchors(xs, ys, sweep, shelf, obstacles) for sweep in sweeps])
                edges[forward] = valid
                clear = valid[x, y]
            if clear:
                distances[other] = tentative
                parents[other] = node
                heapq.heappush(queue, (tentative + h, h, tentative, other))

    if finish is None:
        return None, np.empty((0, 3))
    path = []
    current = finish
    while current >= 0:
        angle, idx = divmod(current, layer_size)
        x, y = divmod(idx, ny)
        path.append((xs[x], ys[y], yaws[angle]))
        current = parents[current]
    poses = np.array(path[::-1])
    poses[:, 2] = np.unwrap(poses[:, 2], period=math.pi)
    return float(distances[finish]), poses


def _clear_sweep(footprint, shelf, obstacles):
    zero = np.zeros(1)
    return bool(_clear_anchors(zero, zero, footprint, shelf, obstacles)[0, 0])


def _shortcut_path(poses, local, shelf, obstacles):
    """Find the shortest collision-free subsequence of the lattice poses."""
    count = len(poses)
    length = np.zeros(count)
    segments = np.zeros(count, dtype=int)
    parent = np.arange(count) - 1
    turn = np.zeros(count)
    for end in range(1, count):
        difference = poses[end] - poses[:end]
        costs = length[:end] + np.linalg.norm(difference[:, :2], axis=1)
        length[end] = costs[-1]  # The adjacent lattice edge is already certified.
        segments[end] = segments[end - 1] + 1
        turn[end] = difference[-1, 2]
        for start in np.lexsort((segments[:end], costs)):
            if start == end - 1 or costs[start] > length[end] + _EPS:
                continue
            if costs[start] >= length[end] - _EPS and segments[start] + 1 >= segments[end]:
                continue
            angle = (difference[start, 2] + math.pi / 2) % math.pi - math.pi / 2
            sweeps = _swept_footprints(local, poses[start, 2], angle, difference[start, :2])
            if all(_clear_sweep(sweep + poses[start, :2], shelf, obstacles) for sweep in sweeps):
                length[end] = costs[start]
                segments[end] = segments[start] + 1
                parent[end], turn[end] = start, angle
    indices = [count - 1]
    while parent[indices[-1]] >= 0:
        indices.append(parent[indices[-1]])
    indices.reverse()
    result = poses[indices].copy()
    result[:, 2] = poses[0, 2] + np.cumsum(turn[indices])
    return result


def _split_curve(control, t):
    """Split a quadratic Bézier into its two exact subcurves."""
    left, right = (1 - t) * control[:-1] + t * control[1:]
    middle = (1 - t) * left + t * right
    return np.stack((control[0], left, middle)), np.stack((middle, right, control[-1]))


def _curve_is_clear(control, local, shelf, obstacles):
    """Certify the swept OBB using a chord envelope of the curved XY and yaw."""
    first, middle, last = control
    curvature = first - 2 * middle + last
    radius = np.linalg.norm(local, axis=1).max()
    # A quadratic departs from its chord by at most a quarter of its second
    # difference. The orientation deviation contributes at most radius times
    # the angular deviation, plus the corner arc error along linear yaw.
    padding = (np.linalg.norm(curvature[:2]) + radius * abs(curvature[2])) / 4
    padding += radius * (last[2] - first[2]) ** 2 / 8
    corners = np.concatenate([_rotate(local, pose[2]) + pose[:2] for pose in (first, last)])
    offsets = padding * np.asarray(tuple(product((-1, 1), repeat=2)))
    enclosure = convex_hull((corners[:, None] + offsets).reshape(-1, 2))
    if _clear_sweep(enclosure, shelf, obstacles):
        return True
    if padding <= 0.0001:
        return False
    return all(_curve_is_clear(part, local, shelf, obstacles) for part in _split_curve(control, .5))


def _round_corners(poses, local, shelf, obstacles):
    segments = []
    start = poses[0]
    for before, corner, after in zip(poses[:-2], poses[1:-1], poses[2:]):
        incoming, outgoing = corner - before, after - corner
        lengths = np.linalg.norm(np.stack((incoming[:2], outgoing[:2])), axis=1)
        curve = None
        if np.min(lengths) > _EPS and np.linalg.norm((incoming[:2] / lengths[0]) - (outgoing[:2] / lengths[1])) > .001:
            for fraction in (.45, .25, .125):
                control = np.stack((corner - fraction * incoming, corner, corner + fraction * outgoing))
                if _curve_is_clear(control, local, shelf, obstacles):
                    curve = control
                    break
        stop = corner if curve is None else curve[0]
        segments.append(np.stack((start, stop)))
        start = stop
        if curve is not None:
            segments.append(curve)
            start = curve[-1]
    if len(poses) > 1:
        segments.append(np.stack((start, poses[-1])))
    return tuple(segments)


def _segment_pose(control, t):
    if len(control) == 2:
        return (1 - t) * control[0] + t * control[1]
    return (1 - t)**2 * control[0] + 2 * t * (1 - t) * control[1] + t**2 * control[2]


def _segment_length(control):
    legs = np.diff(control[:, :2], axis=0)
    if len(legs) == 1:
        return float(np.linalg.norm(legs[0]))
    return quad(lambda t: 2 * np.linalg.norm((1 - t) * legs[0] + t * legs[1]), 0, 1)[0]


def _trim_to_goal(segments, local, shelf, obstacles, access, margin):
    def is_goal(pose):
        footprint = _rotate(local, pose[2]) + pose[:2]
        lateral = footprint[:, 1].max() <= access[0] + _EPS or footprint[:, 1].min() >= access[1] - _EPS
        if not lateral:
            return False
        zero = np.zeros(1)
        return _clear_anchors(zero, zero, footprint, shelf, obstacles, margin)[0, 0]

    for index, control in enumerate(segments):
        previous = 0.0
        for t in np.linspace(.125, 1.0, 8):
            if not is_goal(_segment_pose(control, t)):
                previous = t
                continue
            low, high = previous, t
            for _ in range(18):
                middle = (low + high) / 2
                if is_goal(_segment_pose(control, middle)):
                    high = middle
                else:
                    low = middle
            shortened = (np.stack((control[0], _segment_pose(control, high))) if len(control) == 2
                         else _split_curve(control, high)[0])
            return (*segments[:index], shortened)
    return segments


def _display_samples(start, segments):
    poses = [start]
    for control in segments:
        differences = np.diff(control, axis=0)
        steps = max(1, math.ceil(np.linalg.norm(differences[:, :2], axis=1).sum() / .002),
                    math.ceil(np.abs(differences[:, 2]).sum() / math.radians(2)))
        poses.extend(_segment_pose(control, step / steps) for step in range(1, steps + 1))
    return np.asarray(poses)


def shortest_relocation_path(
    start_xy, start_yaw, blocker_size_xy, shelf_bounds, access_y_bounds, obstacles, *,
    grid_step=0.005, yaw_step_deg=10.0, goal_margin=0.003,
) -> RelocationPath:
    """Find the closest allowed lateral destination by moving the Blocker footprint.

    Shelf bounds are (xmin, xmax, ymin, ymax). Distances use meters and yaws use
    radians except the yaw grid option. The start pose is a lattice node.
    Any yaw is valid at either lateral exit if the complete footprint fits and
    has the requested goal clearance from all fixed non-Blocker footprints.
    Costs count only XY translation. Each side's lattice solution seeds a
    continuous shortcut and corner refinement, with conservative swept-footprint
    checks. The result is the shortest refined candidate found.
    """
    start = np.asarray(start_xy, dtype=float)
    size = np.asarray(blocker_size_xy, dtype=float)
    shelf = np.asarray(shelf_bounds, dtype=float)
    access = np.asarray(access_y_bounds, dtype=float)
    if start.shape != (2,) or size.shape != (2,) or shelf.shape != (4,) or access.shape != (2,):
        raise ValueError("Expected start XY, Blocker size XY, shelf bounds, and two Access Y limits.")
    if not np.isfinite(np.r_[start, start_yaw, size, shelf, access, grid_step, yaw_step_deg, goal_margin]).all():
        raise ValueError("Path geometry and lattice settings must be finite.")
    if np.any(size <= 0) or shelf[0] >= shelf[1] or shelf[2] >= shelf[3] or access[0] >= access[1]:
        raise ValueError("Blocker size and region extents must be positive.")
    if grid_step <= 0 or yaw_step_deg <= 0 or goal_margin < 0:
        raise ValueError("Grid spacing must be positive and goal margin must be nonnegative.")
    obstacle_hulls = []
    for polygon in obstacles:
        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("Obstacle footprints must be finite XY polygons.")
        hull = convex_hull(points)
        if len(hull) < 3:
            raise ValueError("Obstacle footprints must have positive area.")
        obstacle_hulls.append(hull)

    yaw_count = max(3, math.ceil(180.0 / yaw_step_deg))
    yaw_step = math.pi / yaw_count
    yaws = (start_yaw + yaw_step * np.arange(yaw_count))
    local = 0.5 * size * np.asarray(((-1, -1), (1, -1), (1, 1), (-1, 1)))
    footprints = [_rotate(local, yaw) for yaw in yaws]
    start_footprint = footprints[0]

    def unavailable(status):
        return RelocationPath(None, np.empty((0, 3)), status, grid_step, math.degrees(yaw_step))

    if not _clear_anchors(start[:1], start[1:], start_footprint, shelf, ())[0, 0]:
        return unavailable("initial_outside_shelf")
    if not _clear_anchors(start[:1], start[1:], start_footprint, shelf, obstacle_hulls)[0, 0]:
        return unavailable("initial_collision")

    xs, x_idx = _grid_coordinates(start[0], shelf[0], shelf[1], grid_step)
    ys, y_idx = _grid_coordinates(start[1], shelf[2], shelf[3], grid_step)
    allowed = np.stack([_clear_anchors(xs, ys, p, shelf, obstacle_hulls) for p in footprints])
    goals = np.zeros((2, *allowed.shape), dtype=bool)
    for angle, footprint in enumerate(footprints):
        low, high = footprint[:, 1].min(), footprint[:, 1].max()
        clear = _clear_anchors(xs, ys, footprint, shelf, obstacle_hulls, goal_margin)
        goals[0, angle] = (ys + high <= access[0] + _EPS)[None, :] & clear
        goals[1, angle] = (ys + low >= access[1] - _EPS)[None, :] & clear

    half_width = size.min() / 2
    lower = np.maximum(0, (start[1] - access[0] + half_width, access[1] - start[1] + half_width))
    best = None
    for side in np.argsort(lower):
        if not goals[side].any() or (best is not None and lower[side] >= best.length_m):
            continue
        lattice_length, path = _search(xs, ys, yaws, (0, x_idx, y_idx), allowed, goals[side], local, shelf,
                                       obstacle_hulls, grid_step, yaw_step)
        if lattice_length is None:
            continue
        route = _shortcut_path(path, local, shelf, obstacle_hulls)
        segments = _round_corners(route, local, shelf, obstacle_hulls)
        segments = _trim_to_goal(segments, local, shelf, obstacle_hulls, access, goal_margin)
        length = sum(map(_segment_length, segments))
        if best is None or length < best.length_m:
            best = RelocationPath(length, _display_samples(path[0], segments), "ok", grid_step,
                                  math.degrees(yaw_step), segments, lattice_length)
    return unavailable("unreachable") if best is None else best
