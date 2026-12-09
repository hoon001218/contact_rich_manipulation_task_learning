"""Planar footprint geometry and Access bounds for recorded multiview Scenes."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


_AREA_ERROR_MM2 = 0.05
_BOUND_AGREEMENT_MM = 0.2
_MIN_SENSITIVITY_MM2_PER_MM = 1.0


def convex_hull(points):
    """Return the counterclockwise hull of finite XY points, without a closing vertex."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Hull points must be finite XY coordinates with shape (N, 2).")
    ordered = sorted(set(map(tuple, points)))
    if len(ordered) <= 2:
        return np.asarray(ordered, dtype=np.float64).reshape(-1, 2)

    def half(order):
        result = []
        for point in order:
            while len(result) >= 2:
                first, second = result[-2:]
                cross = (second[0] - first[0]) * (point[1] - second[1]) - (
                    second[1] - first[1]
                ) * (point[0] - second[0])
                if cross > 1e-13:
                    break
                result.pop()
            result.append(point)
        return result[:-1]

    return np.asarray(half(ordered) + half(reversed(ordered)), dtype=np.float64)


def _clip_x(polygon, bound, side):
    """Clip a convex polygon to one vertical half-plane."""
    if not len(polygon):
        return polygon
    result = []
    previous = polygon[-1]
    previous_distance = side * (previous[0] - bound)
    for current in polygon:
        distance = side * (current[0] - bound)
        if (distance >= 0) != (previous_distance >= 0):
            fraction = previous_distance / (previous_distance - distance)
            result.append(previous + fraction * (current - previous))
        if distance >= 0:
            result.append(current)
        previous, previous_distance = current, distance
    return np.asarray(result, dtype=np.float64).reshape(-1, 2)


def _ordered_pair(bounds, label):
    values = np.asarray(bounds, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all() or not values[0] < values[1]:
        raise ValueError(f"{label} must contain two finite increasing bounds.")
    return values


def recover_access_y(blocker_corners_xy, overlap_m2, access_x_bounds, target_corners_xy, shelf_y_bounds):
    """Infer both Access Y bounds in metres from recorded footprint intersections.

    Supply the actual fixed Access X bounds, including the front inset used by
    the recording, and use the same XY frame for all coordinates. The Target
    hull locates the search interval and seeds the fit. The overlap measurements
    have to constrain both bounds before either is used as a planning reference.

    The result is ``(bounds, "ok")`` or ``(None, status)``, where the unavailable
    status is ``no_valid_frames``, ``inconsistent`` or ``unidentifiable``.
    """
    corners = np.asarray(blocker_corners_xy, dtype=np.float64)
    observed = np.asarray(overlap_m2, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[1] < 3 or corners.shape[2] != 2:
        raise ValueError("Blocker corners must have shape (frames, corners, 2).")
    if observed.shape != (len(corners),):
        raise ValueError("Record exactly one Access overlap value per Blocker frame.")
    x_min, x_max = _ordered_pair(access_x_bounds, "Access X bounds")
    y_min, y_max = _ordered_pair(shelf_y_bounds, "Shelf Y bounds")
    target = convex_hull(target_corners_xy)
    if len(target) < 3:
        raise ValueError("The Target requires a nondegenerate footprint.")
    target_limits = np.array([target[:, 1].min(), target[:, 1].max()])
    target_y = float(np.mean(target_limits))
    if not y_min < target_y < y_max:
        raise ValueError("The Target footprint center must lie inside the shelf Y bounds.")

    valid = np.isfinite(corners).all(axis=(1, 2)) & np.isfinite(observed) & (observed >= 0)
    if not valid.any():
        return None, "no_valid_frames"
    polygons = [
        _clip_x(_clip_x(convex_hull(points), x_min, 1), x_max, -1)
        for points in corners[valid]
    ]
    observed_mm2 = observed[valid] * 1e6
    if max(map(len, polygons)) < 3:
        if np.max(observed_mm2) > _AREA_ERROR_MM2:
            return None, "inconsistent"
        return None, "unidentifiable"

    # Pad by repeating the last vertex. Duplicate vertices contribute zero to
    # the integral, as do empty or line-shaped intersections with the X slab.
    vertices = np.zeros((len(polygons), max(map(len, polygons)), 2), dtype=np.float64)
    for index, polygon in enumerate(polygons):
        if len(polygon) >= 3:
            vertices[index, :len(polygon)] = polygon
            vertices[index, len(polygon):] = polygon[-1]
    vertices[..., 0] -= x_min
    x0, y0 = vertices.transpose(2, 0, 1)
    dx, dy = (np.roll(vertices, -1, axis=1) - vertices).transpose(2, 0, 1)
    safe_dy = np.where(dy == 0, 1.0, dy)
    upward = dy > 0
    edge_lower = np.minimum(y0, y0 + dy)
    edge_upper = np.maximum(y0, y0 + dy)

    def area_below(y_mm):
        # Green's theorem gives area = integral x dy around a CCW polygon.
        # Clip each edge parametrically. The new horizontal edge adds zero.
        fraction = np.clip((y_mm * 1e-3 - y0) / safe_dy, 0.0, 1.0)
        integral = dy * fraction * (x0 + 0.5 * dx * fraction)
        edge_area = np.where(upward, integral, dy * (x0 + 0.5 * dx) - integral)
        return edge_area.sum(axis=1) * 1e6

    def residual(bounds_mm):
        return area_below(bounds_mm[1]) - area_below(bounds_mm[0]) - observed_mm2

    def width_at(y_mm):
        y = y_mm * 1e-3
        intersects = (edge_lower <= y) & (y < edge_upper)
        x = x0 + dx * (y - y0) / safe_dy
        return (x * np.sign(dy) * intersects).sum(axis=1) * 1e3

    def jacobian(bounds_mm):
        return np.column_stack((-width_at(bounds_mm[0]), width_at(bounds_mm[1])))

    lower = np.array([y_min, target_y]) * 1e3
    upper = np.array([target_y, y_max]) * 1e3
    estimate = target_limits * 1e3 + np.array([-10.0, 10.0])
    starts = (
        estimate, estimate + [-20, 20], estimate + [20, -20],
        estimate - 20, estimate + 20, (lower + upper) * 0.5,
    )
    consistent = []
    for start in starts:
        fit = least_squares(
            residual, np.clip(start, lower, upper), bounds=(lower, upper), jac=jacobian,
            max_nfev=60, ftol=1e-9, xtol=1e-9, gtol=1e-9,
        )
        if np.max(np.abs(fit.fun)) <= _AREA_ERROR_MM2:
            consistent.append(fit)

    if not consistent:
        return None, "inconsistent"
    best = min(consistent, key=lambda fit: np.linalg.norm(fit.fun))
    singular_values = np.linalg.svd(best.jac, compute_uv=False)
    if len(singular_values) < 2 or singular_values[-1] < _MIN_SENSITIVITY_MM2_PER_MM:
        return None, "unidentifiable"
    if any(np.max(np.abs(fit.x - best.x)) > _BOUND_AGREEMENT_MM for fit in consistent):
        return None, "unidentifiable"
    return tuple(float(value) * 1e-3 for value in best.x), "ok"
