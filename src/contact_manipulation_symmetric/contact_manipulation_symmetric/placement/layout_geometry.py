"""Conservative planar separation proofs for constructive shelf layouts."""

import math

import numpy as np
from numba import njit


_NUMERIC_MARGIN = 1.0e-10


def inscribed_radius(blocker_polygon, center):
    """Radius of a disk around ``center`` contained in every rotated footprint.

    The convex polygon may have either winding. A center on or outside its
    boundary cannot provide a positive disk certificate.
    """
    vertices = np.asarray(blocker_polygon, dtype=np.float64) - center
    following = np.roll(vertices, -1, axis=0)
    lengths = np.linalg.norm(following - vertices, axis=1)
    cross = vertices[:, 0] * following[:, 1] - vertices[:, 1] * following[:, 0]
    if np.count_nonzero(lengths > 0.0) < 3:
        return 0.0
    used = lengths > 0.0
    orientation = np.sign(cross.sum())
    return max(0.0, float(np.min(orientation * cross[used] / lengths[used])))


def _dilated_cut_interval(polygon, cut_y, radius):
    """Intersect a convex polygon dilated by a disk with a horizontal line."""
    vertices = np.asarray(polygon, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError("A cut requires polygon vertices with shape (N, 2).")
    return _dilated_cut_extrema(vertices, cut_y, radius, radius**2)


@njit(cache=True)
def _dilated_cut_extrema(vertices, cut_y, radius, radius_squared):
    # Keep the original operation order at tangent cuts. Each vertex supplies
    # one disk and each nonzero edge supplies its two parallel offset segments.
    low, high = math.inf, -math.inf
    for i in range(len(vertices)):
        j = i + 1 if i + 1 < len(vertices) else 0
        x0, y0 = vertices[i, 0], vertices[i, 1]
        x1, y1 = vertices[j, 0], vertices[j, 1]
        delta = y0 - cut_y
        if abs(delta) <= radius:
            half = math.sqrt(max(0., radius_squared - delta * delta))
            low = min(low, x0 - half)
            high = max(high, x0 + half)

        dx, dy = x1 - x0, y1 - y0
        length = math.sqrt(dx * dx + dy * dy)
        if length == 0.:
            continue
        scale = radius / length
        nx, ny = -dy * scale, dx * scale
        for sign in (1., -1.):
            ay, by = y0 + sign * ny, y1 + sign * ny
            if min(ay, by) <= cut_y <= max(ay, by):
                ax, bx = x0 + sign * nx, x1 + sign * nx
                if ay == by:
                    low = min(low, ax, bx)
                    high = max(high, ax, bx)
                else:
                    weight = (cut_y - ay) / (by - ay)
                    x = ax + weight * (bx - ax)
                    low = min(low, x)
                    high = max(high, x)
    if low <= high:
        return low, high
    return None


def lateral_cut_blocked(shelf, cut_y, radius, other_polygons, *, x_upper=None, gap=0.0):
    """Prove that no supported blocker-center position can cross ``cut_y``.

    ``shelf`` is (xmin, xmax, ymin, ymax). The disk must be inside the actual
    Blocker at every yaw. Its center has a superset of the feasible positions
    of the real footprint, so complete coverage along a cut rules out all
    planar paths across that cut. An uncovered cut is inconclusive. ``x_upper``
    optionally restricts center X to prove that a forward excursion is required.
    """
    if not math.isfinite(radius) or radius <= _NUMERIC_MARGIN:
        return False
    if not math.isfinite(gap) or gap < 0.0:
        raise ValueError("The requested clearance gap must be finite and nonnegative.")
    xmin, xmax, ymin, ymax = shelf
    radius -= _NUMERIC_MARGIN  # Keep the computed obstacle coverage a lower bound.
    if cut_y < ymin + radius or cut_y > ymax - radius:
        return True
    start = xmin + radius
    end = xmax - radius
    if x_upper is not None:
        end = min(end, x_upper)
    if end < start:
        return True
    covered = []
    for polygon in other_polygons:
        interval = _dilated_cut_interval(polygon, cut_y, radius + gap)
        if interval is not None and interval[1] >= start and interval[0] <= end:
            covered.append(interval)
    for low, high in sorted(covered):
        if low > start:
            return False
        start = max(start, high)
        if start >= end:
            return True
    return False
