"""Independent CPU reference for Blocker projections, without Isaac Lab imports.

Run directly to save the deterministic synthetic benchmark. Corners use metres
and bounds are xmin, xmax, ymin, ymax. Reference areas are in square metres.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


DEFAULT_OUTPUT = (Path(__file__).resolve().parents[3] /
                  "outputs/contact_manipulation_symmetric/hull_validation/synthetic.npz")
# Rounded extents in mm from layout_curriculum/layout_assets.json. Bundle the
# dimensions so this experiment can run on a machine without the scene cache.
SIZES = np.array([
    [73.096401, 73.941902, 176.946752], [80.000008, 79.999998, 100.000013],
    [72.476526, 72.476561, 83.370860], [92.499540, 136.507642, 92.400099],
    [89.999998, 119.859245, 100.000013], [67.946422, 66.646637, 119.130705],
    [164.036006, 71.799997, 213.437009], [92.677332, 45.134138, 176.253458],
    [67.659379, 67.714258, 101.854999], [96.024158, 58.248938, 191.300998],
]) * 1e-3
SIGNS = np.array(list(product((-1., 1.), repeat=3)))
GROUPS = ("upright", "near_upright", "sub_ulp", "tilted", "permuted",
          "disjoint", "boundary", "threshold")


def _hulls(corners):
    """SciPy/Qhull in float64. Pad with the final point for zero-length edges."""
    polygons = np.zeros((len(corners), 8, 2), dtype=np.float64)
    areas = np.empty(len(corners), dtype=np.float64)
    for i, xy in enumerate(corners[:, :, :2]):
        try:
            hull = ConvexHull(xy)
        except QhullError:
            if np.linalg.matrix_rank(xy - xy[0]) == 2:
                raise
            areas[i] = 0.
            continue
        n = len(hull.vertices)
        polygons[i, :n] = xy[hull.vertices]
        polygons[i, n:] = polygons[i, n-1]
        areas[i] = hull.volume
    return polygons, areas


def _integrate(polygons, bounds):
    """Integrate the rectangle indicator over each CCW polygon by Green's theorem.

    Each edge contributes the integral of clamp(x-xmin, 0, width) dy inside
    the specified Y strip. This avoids using the training code's polygon clipper.
    """
    xmin, xmax, ymin, ymax = bounds.T[:, :, None]
    width = xmax - xmin
    x, y = polygons.transpose(2, 0, 1)
    dx, dy = (np.roll(v, -1, axis=1) - v for v in (x, y))
    slope = np.divide(dx, dy, out=np.zeros_like(dx), where=dy != 0.)
    y0, y1 = np.clip(y, ymin, ymax), np.clip(y + dy, ymin, ymax)
    x0 = (x - xmin) + (y0 - y) * slope
    x1 = (x - xmin) + (y1 - y) * slope
    left = np.minimum(x0, x1)
    right = np.maximum(x0, x1)
    lo, hi = np.clip(left, 0., width), np.clip(right, 0., width)
    # Integrate a linear ramp inside [0, width] and its plateau to the right.
    integral = (hi - lo) * (hi + lo) * .5 + width * np.maximum(right - np.maximum(width, left), 0.)
    mean = np.divide(integral, right - left, out=lo.copy(), where=right > left)
    result = np.sum(mean * (y1 - y0), axis=1)
    # Guarantee exact zero for exterior and tangent geometries.
    outside = ((x.max(1) <= xmin[:, 0]) | (x.min(1) >= xmax[:, 0]) |
               (y.max(1) <= ymin[:, 0]) | (y.min(1) >= ymax[:, 0]))
    return np.where(outside, 0., np.maximum(result, 0.))


def oracle(corners, region):
    """Return full areas and overlaps from the same quantized inputs as production."""
    corners = np.asarray(corners, dtype=np.float64)
    region = np.asarray(region, dtype=np.float64)
    if corners.shape != (len(corners), 8, 3) or region.shape != (len(corners), 4):
        raise ValueError("Expected corners [N,8,3] and region [N,4].")
    if (not np.isfinite(corners).all() or not np.isfinite(region).all() or
            (region[:, 1::2] < region[:, ::2]).any()):
        raise ValueError("Inputs must be finite and bounds must be ordered.")
    areas = np.empty(len(corners))
    overlaps = np.empty_like(areas)
    for i in range(0, len(corners), 8192):
        rows = slice(i, i + 8192)
        polygons, areas[rows] = _hulls(corners[rows])
        overlaps[rows] = _integrate(polygons, region[rows])
    return areas, overlaps


def _threshold_regions(corners):
    """Place a shelf-width cut on either side of the 10 mm² success threshold."""
    polygons, _ = _hulls(corners.astype(np.float64))
    n = len(corners)
    low = polygons[:, :, 1].min(1)
    high = polygons[:, :, 1].max(1)
    bounds = np.column_stack((polygons[:, :, 0].min(1) - .01,
                              polygons[:, :, 0].max(1) + .01, low, high + .01))
    targets = np.where(np.arange(n) % 2 == 0, 9.98, 10.02) * 1e-6
    for _ in range(28):
        mid = (high + low) * .5
        bounds[:, 2] = mid
        too_large = _integrate(polygons, bounds) > targets
        low = np.where(too_large, mid, low)
        high = np.where(too_large, high, mid)
    return bounds


def generate(n_per_group=16384, seed=20261212):
    """Return corners, region, group. Groups are stress cases, not a rollout distribution."""
    rng = np.random.default_rng(seed)
    n = n_per_group
    groups = np.repeat(GROUPS, n)
    corners = np.empty((len(groups), 8, 3), dtype=np.float32)
    region = np.empty((len(groups), 4), dtype=np.float32)
    for i, group in enumerate(GROUPS):
        rows = slice(i*n, (i+1)*n)
        sizes = SIZES[rng.integers(6 if group == "near_upright" else 0, len(SIZES), n)]
        angles = np.zeros((n, 3))
        angles[:, 2] = rng.uniform(-np.pi, np.pi, n)
        if group == "near_upright":
            # Sub-microradian tilt at the scale of the YCB upright correction.
            angles[:, :2] = rng.uniform(-2e-7, 2e-7, (n, 2))
        elif group == "sub_ulp":
            angles[:, :2] = rng.choice([-1, 1], (n, 2)) * 10.**rng.uniform(-12., -7., (n, 2))
        elif group in ("tilted", "permuted"):
            angles[:, :2] = rng.uniform(-np.pi, np.pi, (n, 2))
        elif group != "upright":
            angles[:, :2] = rng.uniform(-.6, .6, (n, 2))
            angles[::3, :2] = rng.uniform(-2e-7, 2e-7, ((n+2)//3, 2))
        local = .5 * sizes[:, None] * SIGNS
        vertices = local @ Rotation.from_euler("xyz", angles).as_matrix().transpose(0, 2, 1)
        lo, hi = vertices.min(1), vertices.max(1)
        centers = np.column_stack((rng.uniform(-.90 - lo[:, 0], -.50 - hi[:, 0]),
                                   rng.uniform(-.455 - lo[:, 1], .455 - hi[:, 1]),
                                   1.051 - lo[:, 2]))
        xyz = (vertices + centers[:, None]).astype(np.float32)
        if group == "permuted":
            xyz = xyz[np.arange(n)[:, None], rng.random((n, 8)).argsort(1)]
        corners[rows] = xyz
        access_y = centers[:, 1] + rng.uniform(-.14, .14, n)
        bounds = np.column_stack((np.full(n, -.90), np.full(n, -.50),
                                  access_y - .111, access_y + .111))
        if group in ("disjoint", "boundary"):
            ymax = xyz[:, :, 1].max(1)
            if group == "disjoint":
                bounds[:, 2] = ymax + rng.uniform(.001, .05, n)
            else:
                # Tangent, one float32 ulp outside/inside, and a deeper side crossing.
                bounds[:, 2] = ymax
                bounds[1::4, 2] = np.nextafter(ymax[1::4], np.float32(np.inf))
                bounds[2::4, 2] = np.nextafter(ymax[2::4], np.float32(-np.inf))
                bounds[3::4, 2] = ymax[3::4] - rng.uniform(.0001, .03, n//4)
            bounds[:, 3] = bounds[:, 2] + .222
        elif group == "threshold":
            bounds = _threshold_regions(xyz)
        elif group in ("tilted", "permuted"):
            # Also clip in X so two-edge and corner intersections are exercised.
            bounds[:, 0] = centers[:, 0] + rng.uniform(-.08, .02, n)
        region[rows] = bounds
    return corners, region, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    corners, region, group = generate()
    areas, overlaps = oracle(corners, region)
    assert np.all(areas > 0.) and np.all(overlaps <= areas + 1e-13)
    assert np.all(overlaps[group == "disjoint"] == 0.)
    near = overlaps[group == "threshold"] * 1e6
    assert np.all(near[::2] < 10.) and np.all(near[1::2] > 10.)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, corners=corners, region=region, group=group, areas=areas, overlaps=overlaps)
    print(f"Saved {len(group)} cases to {args.output}")
