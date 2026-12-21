"""Batched 3-D intersection of the tactile-point hull and a solid Blocker OBB.

In the box frame, integrate the flux of (clamp(x + hx, 0, 2*hx), 0, 0)
over the hand hull, restricting y and z to the box. Its divergence is 1
inside the box and 0 outside. This only needs the hand triangles: clipping
caps on the y/z planes have zero x flux. Integrating x instead, without
clipping, gives the entire hand volume. Both sums use outward-facing normals.
"""

from functools import lru_cache
from itertools import combinations

import torch
import warp as wp

# A triangle clipped by four y/z planes and one x plane gains at most five vertices.
_Polygon = wp.types.matrix(shape=(8, 3), dtype=wp.float64)


@wp.func
def _clip(poly: _Polygon, count: int, axis: int, bound: wp.float64, sign: int):
    """Keep sign*(coordinate - bound) >= 0. Emit vertices on the cut only once."""
    result = _Polygon()
    out = int(0)
    for idx in range(count):
        prev = (idx + count - 1) % count
        d0 = (poly[prev, axis] - bound) * wp.float64(sign)
        d1 = (poly[idx, axis] - bound) * wp.float64(sign)
        if d0*d1 < wp.float64(0.0):
            t = d0 / (d0 - d1)
            result[out] = poly[prev] + (poly[idx] - poly[prev])*t
            out += 1
        if d1 >= wp.float64(0.0):
            result[out] = poly[idx]
            out += 1
    return result, out


@wp.func
def _ramp_flux(poly: _Polygon, count: int, bound: wp.float64):
    """Six times the signed integral of max(x - bound, 0) over projected area."""
    part, size = _clip(poly, count, 0, bound, 1)
    flux = wp.float64(0.0)
    for j in range(2, size):
        a, b, c = part[0], part[j-1], part[j]
        flux += wp.cross(b-a, c-a)[0] * (a[0] + b[0] + c[0] - wp.float64(3.0)*bound)
    return flux


@wp.func
def _face_sign(points: wp.array2d(dtype=wp.vec3d), row: int, ids: wp.vec3i, normal: wp.vec3d):
    """Reject non-supporting triples. Resolve flat faces by a single triangle fan."""
    i, j, k = ids[0], ids[1], ids[2]
    a, b, c = points[row, i], points[row, j], points[row, k]
    side = int(0)
    tol = wp.length(normal) * wp.float64(1.e-12)
    for p in range(points.shape[1]):
        if p == i or p == j or p == k:
            continue
        v = points[row, p]
        d = wp.dot(normal, v - a)
        if wp.abs(d) <= tol:
            # A coplanar polygon is fanned from its lowest numbered point i.
            # Edge jk must span a full boundary segment opposite that pivot.
            if p < i:
                return 0
            edge = c - b
            turn = wp.dot(wp.cross(edge, v - b), normal)
            eps = tol * wp.length(edge)
            if turn < -eps:
                return 0
            if wp.abs(turn) <= eps:
                along = wp.dot(v - b, edge)
                end = wp.dot(edge, edge)
                if along < wp.float64(0.0) or along > end:
                    return 0
                if (along == wp.float64(0.0) and p < j) or (along == end and p < k):
                    return 0
        elif d > wp.float64(0.0):
            if side == 1:
                return 0
            side = -1
        else:
            if side == -1:
                return 0
            side = 1
    return side


@wp.kernel(enable_backward=False)
def _volumes(points: wp.array2d(dtype=wp.vec3d), half: wp.array(dtype=wp.vec3d),
             triples: wp.array(dtype=wp.vec3i), sums: wp.array2d(dtype=wp.vec2d)):
    row, face = wp.tid()
    ids = triples[face]
    a, b, c = points[row, ids[0]], points[row, ids[1]], points[row, ids[2]]
    normal = wp.cross(b-a, c-a)
    if normal[0] == wp.float64(0.0):
        return
    sign = _face_sign(points, row, ids, normal)
    if sign == 0:
        return

    # Subtract a common origin to keep the full-volume sum well conditioned.
    full = normal[0] * (a[0] + b[0] + c[0] - wp.float64(3.0)*points[row, 0][0])
    h = half[row]
    poly = _Polygon()
    poly[0] = a
    poly[1] = b
    poly[2] = c
    count = int(3)
    for axis in range(1, 3):
        poly, count = _clip(poly, count, axis, -h[axis], 1)
        poly, count = _clip(poly, count, axis, h[axis], -1)
    common = _ramp_flux(poly, count, -h[0]) - _ramp_flux(poly, count, h[0])
    sums[row, face] = wp.vec2d(full, common) * wp.float64(sign)


@lru_cache(maxsize=8)
def _triples(device):
    return torch.tensor(list(combinations(range(17), 3)), device=device, dtype=torch.int32)


def hand_occupancy(local_points: torch.Tensor, half_extent: torch.Tensor) -> torch.Tensor:
    """Return [N] volume fractions. One device thread per candidate hull triangle."""
    if local_points.shape[0] == 0:
        return local_points.new_empty(0)
    wp.init()
    device = local_points.device
    triples = _triples(device)
    points = local_points.double().contiguous()
    half = half_extent.double().contiguous()
    # Write each face separately for a deterministic reduction without atomics.
    terms = points.new_zeros((len(points), len(triples), 2))
    stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if points.is_cuda else None
    wp.launch(_volumes, dim=terms.shape[:2],
              inputs=[wp.from_torch(points, dtype=wp.vec3d), wp.from_torch(half, dtype=wp.vec3d),
                      wp.from_torch(triples, dtype=wp.vec3i), wp.from_torch(terms, dtype=wp.vec2d)],
              device=str(device), stream=stream)
    full, common = terms.sum(1).unbind(-1)
    # Both terms are six times a volume in m³. Flat/invalid hulls give no reward.
    valid = (full > 6.e-12) & torch.isfinite(full) & torch.isfinite(common)
    return torch.where(valid, common / full.clamp_min(6.e-12), 0.).clamp_(0., 1.).to(local_points.dtype)
