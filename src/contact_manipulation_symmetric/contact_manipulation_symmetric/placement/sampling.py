"""Pure CPU geometry and the sequential sampler shared by reset and worker processes."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass, field
import math
import random
from typing import TYPE_CHECKING

from numba import njit
import numpy as np

from ..config.object_pool import MAX_ACTIVE_OBJECTS, MIN_ACTIVE_ASSET_TYPES, MIN_ACTIVE_OBJECTS
from .rules import background_object_count

if TYPE_CHECKING:
    import torch

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Region = tuple[float, float, float, float]
_EPS = 1.0e-9
_SEQUENTIAL_EPS = 1e-9
_DEFAULT_MAX_OBJECTS = 10


@dataclass(frozen=True)
class ObjectGeometry:
    name: str
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    asset_name: str | None = None
    support_vertices: tuple[tuple[float, float, float], ...] = field(default=(), compare=False, repr=False)
    support_error: float = field(default=0.0, compare=False)
    collision_footprint_vertices: tuple[Point, ...] = field(default=(), compare=False, repr=False)
    visual_footprint_vertices: tuple[Point, ...] = field(default=(), compare=False, repr=False)


@dataclass
class SpawnRules:
    x_range: tuple[float, float] = (-0.89, -0.51)
    y_range: tuple[float, float] = (-0.455, 0.455)
    shelf_top: float = 1.05
    # Initial vertical clearance only; the physical support plane stays shelf_top.
    spawn_height_offset: float = 0.0
    ceiling: float = 1.35
    min_objects: int = _DEFAULT_MAX_OBJECTS
    max_objects: int = _DEFAULT_MAX_OBJECTS
    min_asset_types: int = MIN_ACTIVE_ASSET_TYPES
    max_asset_types: int = 10
    all_asset_types: bool = False
    generation_mode: str = "constructive"
    parameter_cache_directory: str = ""
    edge_margin: float = 0.015
    gap: float = 0.003
    max_neighbor_gap: float = 0.010
    hand_width: float = 0.10
    approach_margin: float = 0.01
    min_blocked_ratio: float = 0.30
    min_x_coverage: float = 0.55
    min_y_coverage: float = 0.65
    neighbor_distance: float = 0.04
    min_neighbor_fraction: float = 0.75
    min_shelf_occupancy: float = 0.0
    region_grid: tuple[int, int] = (2, 3)
    min_region_occupancy: float = 0.0
    reserve_blocker_front: bool = True
    max_attempts: int = 300


def object_spawn_height(rules, geometry):
    """Place the support surface above the shelf by the requested clearance."""
    offset = float(_sequential_attr(rules, "spawn_height_offset", 0.0))
    if not math.isfinite(offset) or offset < 0.0:
        raise ValueError("spawn_height_offset must be finite and nonnegative.")
    lower_z = float(_sequential_attr(geometry, "lower")[2])
    asset = _sequential_attr(geometry, "asset_name") or _sequential_attr(geometry, "name")
    if asset == "ycb_006_mustard_bottle":
        # The upright collider extends below the USD mesh used for lower[2].
        # Measured from PhysX hull 21 in docs/independent_resets_20261215/mustard/pieces.csv.
        lower_z -= 0.0017080402
    return float(_sequential_attr(rules, "shelf_top")) + offset - lower_z


@dataclass(frozen=True)
class PlanarPose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class PlanarMotion:
    """One supported SE(2) motion; ``pivot`` specifies an exact fixed-pivot arc.

    Without a pivot the bounding center interpolates linearly while yaw changes.
    A pivot rotates the entire footprint about that world XY point instead.
    """

    start: PlanarPose
    end: PlanarPose
    pivot: Point | None = None


@dataclass(frozen=True)
class SceneSample:
    active_ids: tuple[int, ...]
    target_id: int
    blocker_id: int
    positions: Mapping[int, tuple[float, float, float]]
    yaws: Mapping[int, float]
    access_region: Region
    clearance_witness: Point
    clearance_path: tuple[PlanarMotion, ...] = ()
    clearance_kind: str = "translation"
    # Keep the packer's coordinates on device for IK and physics. CPU mappings
    # remain available for independent validation/debugging and role metadata.
    planar_poses: torch.Tensor | None = field(default=None, repr=False, compare=False)
    planar_ids: tuple[int, ...] = field(default=(), repr=False, compare=False)
    neighbor_pairs: tuple[tuple[int, int], ...] = ()
    reserved_regions: tuple[Region, ...] = ()
    camera_pose: tuple[float, ...] | None = None
    # A fixed finite construction domain, not new random scene proposals. The
    # sensor evaluates every layout/view pair once before choosing parameters.
    visibility_variants: tuple["SceneSample", ...] = field(default=(), repr=False, compare=False)
    # Offline parameter-domain provenance; this is not a live visibility
    # measurement and must never be inserted into the policy observation.
    parameter_certificate: Mapping | None = field(default=None, repr=False, compare=False)


def footprint_polygon(geometry: ObjectGeometry, center_xy: Point, yaw: float) -> Polygon:
    """Rotate the conservative upright footprint about its own bounding center."""
    hx = 0.5 * (geometry.upper[0] - geometry.lower[0])
    hy = 0.5 * (geometry.upper[1] - geometry.lower[1])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return tuple(
        (center_xy[0] + cosine * x - sine * y, center_xy[1] + sine * x + cosine * y)
        for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
    )


def polygons_separated(first: Polygon, second: Polygon, gap: float = 0.0) -> bool:
    """SAT separation with at least ``gap`` on one normalized edge axis.

    Requiring a gap on an edge axis is conservative for diagonal corner gaps.
    Boundary touching counts as separated when gap is zero.
    """
    for polygon in (first, second):
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length <= _EPS:
                continue
            axis = (-dy / length, dx / length)
            projection_a = [p[0] * axis[0] + p[1] * axis[1] for p in first]
            projection_b = [p[0] * axis[0] + p[1] * axis[1] for p in second]
            if max(projection_a) + gap <= min(projection_b) + _EPS:
                return True
            if max(projection_b) + gap <= min(projection_a) + _EPS:
                return True
    return False


def _cross(first: Point, second: Point) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _convex_hull(points: Sequence[Point]) -> Polygon:
    unique = sorted(set(points))

    def turn(origin: Point, first: Point, second: Point) -> float:
        return _cross((first[0] - origin[0], first[1] - origin[1]), (second[0] - origin[0], second[1] - origin[1]))

    lower: list[Point] = []
    upper: list[Point] = []
    for point in unique:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= _EPS:
            lower.pop()
        lower.append(point)
    for point in reversed(unique):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= _EPS:
            upper.pop()
        upper.append(point)
    return tuple(lower[:-1] + upper[:-1])


@njit(cache=True)
def _hull_vertices(points):
    """The same monotone chain/EPS as _convex_hull, without Python containers."""
    ordered = points.copy()
    for i in range(1, len(ordered)):
        x, y = ordered[i]
        j = i - 1
        while j >= 0 and (ordered[j, 0] > x or (ordered[j, 0] == x and ordered[j, 1] > y)):
            ordered[j + 1] = ordered[j]
            j -= 1
        ordered[j + 1, 0], ordered[j + 1, 1] = x, y
    count = 0
    for i in range(len(ordered)):
        if count == 0 or ordered[i, 0] != ordered[count - 1, 0] or ordered[i, 1] != ordered[count - 1, 1]:
            ordered[count] = ordered[i]
            count += 1
    hull = np.empty((2 * count, 2))
    written = 0
    for reverse in range(2):
        begin = written
        for i in range(count):
            point = ordered[i if reverse == 0 else count - 1 - i]
            while written - begin >= 2:
                a, b = hull[written - 2], hull[written - 1]
                turn = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
                if turn > _EPS:
                    break
                written -= 1
            hull[written] = point
            written += 1
        written -= 1
    return hull[:written]


@njit(cache=True)
def _rotation_envelopes(footprints, padding):
    """Compile the expensive two hulls per rotation interval together."""
    # Keep room for all 8 endpoint corners expanded by 4 offsets. Near-collinear
    # EPS decisions can retain more vertices than the ideal Minkowski bound.
    vertices = np.zeros((len(footprints) - 1, 32, 2))
    counts = np.zeros(len(vertices), dtype=np.int64)
    offsets = ((-padding, -padding), (padding, -padding), (padding, padding), (-padding, padding))
    for i in range(len(vertices)):
        hull = _hull_vertices(np.concatenate((footprints[i], footprints[i + 1])))
        expanded = np.empty((len(hull) * 4, 2))
        for j in range(len(hull)):
            for k in range(4):
                expanded[j * 4 + k, 0] = hull[j, 0] + offsets[k][0]
                expanded[j * 4 + k, 1] = hull[j, 1] + offsets[k][1]
        envelope = _hull_vertices(expanded)
        counts[i] = len(envelope)
        vertices[i, :len(envelope)] = envelope
    return vertices, counts


@njit(cache=True)
def _motion_envelopes(hx, hy, start, end, pivot, has_pivot):
    """Generate a selected motion's complete sweep without Python corner objects."""
    delta = end[2] - start[2]
    divisions = max(1, math.ceil(abs(delta) / math.radians(5.0))) if abs(delta) > _EPS else 1
    footprints = np.empty((divisions + 1, 4, 2))
    signs = ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))
    for step in range(divisions + 1):
        fraction = step / divisions
        x, y, yaw = start
        if step:
            yaw += fraction * delta
            if has_pivot and abs(delta) > _EPS:
                c, s = math.cos(fraction * delta), math.sin(fraction * delta)
                dx, dy = start[0] - pivot[0], start[1] - pivot[1]
                x, y = pivot[0] + c*dx - s*dy, pivot[1] + s*dx + c*dy
            else:
                x += fraction * (end[0] - start[0])
                y += fraction * (end[1] - start[1])
        # Translation follows the scalar endpoint semantics, including tiny yaw.
        if abs(delta) <= _EPS and step:
            x, y, yaw = end
        c, s = math.cos(yaw), math.sin(yaw)
        for k in range(4):
            dx, dy = hx * signs[k][0], hy * signs[k][1]
            footprints[step, k, 0] = x + c*dx - s*dy
            footprints[step, k, 1] = y + s*dx + c*dy
    if abs(delta) <= _EPS:
        hull = _hull_vertices(footprints.reshape(8, 2))
        vertices = np.zeros((1, 32, 2))
        vertices[0, :len(hull)] = hull
        return vertices, np.array([len(hull)], dtype=np.int64)
    ox, oy = (pivot[0], pivot[1]) if has_pivot else (start[0], start[1])
    radius = 0.
    for k in range(4):
        radius = max(radius, math.hypot(footprints[0, k, 0] - ox, footprints[0, k, 1] - oy))
    return _rotation_envelopes(footprints, radius * (1. - math.cos(abs(delta) / (2 * divisions))))


@dataclass
class _SweepPolygons:
    vertices: np.ndarray           # interval, padded vertex, XY; host preparation only
    counts: np.ndarray             # interval; no per-polygon tuple conversion

    def __len__(self):
        return len(self.counts)


def _supported(polygon: Polygon, rules: SpawnRules) -> bool:
    return all(
        rules.x_range[0] + rules.edge_margin - _EPS <= x <= rules.x_range[1] - rules.edge_margin + _EPS
        and rules.y_range[0] + rules.edge_margin - _EPS <= y <= rules.y_range[1] - rules.edge_margin + _EPS
        for x, y in polygon
    )


def _asset_type(geometry: ObjectGeometry) -> str:
    return geometry.asset_name or geometry.name


def _pose_polygon(geometry: ObjectGeometry, pose: PlanarPose) -> Polygon:
    return footprint_polygon(geometry, (pose.x, pose.y), pose.yaw)


def _motion_pose(motion: PlanarMotion, fraction: float) -> PlanarPose:
    delta = motion.end.yaw - motion.start.yaw
    yaw = motion.start.yaw + fraction * delta
    if motion.pivot is None:
        return PlanarPose(motion.start.x + fraction * (motion.end.x - motion.start.x),
                          motion.start.y + fraction * (motion.end.y - motion.start.y), yaw)
    px, py = motion.pivot
    dx, dy = motion.start.x - px, motion.start.y - py
    cosine, sine = math.cos(fraction * delta), math.sin(fraction * delta)
    return PlanarPose(px + cosine * dx - sine * dy, py + sine * dx + cosine * dy, yaw)


def motion_sweeps(geometry: ObjectGeometry, motion: PlanarMotion) -> tuple[Polygon, ...]:
    """Enclose every footprint during a motion, including rotation between poses.

    Each rotation interval is <= 5 degrees. Its endpoint convex hull is expanded
    by R*(1-cos(angle/2)), the maximum corner-arc departure from its chord. The
    square expansion contains that circular error bound. Fixed-pivot R measures
    corners from the pivot; ordinary SE(2) R measures corners from the center.
    Thus checking only clear endpoints cannot conceal a mid-rotation collision.
    """
    delta = motion.end.yaw - motion.start.yaw
    start_polygon = _pose_polygon(geometry, motion.start)
    if abs(delta) <= _EPS:
        return (_convex_hull(start_polygon + _pose_polygon(geometry, motion.end)),)
    origin = motion.pivot or (motion.start.x, motion.start.y)
    radius = max(math.hypot(x - origin[0], y - origin[1]) for x, y in start_polygon)
    divisions = max(1, math.ceil(abs(delta) / math.radians(5.0)))
    padding = radius * (1.0 - math.cos(abs(delta) / (2 * divisions)))
    footprints = np.asarray([start_polygon, *(_pose_polygon(geometry, _motion_pose(motion, step / divisions))
                                              for step in range(1, divisions + 1))])
    vertices, counts = _rotation_envelopes(footprints, padding)
    return tuple(tuple(map(tuple, polygon[:count].tolist())) for polygon, count in zip(vertices, counts))


def _path_sweeps(geometry: ObjectGeometry, path: Sequence[PlanarMotion], *, packed=False):
    if packed:
        half = ((geometry.upper[0] - geometry.lower[0]) * .5, (geometry.upper[1] - geometry.lower[1]) * .5)
        arrays = [_motion_envelopes(*half, (m.start.x, m.start.y, m.start.yaw),
                  (m.end.x, m.end.y, m.end.yaw), m.pivot or (0., 0.), m.pivot is not None) for m in path]
        return _SweepPolygons(np.concatenate([a[0] for a in arrays]), np.concatenate([a[1] for a in arrays]))
    return tuple(polygon for motion in path for polygon in motion_sweeps(geometry, motion))


def _path_supported_clear(geometry: ObjectGeometry, path: Sequence[PlanarMotion], obstacles: Sequence[Polygon],
                          rules: SpawnRules, *, return_sweeps=False):
    # Endpoint rejection is necessary (never sufficient) for a clear sweep.
    # It avoids constructing dozens of convex rotation envelopes for the many
    # candidate pivots that plainly end outside the shelf or inside Target.
    for motion in path:
        polygon = _pose_polygon(geometry, motion.end)
        if not _supported(polygon, rules) or any(
            not polygons_separated(polygon, obstacle, rules.gap) for obstacle in obstacles
        ):
            return None if return_sweeps else False
    sweeps = _path_sweeps(geometry, path)
    clear = all(_supported(polygon, rules) and all(polygons_separated(polygon, obstacle, rules.gap)
                                                  for obstacle in obstacles) for polygon in sweeps)
    return (sweeps if clear else None) if return_sweeps else clear


def _check_inputs(geometries: Sequence[ObjectGeometry], rules: SpawnRules) -> None:
    values = (*rules.x_range, *rules.y_range, rules.shelf_top, rules.ceiling, rules.edge_margin,
              rules.gap, rules.hand_width, rules.approach_margin, rules.min_blocked_ratio,
              rules.min_x_coverage, rules.min_y_coverage, rules.neighbor_distance, rules.min_neighbor_fraction,
              rules.min_shelf_occupancy, rules.min_region_occupancy)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Spawn rules must have finite dimensions and thresholds.")
    if not 2 <= rules.min_objects <= rules.max_objects <= len(geometries):
        raise ValueError("Active object limits must satisfy 2 <= min <= max <= catalog size.")
    if not 2 <= rules.min_asset_types <= rules.max_asset_types <= len({_asset_type(geometry) for geometry in geometries}):
        raise ValueError("Asset type limits must satisfy 2 <= min <= max <= catalog type count.")
    if len(rules.region_grid) != 2 or any(not isinstance(value, int) or value < 1 for value in rules.region_grid):
        raise ValueError("Region grid must contain two positive integer cell counts.")
    if not isinstance(rules.reserve_blocker_front, bool):
        raise ValueError("reserve_blocker_front must be boolean.")
    if rules.max_attempts < 1 or not 0.0 < rules.min_blocked_ratio <= 1.0:
        raise ValueError("max_attempts must be positive and min_blocked_ratio must be in (0, 1].")
    if any(not 0.0 <= value <= 1.0 for value in
           (rules.min_x_coverage, rules.min_y_coverage, rules.min_neighbor_fraction,
            rules.min_shelf_occupancy, rules.min_region_occupancy)):
        raise ValueError("Coverage and neighbor fraction thresholds must be in [0, 1].")
    if min(rules.edge_margin, rules.gap, rules.approach_margin, rules.neighbor_distance) < 0 or rules.hand_width <= 0:
        raise ValueError("Margins, neighbor distance and gap must be nonnegative; hand_width must be positive.")
    if rules.x_range[1] - rules.x_range[0] <= 2.0 * rules.edge_margin:
        raise ValueError("Shelf X range has no usable support area.")
    if rules.y_range[1] - rules.y_range[0] <= 2.0 * rules.edge_margin:
        raise ValueError("Shelf Y range has no usable support area.")
    if rules.ceiling <= rules.shelf_top:
        raise ValueError("Ceiling must be above shelf support.")
    if len({geometry.name for geometry in geometries}) != len(geometries):
        raise ValueError("Catalog geometry names must be unique.")
    for geometry in geometries:
        if not all(math.isfinite(value) for value in (*geometry.lower, *geometry.upper)):
            raise ValueError(f"Nonfinite bounds for {geometry.name}.")
        if any(high <= low for low, high in zip(geometry.lower, geometry.upper)):
            raise ValueError(f"Bounds must have positive extent for {geometry.name}.")


def _sequential_patches(sample, rules, include_front_corridors):
    """Validate the reserved rectangles before transferring any tensors."""
    regions = tuple(sample.reserved_regions)
    if not regions or any(len(r) != 4 or not all(math.isfinite(v) for v in r)
                          or r[1] <= r[0] or r[3] <= r[2] for r in regions):
        raise ValueError('Sequential scenes require nonempty valid relocation patches.')
    if include_front_corridors:
        certificate = sample.parameter_certificate
        state = certificate.get('sequential_state') if isinstance(certificate, Mapping) else None
        corridors = state.get('pocket_front_corridors') if isinstance(state, Mapping) else None
        if not isinstance(corridors, (tuple, list)) or len(corridors) != len(regions):
            raise ValueError('Sequential relocation requires its reserved front-corridor metadata.')
        for pocket, corridor in zip(regions, corridors):
            if (len(corridor) != 4 or not all(math.isfinite(v) for v in corridor)
                    or corridor[1] <= corridor[0] or corridor[3] <= corridor[2]
                    or not all(math.isclose(actual, expected, rel_tol=0., abs_tol=1.e-9)
                        for actual, expected in zip(corridor,
                            (pocket[1], rules.x_range[1], pocket[2], pocket[3])))):
                raise ValueError('Relocation corridors must match the actual reserved pocket-to-front strips.')
        regions += tuple(tuple(corridor) for corridor in corridors)
    return regions


def _sequential_attr(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _sequential_rect(points):
    a = np.asarray(points, dtype=np.float64)
    return (float(a[:, 0].min()), float(a[:, 0].max()), float(a[:, 1].min()), float(a[:, 1].max()))


def _sequential_rot(points, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(points, dtype=np.float64) @ np.array(((c, s), (-s, c)))


def _sequential_corners(rect):
    x0, x1, y0, y1 = rect
    return np.array(((x0,y0),(x1,y0),(x1,y1),(x0,y1)), dtype=np.float64)


def _sequential_translate(rect, x, y):
    return (rect[0]+x, rect[1]+x, rect[2]+y, rect[3]+y)


def _sequential_inflate(rect, gap):
    return (rect[0]-gap,rect[1]+gap,rect[2]-gap,rect[3]+gap)


def _sequential_maxrects_cut_all(rectangles, obstacle, *, pruned=False):
    """Keep overlapping maximal empty rectangles, all individually obstacle-free.

    Overlap is intentional: a later object is subtracted from *every* free
    rectangle. This preserves a wide/tall placement domain across artificial
    partition boundaries without testing or rejecting any random object pose.
    """
    result = []
    unchanged = set()
    a0, a1, b0, b1 = obstacle
    for r in rectangles:
        x0,x1,y0,y1=r
        if a1<=x0 or a0>=x1 or b1<=y0 or b0>=y1:
            result.append(r)
            if pruned:
                unchanged.add(r)
            continue
        for q in ((x0,min(x1,a0),y0,y1),(max(x0,a1),x1,y0,y1),
                  (x0,x1,y0,min(y1,b0)),(x0,x1,max(y0,b1),y1)):
            if q[1]-q[0]>_SEQUENTIAL_EPS and q[3]-q[2]>_SEQUENTIAL_EPS:
                result.append(tuple(map(float,q)))
    # An unchanged maximal rectangle cannot become contained by cutting
    # a subset from a different rectangle. Preserve insertion order for RNG.
    unique = list(dict.fromkeys(result))
    kept = []
    eps = _SEQUENTIAL_EPS
    for r in unique:
        if r in unchanged:
            kept.append(r)
            continue
        x0, x1, y0, y1 = r
        for q in unique:
            if (r is not q and x0 >= q[0]-eps and x1 <= q[1]+eps
                    and y0 >= q[2]-eps and y1 <= q[3]+eps):
                break
        else:
            kept.append(r)
    return kept


def _sequential_fitting_yaw_intervals(width, depth, free_width, free_depth):
    """Continuous angles whose enclosing rectangle fits a free rectangle.

    In one quadrant the two extents are ``w*cos(t)+d*sin(t)`` and
    ``w*sin(t)+d*cos(t)``. Remove the analytically forbidden cosine intervals,
    then reflect the remaining intervals through all four quadrants. This is
    conservative for the actual footprint and uses no angular grid or search.
    """
    amplitude=math.hypot(width,depth)
    intervals=[(0.,math.pi/2)]
    for cosine,sine,limit in ((width,depth,free_width-2.e-9),
                              (depth,width,free_depth-2.e-9)):
        if limit<=0:
            return ()
        if limit>=amplitude:
            continue
        phase=math.atan2(sine,cosine)
        half_width=math.acos(max(-1.,min(1.,limit/amplitude)))
        lower,upper=phase-half_width,phase+half_width
        remaining=[]
        for start,end in intervals:
            if end<=lower or start>=upper:
                remaining.append((start,end))
            else:
                if start<lower:
                    remaining.append((start,min(end,lower)))
                if end>upper:
                    remaining.append((max(start,upper),end))
        intervals=remaining
    result=[]
    for start,end in intervals:
        # Positive-width intervals only; endpoints are inset for roundoff.
        if end-start<=4.e-12:
            continue
        for lo,hi in ((start,end),(math.pi-end,math.pi-start),
                      (math.pi+start,math.pi+end),(2*math.pi-end,2*math.pi-start)):
            result.append((lo+1.e-12,hi-1.e-12))
    return tuple(sorted(result))


class SequentialSceneGenerator:
    """Direct seeded layout shared by training resets and the rendering probe.

    Rays and robot IK remain native reset steps outside this CPU layout.
    The finite free-rectangle decomposition never redraws a whole scene.
    """
    def __init__(self, geometries, rules, seed=0, margin=.01, blocker_asset=None, *,
                 rng=None, target_id=None, blocker_id=None, capture_snapshots=True, geometry_cache=None):
        self.geometries=geometries; self.rules=rules; self.blocker_asset=blocker_asset
        self.rng=random.Random(seed) if rng is None else rng
        self.seed=None if seed is None else int(seed); self.margin=float(margin)
        self.capture_snapshots=bool(capture_snapshots)
        self.requested_target_id=target_id;self.requested_blocker_id=blocker_id
        for role_id in (target_id,blocker_id):
            if role_id is not None and not 0<=role_id<len(geometries):
                raise ValueError('Explicit sequential role ID is outside the object pool.')
        if not math.isfinite(self.margin) or self.margin<0:
            raise ValueError('Sequential Target width margin must be finite and nonnegative.')
        if blocker_id is not None:
            geometry=geometries[blocker_id]
            selected=_sequential_attr(geometry,'asset_name') or _sequential_attr(geometry,'name')
            if blocker_asset is not None and blocker_asset!=selected:
                raise ValueError('Explicit Blocker ID and asset name disagree.')
            self.blocker_asset=selected
        self.state=dict(seed=self.seed,active_ids=[],positions={},yaws={},clearance=None,
                        pockets=[],pocket_goals=[],pocket_front_corridors=[],blocker_front_corridor=None,target_id=None,blocker_id=None,
                        metadata=dict(catalog_used=False,layout_resampling=0,pose_rejection=0,
                                      target_width_margin_m=float(margin)))
        self.types=None; self.by_type=None
        if geometry_cache is not None:
            geometry_cache.bind(tuple(geometries), rules)
        self._shape_keys = geometry_cache.slot_keys if geometry_cache is not None else None
        self._local_footprints = geometry_cache.local_footprints if geometry_cache is not None else {}
        self._axis_shapes = geometry_cache.axis_shapes if geometry_cache is not None else {}
        self.shapes = {}

    def _shape(self, index, yaw):
        geo = self.geometries[index]
        key = self._shape_keys[index] if self._shape_keys is not None else index
        # Continuous orientations belong to this draw. Only the four fixed
        # guard directions can outlive it, each at most once per shape.
        shapes = self._axis_shapes if yaw in (0., math.pi/2, math.pi, -math.pi/2) else self.shapes
        cached = shapes.get((key, yaw))
        if cached is not None:
            return cached
        if key not in self._local_footprints:
            lo = np.asarray(_sequential_attr(geo, 'lower'), dtype=float)
            hi = np.asarray(_sequential_attr(geo, 'upper'), dtype=float)
            collision = _sequential_attr(geo, 'collision_footprint_vertices', ())
            visual = _sequential_attr(geo, 'visual_footprint_vertices', ())
            if not len(collision) or not len(visual):
                fallback = _sequential_corners((lo[0], hi[0], lo[1], hi[1]))
                if not len(collision):
                    collision = fallback
                if not len(visual):
                    visual = fallback
            midpoint = (lo[:2] + hi[:2]) * .5
            self._local_footprints[key] = (
                np.asarray(collision) - midpoint,
                np.asarray(visual) - midpoint,
                object_spawn_height(self.rules, geo),
            )
        collision, visual, z = self._local_footprints[key]
        collision = _sequential_rot(collision, yaw)
        visual = _sequential_rot(visual, yaw)
        c, v = _sequential_rect(collision), _sequential_rect(visual)
        outer = (min(c[0], v[0]), max(c[1], v[1]), min(c[2], v[2]), max(c[3], v[3]))
        shape = dict(collision=collision, visual=visual, bounds=outer, collision_bounds=c, visual_bounds=v, z=z)
        shapes[key, yaw] = shape
        return shape

    def _goal_shape(self,index,yaw):
        # Reward/success use the complete local OBB, including its empty
        # corners. Reserve its rotated envelope as well as actual geometry.
        shape=self._shape(index,yaw).copy()
        geo=self.geometries[index]
        half=(np.asarray(_sequential_attr(geo,'upper'),dtype=float)[:2]
              -np.asarray(_sequential_attr(geo,'lower'),dtype=float)[:2])*.5
        obb=_sequential_rot(_sequential_corners((-half[0],half[0],-half[1],half[1])),yaw)
        shape['goal_obb']=obb
        shape['bounds']=_sequential_rect(np.concatenate((shape['collision'],shape['visual'],obb)))
        return shape

    def _add(self,index,x,y,yaw):
        self.state['active_ids'].append(int(index))
        shape=self._shape(index,yaw)
        self.state['positions'][int(index)]=(float(x),float(y),shape['z'])
        self.state['yaws'][int(index)]=float(yaw)
        return shape

    def _world_rect(self,index):
        x,y,_=self.state['positions'][index]
        return _sequential_translate(self._shape(index,self.state['yaws'][index])['bounds'],x,y)

    def snapshot(self):
        return copy.deepcopy(self.state) if self.capture_snapshots else self.state

    def step1_target(self):
        self.by_type={}
        for i,g in enumerate(self.geometries):
            asset=_sequential_attr(g,'asset_name') or _sequential_attr(g,'name')
            self.by_type.setdefault(asset,[]).append(i)
        self.types=tuple(self.by_type)
        if self.requested_target_id is None:
            eligible=tuple(name for name in self.types if name!=self.blocker_asset)
            if not eligible:
                raise ValueError('Sequential Target requires an asset type different from the Blocker.')
            target_type=self.rng.choice(eligible)
            self.target=self.by_type[target_type][0]
        else:
            self.target=int(self.requested_target_id)
            geometry=self.geometries[self.target]
            target_type=_sequential_attr(geometry,'asset_name') or _sequential_attr(geometry,'name')
        if target_type==self.blocker_asset:
            raise ValueError('Sequential Target and Blocker must use different asset types.')
        self.target_type=target_type
        self.target_yaw=self.rng.uniform(-math.pi,math.pi)
        self.state['target_id']=self.target
        self.state['metadata'].update(target_asset=target_type,target_yaw=self.target_yaw,
                                      asset_types=list(self.types))
        return self.snapshot()

    def step2_place_target(self):
        edge=float(_sequential_attr(self.rules,'edge_margin',.015))
        x0,x1=_sequential_attr(self.rules,'x_range');y0,y1=_sequential_attr(self.rules,'y_range')
        self.shelf=(float(x0+edge),float(x1-edge),float(y0+edge),float(y1-edge))
        self.blocker_yaws={name:self.rng.uniform(-math.pi,math.pi)
                           for name in self.types if name!=self.target_type}
        candidates=(tuple(self.blocker_yaws) if self.blocker_asset is None else (self.blocker_asset,))
        if any(name not in self.blocker_yaws for name in candidates):
            raise ValueError('Explicit Blocker must be a known non-Target type.')
        t=self._shape(self.target,self.target_yaw);a,b,c,d=t['bounds']
        va,vb,vc,vd=t['visual_bounds']
        gap=float(_sequential_attr(self.rules,'gap',.003));start_gap=float(_sequential_attr(self.rules,'approach_margin',.01))
        self.target_domains={}
        self.destination_yaws={name:(self.rng.uniform(-math.pi,math.pi),self.rng.uniform(-math.pi,math.pi))
                               for name in candidates}
        self.arrival_shapes={name:{side:self._goal_shape(self.by_type[name][0],yaw)
                                  for side,yaw in zip((-1,1),self.destination_yaws[name])}
                             for name in candidates}
        for name in candidates:
            initial=self._shape(self.by_type[name][0],self.blocker_yaws[name])
            initial_depth=initial['bounds'][1]-initial['bounds'][0]
            initial_width=initial['bounds'][3]-initial['bounds'][2]
            for sides in ((-1,),(1,),(-1,1)):
                arrivals=[self.arrival_shapes[name][side] for side in sides]
                # This plan leaves a selected destination in front of the
                # initial Blocker whenever their Y strips overlap. The later
                # X sampler uses this entire continuous reserved-plan domain.
                depth=(initial_depth+max(g['bounds'][1]-g['bounds'][0] for g in arrivals)+3*gap)
                width={side:(self.arrival_shapes[name][side]['bounds'][3]
                             -self.arrival_shapes[name][side]['bounds'][2]+2*gap)
                       for side in sides}
                # Initial Blocker must also fit when it occludes either side.
                # This is pose-placement room, not an unselected goal reserve.
                left_width=max(initial_width+gap,width.get(-1,0.))
                right_width=max(initial_width+gap,width.get(1,0.))
                tx0=self.shelf[0]-a
                tx1=self.shelf[1]-max(b,vb)-depth-start_gap
                ty0=max(self.shelf[2]-c,self.shelf[2]+left_width+3*gap-vc+self.margin)
                ty1=min(self.shelf[3]-d,self.shelf[3]-right_width-3*gap-vd-self.margin)
                if tx1>tx0+_SEQUENTIAL_EPS and ty1>ty0+_SEQUENTIAL_EPS:
                    self.target_domains[(name,sides)]=(float(tx0),float(tx1),float(ty0),float(ty1))
        if not self.target_domains:
            raise ValueError('No positive Target domain for any Blocker and one/two destination plan; no resampling.')
        domains=tuple(self.target_domains.values())
        weights=[(r[1]-r[0])*(r[3]-r[2]) for r in domains]
        component=self.rng.choices(domains,weights=weights,k=1)[0]
        tx=self.rng.uniform(component[0],component[1]);ty=self.rng.uniform(component[2],component[3])
        self.allowed_destination_sides={}
        for (name,sides),r in self.target_domains.items():
            if r[0]-_SEQUENTIAL_EPS<=tx<=r[1]+_SEQUENTIAL_EPS and r[2]-_SEQUENTIAL_EPS<=ty<=r[3]+_SEQUENTIAL_EPS:
                self.allowed_destination_sides.setdefault(name,[]).append(sides)
        self.allowed_blockers=tuple(self.allowed_destination_sides)
        self._add(self.target,tx,ty,self.target_yaw)
        self.state['shelf_bounds']=self.shelf
        self.state['metadata'].update(target_origin_domain_component=component,
            target_origin_domains_by_plan=[dict(asset=name,sides=sides,bounds=r)
                for (name,sides),r in self.target_domains.items()],
            allowed_blockers_at_target=self.allowed_blockers,
            allowed_destination_sides_at_target=self.allowed_destination_sides,
            target_sampling='area-weighted union of Blocker/side-plan components, then uniform XY; overlaps receive mixture weight',
            blocker_type_feasibility_conditioned=True,blocker_orientation_draw_stage=2,
            initial_blocker_yaws=self.blocker_yaws,
            destination_yaws_by_future_blocker=self.destination_yaws,
            destination_orientation_sampling='independent continuous uniform [-pi,pi) for left and right; independent of initial Blocker yaw')
        self.camera=(float(x1+.75),float(ty),float(_sequential_attr(self.rules,'shelf_top')+.18),.5,-.5,-.5,.5)
        return self.snapshot()

    def step3_clearance(self):
        tx,ty,_=self.state['positions'][self.target]
        t=self._shape(self.target,self.target_yaw)
        front=tx+max(t['bounds'][1],t['visual_bounds'][1])+float(_sequential_attr(self.rules,'approach_margin',.01))
        self.state['clearance']=(float(front),float(self.shelf[1]),
                                float(ty+t['visual_bounds'][2]-self.margin),
                                float(ty+t['visual_bounds'][3]+self.margin))
        self.state['camera_pose']=self.camera
        self.state['metadata']['target_frontal_world_width_m']=t['visual_bounds'][3]-t['visual_bounds'][2]
        return self.snapshot()

    def step4_blocker(self):
        self.blocker_type=(self.blocker_asset if self.blocker_asset is not None
                           else self.rng.choice(self.allowed_blockers))
        self.destination_sides=self.rng.choice(self.allowed_destination_sides[self.blocker_type])
        self.blocker=(self.by_type[self.blocker_type][0] if self.requested_blocker_id is None
                      else int(self.requested_blocker_id))
        self.blocker_yaw=self.blocker_yaws[self.blocker_type]
        self.state['blocker_id']=self.blocker
        self.state['metadata'].update(blocker_asset=self.blocker_type,blocker_yaw=self.blocker_yaw,
                                      destination_sides=self.destination_sides,destination_count=len(self.destination_sides),
                                      blocker_type_selection=('explicit diagnostic Blocker' if self.blocker_asset else 'uniform among non-Target types feasible at the sampled Target pose'))
        return self.snapshot()

    def _projection(self,index,x,y,yaw):
        points=self._shape(index,yaw)['visual']+np.array((x,y))
        u=(points[:,1]-self.camera[1])/(self.camera[0]-points[:,0])
        return (float(u.min()),float(u.max()))

    def step5_place_blocker(self):
        tx,ty,_=self.state['positions'][self.target]
        t=self._shape(self.target,self.target_yaw)
        b=self._shape(self.blocker,self.blocker_yaw)
        gap=float(_sequential_attr(self.rules,'gap',.003))
        front=tx+t['bounds'][1]
        bx0=front+gap-b['bounds'][0]
        selected_depth=max(self.arrival_shapes[self.blocker_type][side]['bounds'][1]
                           -self.arrival_shapes[self.blocker_type][side]['bounds'][0]+2*gap
                           for side in self.destination_sides)
        bx1=self.shelf[1]-b['bounds'][1]-selected_depth-gap
        if bx1<bx0:
            raise ValueError('Blocker front depth interval empty; no resampling.')
        # Uniform across the entire computed X interval, retaining forward
        # room for every selected goal if its strip crosses initial Blocker.
        # This is a conservative reserved-plan domain, not all possible XY plans.
        bx=self.rng.uniform(bx0,bx1)
        tl,tr=self._projection(self.target,tx,ty,self.target_yaw)
        tw=tr-tl; ex,ey=self.camera[:2]; visual=b['visual']; di=ex-bx-visual[:,0]
        if np.any(di<=0):
            raise ValueError('Blocker crosses virtual camera plane.')
        options=[]
        for side in (-1,1):
            # Reflect Y for the left solution: the right-hand overlap problem
            # then has exactly the same linear interval boundaries.
            yy=side*visual[:,1]; eye=side*ey
            target_right=tr if side==1 else -tl
            lower=target_right-.5*tw; upper=target_right-.1*tw
            lo=max(float(np.max(lower*di-yy+eye)),
                   float(np.min(target_right*di-yy+eye)))
            hi=float(np.max(upper*di-yy+eye))
            if side==1:
                lo=max(lo,self.shelf[2]-b['bounds'][2])
                hi=min(hi,self.shelf[3]-b['bounds'][3])
                # Actual world XY intersection with the clearance rectangle.
                lo=max(lo,self.state['clearance'][2]-b['bounds'][3]+1e-6)
                hi=min(hi,self.state['clearance'][3]-b['bounds'][2]-1e-6)
            else:
                lo=max(lo,-self.shelf[3]+b['bounds'][3])
                hi=min(hi,-self.shelf[2]+b['bounds'][2])
                lo=max(lo,-self.state['clearance'][3]+b['bounds'][2]+1e-6)
                hi=min(hi,-self.state['clearance'][2]+b['bounds'][3]-1e-6)
            if hi>=lo:
                options.append((side,float(lo),float(hi)))
        if not options:
            raise ValueError('No analytical frontal-width overlap interval; no resampling.')
        side,lo,hi=self.rng.choice(options); by=side*self.rng.uniform(lo,hi)
        self._add(self.blocker,bx,by,self.blocker_yaw)
        bl,br=self._projection(self.blocker,bx,by,self.blocker_yaw)
        overlap=max(0.,min(tr,br)-max(tl,bl))/tw
        if not .1-1e-8<=overlap<=.5+1e-8:
            raise AssertionError(f'Analytic overlap implementation failure: {overlap}')
        self.state['metadata'].update(frontal_overlap_ratio=overlap,
             overlap_kind='perspective frontal horizontal visual extent',
             target_horizontal_projection=(tl,tr),blocker_horizontal_projection=(bl,br),
             blocker_y_interval=(lo,hi),blocker_y_interval_reflection=side,
             blocker_x_interval=(bx0,bx1),
             blocker_x_sampling='uniform across full reserved-plan feasible interval',
             target_blocker_depth_gap_m=bx+b['bounds'][0]-front,
             target_blocker_depth_gap_interval_m=(gap,bx1+b['bounds'][0]-front),
             depth_gap_definition='world X AABB support-plane gap of actual collision/visual envelopes; not Euclidean closest distance')
        self.blocker_side=side
        envelope=self._goal_shape(self.blocker,self.blocker_yaw)['bounds']
        raw_corridor=(bx+envelope[1],float(_sequential_attr(self.rules,'x_range')[1]),
                      by+envelope[2]-gap,by+envelope[3]+gap)
        shelf_y0,shelf_y1=_sequential_attr(self.rules,'y_range')
        corridor=(raw_corridor[0],raw_corridor[1],
                  max(float(shelf_y0),raw_corridor[2]),min(float(shelf_y1),raw_corridor[3]))
        self.state['blocker_front_corridor']=tuple(map(float,corridor))
        self.state['metadata'].update(blocker_front_corridor_reserved=True,
            blocker_front_corridor_unclipped=raw_corridor,
            blocker_front_corridor_definition='from initial Blocker full rotated local OBB/collision/visual front envelope to physical shelf front; full Y envelope plus 3mm each side; Y clipped only at actual shelf edges',
            blocker_front_corridor_has_no_back_extension=True)
        return self.snapshot()

    def step6_pockets(self):
        a=self.state['clearance'];s=self.shelf
        gap=float(_sequential_attr(self.rules,'gap',.003))
        blocker=_sequential_inflate(self._world_rect(self.blocker),gap)
        reports=[]
        for side in self.destination_sides:
            slot=0 if side<0 else 1
            # Arrival yaw is independent of initial Blocker orientation.
            yaw=self.destination_yaws[self.blocker_type][slot]
            shape=self._goal_shape(self.blocker,yaw)
            bx0,bx1,by0,by1=shape['bounds']
            width=by1-by0+2*gap;depth=bx1-bx0+2*gap
            bottom,top=((a[2]-width,a[2]) if side<0 else (a[3],a[3]+width))
            lo=max(a[0],s[0]);hi=min(a[1],s[1])-depth
            if top>blocker[2] and bottom<blocker[3]:lo=max(lo,blocker[1])
            if bottom<s[2]-_SEQUENTIAL_EPS or top>s[3]+_SEQUENTIAL_EPS or hi<lo:
                raise ValueError(f'No adjoining destination for side {side}; upstream domain guarantee failed; no resampling.')
            left=self.rng.uniform(lo,hi)
            pocket=(left,left+depth,bottom,top)
            goal=(left+gap-bx0,bottom+gap-by0,shape['z'],yaw)
            self.state['pockets'].append(tuple(map(float,pocket)))
            self.state['pocket_goals'].append(tuple(map(float,goal)))
            self.state['pocket_front_corridors'].append((float(left+depth),
                float(_sequential_attr(self.rules,'x_range')[1]),float(bottom),float(top)))
            reports.append(dict(side=side,selected_yaw=yaw,relative_to_initial_yaw_rad=yaw-self.blocker_yaw,
                width_m=width,depth_m=depth,x_interval=(lo,hi),sampled_x=left,
                feasible_candidates=[dict(yaw=yaw,width_m=width,depth_m=depth,x_interval=(lo,hi))]))
        self.state['metadata'].update(pocket_count=len(self.destination_sides),
            pocket_goal_yaw='independent continuous uniform [-pi,pi) per side; not based on initial Blocker yaw',
            pocket_options=reports,pocket_adjoins_clearance=True,pocket_front_corridors_reserved=True,
            pocket_per_selected_side=1,pocket_x_sampling='uniform across complete feasible interval',
            full_blocker_route_reserved=False,
            destination_envelope='union of actual collision/visual footprint and rotated full local OBB; 3mm per side')
        return self.snapshot()

    def step7_background(self, *, background_progress=None, initial_neighbors=0):
        gap=float(_sequential_attr(self.rules,'gap',.003))
        free=[self.shelf]
        exclusions=[self._world_rect(self.target),self.state['clearance'],self._world_rect(self.blocker)]+self.state['pockets']+self.state['pocket_front_corridors']
        if self.state['blocker_front_corridor'] is not None:
            exclusions.append(self.state['blocker_front_corridor'])
        fixed_ids = set(self.state['active_ids'])
        exclusions.extend(self._world_rect(index) for index in self.state['metadata'].get('layout_guards', ()))
        exclusions.extend(self.state.get('protected_layout_rectangles', ()))
        for rectangle in exclusions:
            free = _sequential_maxrects_cut_all(free, _sequential_inflate(rectangle, gap), pruned=True)
        final_min = int(_sequential_attr(self.rules, 'min_objects', MIN_ACTIVE_OBJECTS))
        final_max = int(_sequential_attr(self.rules, 'max_objects', MAX_ACTIVE_OBJECTS))
        full_target = self.rng.randint(final_min, final_max)
        requested = background_object_count(len(fixed_ids), full_target, background_progress, initial_neighbors)
        minimum = final_min if background_progress is None else background_object_count(
            len(fixed_ids), final_min, background_progress, initial_neighbors)
        copies=min(len(v) for name,v in self.by_type.items() if name!=self.target_type)
        # Sparse scenes may have fewer bodies than the configured type limit.
        maximum_types=min(int(_sequential_attr(self.rules,'max_asset_types',10)),len(self.types),requested)
        minimum_types=min(maximum_types,max(int(_sequential_attr(self.rules,'min_asset_types',4)),math.ceil((requested-1)/copies)+1))
        k=(maximum_types
           if _sequential_attr(self.rules,'all_asset_types',False)
           else self.rng.randint(minimum_types,maximum_types))
        fixed_types = [name for name in self.types if name != self.target_type and
                       name != self.blocker_type and any(index in fixed_ids for index in self.by_type[name])]
        extras=[t for t in self.types if t not in (self.target_type,self.blocker_type) and t not in fixed_types]
        selected=[self.blocker_type]+fixed_types+self.rng.sample(extras,max(0,k-2-len(fixed_types)))
        self.background_base_yaws={name:self.rng.uniform(-math.pi,math.pi) for name in selected}
        counts={name:sum(i in fixed_ids for i in self.by_type[name]) for name in selected}
        next_copy={name:0 for name in selected}
        background_ids={name:[i for i in self.by_type[name] if i not in fixed_ids] for name in selected}
        placed=[];stopped=None;domains=[];skipped=[]
        recovery_attempted=False;recoveries=[]
        for ordinal in range(max(0,requested-len(fixed_ids))):
            available=[name for name in selected if next_copy[name]<len(background_ids[name])]
            if not available:
                stopped='Selected type pool capacity exhausted';break
            # Evaluate all type/orientation/free-rectangle domains once. Choose
            # among fitting types with the smallest count; a non-fitting large
            # type never causes an immediate stop while other types still fit.
            type_choices={}
            for name in available:
                index=background_ids[name][next_copy[name]]
                base=self.background_base_yaws[name];choices=[]
                for yaw in (base,base+math.pi/2):
                    shape=self._shape(index,yaw);r0=shape['bounds'];dx=r0[1]-r0[0];dy=r0[3]-r0[2]
                    for j,r in enumerate(free):
                        sx=r[1]-r[0]-dx;sy=r[3]-r[2]-dy
                        if sx>=0 and sy>=0:
                            score=((r[1]-r[0])*(r[3]-r[2])-dx*dy,min(sx,sy),max(sx,sy))
                            choices.append((score,j,yaw,r0,dx,dy))
                if choices:type_choices[name]=min(choices,key=lambda item:item[0])
                else:skipped.append(dict(placement_ordinal=ordinal,asset=name,count=counts[name],
                    reason='No free rectangle fits either evaluated orientation'))
            least=min(counts.values())
            balanced=[name for name in type_choices if counts[name]==least]
            if not balanced and len(self.state['active_ids'])<minimum:
                recovery_attempted=True
                alternatives={}
                for name in available:
                    if counts[name]!=least:
                        continue
                    index=background_ids[name][next_copy[name]]
                    bounds=self._shape(index,0.)['bounds']
                    width,depth=bounds[1]-bounds[0],bounds[3]-bounds[2]
                    candidates=[]
                    for j,r in enumerate(free):
                        angles=_sequential_fitting_yaw_intervals(width,depth,r[1]-r[0],r[3]-r[2])
                        if angles:
                            candidates.append(((r[1]-r[0])*(r[3]-r[2])-width*depth,j,angles))
                    if candidates:
                        alternatives[name]=(width*depth,min(candidates,key=lambda item:item[0]))
                if alternatives:
                    name=max(alternatives,key=lambda name:alternatives[name][0])
                    _,(_,j,angles)=alternatives[name]
                    lo,hi=self.rng.choices(angles,weights=[b-a for a,b in angles],k=1)[0]
                    yaw=self.rng.uniform(lo,hi)
                    index=background_ids[name][next_copy[name]]
                    r0=self._shape(index,yaw)['bounds'];dx=r0[1]-r0[0];dy=r0[3]-r0[2];r=free[j]
                    sx,sy=r[1]-r[0]-dx,r[3]-r[2]-dy
                    score=((r[1]-r[0])*(r[3]-r[2])-dx*dy,min(sx,sy),max(sx,sy))
                    type_choices[name]=(score,j,yaw,r0,dx,dy)
                    balanced=[name]
                    recoveries.append(dict(asset=name,object_id=index,free_rectangle=r,
                        feasible_yaw_intervals=angles,selected_yaw=yaw,
                        count_before=len(self.state['active_ids'])))
            if not balanced:
                stopped=('No least-populated type has a continuous enclosing-box yaw domain in the remaining free space'
                         if len(self.state['active_ids'])<minimum else
                         'No currently least-populated type fits; stop to preserve count balance' if type_choices else
                         'No selected non-Target type fits any remaining free rectangle')
                break
            name=max(balanced,key=lambda name:type_choices[name][-2]*type_choices[name][-1])
            index=background_ids[name][next_copy[name]]
            _,j,yaw,r0,dx,dy=type_choices[name]
            r=free[j];slackx=r[1]-r[0]-dx;slacky=r[3]-r[2]-dy
            # Compact at a real free-rectangle corner. No throwaway RNG draws.
            left=r[0]
            bottom=r[2]
            x=left-r0[0];y=bottom-r0[2]
            self._add(index,x,y,yaw)
            occupied=(left,left+dx,bottom,bottom+dy)
            domains.append(dict(asset=name,free_rectangle=r,yaw=yaw,x_domain=[r[0]-r0[0],r[1]-r0[1]],
                                y_domain=[r[2]-r0[2],r[3]-r0[3]]))
            free = _sequential_maxrects_cut_all(free, _sequential_inflate(occupied, gap), pruned=True)
            placed.append(index);counts[name]+=1;next_copy[name]+=1
        self.state['metadata'].update(requested_count=requested,actual_count=len(self.state['active_ids']),
            selected_types=[self.target_type]+selected,non_target_counts=counts,
            background_stop_reason=stopped,free_rectangle_count=len(free),
            background_domains=domains,background_yaws='continuous uniform base yaw per type; base + 90 degree arrival option',
            background_base_yaws=self.background_base_yaws,
            background_free_space='overlapping maximal empty rectangles; containment pruned',
            background_corner='deterministic lower X / lower Y; zero positional jitter',
            background_all_asset_types=bool(_sequential_attr(self.rules,'all_asset_types',False)),
            background_nonfitting_types=skipped,non_target_count_spread=max(counts.values())-min(counts.values()),
            minimum_count_guaranteed=False,globally_optimal_capacity_claimed=False,
            minimum_count_recovery_attempted=recovery_attempted,
            minimum_count_yaw_recoveries=recoveries,
            minimum_count_shortfall=max(0,minimum-len(self.state['active_ids'])),
            minimum_count_remaining_capacity_reason=(stopped if len(self.state['active_ids'])<minimum else None),
            background_type_selection='all types' if _sequential_attr(self.rules,'all_asset_types',False) else 'random type count',
            background_tie_break='largest footprint among currently least-populated fitting types')
        if recoveries:
            self.state['metadata']['background_yaws']+='; minimum-count recovery uses analytic continuous fitting intervals'
        self.state['free_rectangles']=free
        return self.snapshot()

    def as_sample(self, sample_type=None, *, transfer=False):
        """Return an immutable layout snapshot with goal-only reserved regions."""
        if sample_type is None:
            sample_type=SceneSample
        state=self.state if transfer else copy.deepcopy(self.state)
        certificate=dict(state['metadata'])
        certificate['sequential_state']=state
        return sample_type(tuple(state['active_ids']),state['target_id'],state['blocker_id'],
            state['positions'],state['yaws'],state['clearance'],tuple(state['pocket_goals'][0][:2]),
            clearance_kind='sequential',reserved_regions=tuple(state['pockets']),
            camera_pose=tuple(state['camera_pose']),parameter_certificate=certificate)


def sample_sequential_scene(geometries, rules, rng=None, *, seed=None,
                            target_id=None, blocker_id=None, active_ids=None, margin=.01,
                            layout=None, hand_width_m=None, background_progress=None, initial_neighbors=0,
                            geometry_cache=None):
    """Generate one layout directly; no visibility catalog or scene retry.

    ``seed`` matches the diagnostic generator exactly. A supplied RNG supports
    the generic scene-sampling API without deriving or resetting its stream.
    Explicit roles are supported; a fixed legacy composition is intentionally
    rejected because this rule chooses its balanced count from remaining space.
    The initial neighbor budget includes the obstacles required by the selected routes.
    """
    if active_ids is not None:
        raise ValueError('Sequential scenes choose their own composition; active_ids is unsupported.')
    if geometry_cache is None:
        _check_inputs(geometries,rules)
    if rng is None and seed is None:
        seed=0
    builder=SequentialSceneGenerator(geometries,rules,seed=seed,margin=margin,rng=rng,
        target_id=target_id,blocker_id=blocker_id,capture_snapshots=False,geometry_cache=geometry_cache)
    if layout is not None:
        from .layout_generator import HAND_APPROACH_WIDTH_METERS, populate_layout

        populate_layout(builder, layout, HAND_APPROACH_WIDTH_METERS if hand_width_m is None else hand_width_m)
    else:
        for step in (builder.step1_target,builder.step2_place_target,builder.step3_clearance,
                     builder.step4_blocker,builder.step5_place_blocker,builder.step6_pockets):
            step()
    builder.step7_background(background_progress=background_progress, initial_neighbors=initial_neighbors)
    # This disposable builder no longer needs a copy of its completed layout.
    return builder.as_sample(transfer=True)


def _episode_seed(base_seed, env_id, reset_count):
    """A row's random stream is independent of reset batching and ordering."""
    return random.Random(f"{base_seed}:{env_id}:{reset_count}").randrange(2**63 - 1)
