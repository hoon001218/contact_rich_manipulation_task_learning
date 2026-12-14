"""Estimate visible gaps on a calibrated shelf from one first-return depth image.

The detector uses only camera-Z depth and calibration. The node selector also
uses the visible Blocker OBB. Camera pose, shelf and observed Blocker must be
in the same metric frame. Rows go from back to front (+X), columns from left
to right (+Y), matching the project's top-view plots.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label


@dataclass(frozen=True)
class ShelfGrid:
    """Fixed workspace calibration in metres. Samples are at cell centers."""

    x_range: tuple[float, float] = (-0.900, -0.500)
    y_range: tuple[float, float] = (-0.455, 0.455)
    top: float = 1.050
    pitch: float = 0.005

    def centers(self):
        def axis(lo, hi):
            n = (hi - lo) / self.pitch
            if n < 1 or not np.isclose(n, round(n)):
                raise ValueError("Grid extent must be a positive multiple of pitch.")
            return lo + (np.arange(round(n)) + 0.5) * self.pitch

        if not np.isfinite(self.pitch) or self.pitch <= 0:
            raise ValueError("Grid pitch must be positive.")
        return np.meshgrid(axis(*self.x_range), axis(*self.y_range), indexing="ij")


@dataclass(frozen=True)
class SpaceMap:
    """Observed surface samples take precedence over free-space estimates."""

    candidate: np.ndarray
    free: np.ndarray
    surface: np.ndarray
    grid: ShelfGrid

    @property
    def unknown(self):
        return ~(self.free | self.surface)


def _camera_axes(pose):
    """Camera right, down and optical axis as columns of a world rotation."""
    if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1.0):
        raise ValueError("Expected xyz followed by a unit wxyz quaternion.")
    w, x, y, z = pose[3:]
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def detect_free_space(depth_z, intrinsics, camera_pose, *, grid=ShelfGrid(), far=2.5,
                      heights=(0.025, 0.040, 0.055, 0.070), depth_guard=0.005, margin_px=1.0):
    """Estimate unoccupied XY cells in a low band above the working surface.

    Accept the original observation grid, including the sensor's explicit
    no-hit value (far). Invalid measurements never certify a cell. At each
    height, all four rays bracketing a projected cell center must extend past
    it before either their first return or the calibrated work plane. This
    avoids interpolating through occlusion boundaries. The optional XY buffer
    is expressed in horizontal ray pitches at the sample depth. The result
    makes no claim that a particular object, hand or trajectory fits.
    """
    depth = np.asarray(depth_z, dtype=np.float64)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2 or min(depth.shape) < 2:
        raise ValueError("Expected an H×W camera-Z depth image.")
    k = np.asarray(intrinsics, dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], (0, 0, 1))):
        raise ValueError("Invalid camera intrinsics.")
    pose = np.asarray(camera_pose, dtype=np.float64)
    axes = _camera_axes(pose)
    eye = pose[:3]
    heights = np.asarray(heights, dtype=np.float64)
    if (heights.ndim != 1 or not heights.size or not np.isfinite(heights).all()
            or heights.min() <= 0 or eye[2] <= grid.top or not 0 <= depth_guard < far
            or not np.isfinite([far, margin_px]).all() or margin_px < 0):
        raise ValueError("Check the sampling heights, camera elevation and margins.")

    # Warp uses non-unit ray directions with camera Z = 1 and half-pixel centers.
    rows, cols = np.indices(depth.shape)
    uv1 = np.stack((cols + 0.5, rows + 0.5, np.ones_like(rows)), axis=-1)
    rays = uv1 @ (axes @ np.linalg.inv(k)).T
    plane_z = np.full(depth.shape, np.inf)
    np.divide(grid.top - eye[2], rays[..., 2], out=plane_z, where=rays[..., 2] < 0)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= far)
    limit = np.where(valid, np.minimum(depth, plane_z), 0.0)

    xs, ys = grid.centers()
    free = np.ones(xs.shape, dtype=bool)
    pitch_xy = np.zeros_like(xs)
    for height in heights:
        xyz = np.stack((xs, ys, np.full_like(xs, grid.top + height)), axis=-1)
        uvz = (xyz - eye) @ (k @ axes.T).T
        z = uvz[..., 2]
        pitch_xy = np.maximum(pitch_xy, z / k[0, 0])
        uv = uvz[..., :2] / np.where(z > 0, z, 1.0)[..., None] - 0.5
        u, v = np.floor(uv).astype(np.int64).transpose(2, 0, 1)
        inside = (z > 0) & (u >= 0) & (v >= 0) & (u + 1 < depth.shape[1]) & (v + 1 < depth.shape[0])
        free &= inside
        v, u = v[inside], u[inside]
        stop = np.minimum.reduce((limit[v, u], limit[v+1, u], limit[v, u+1], limit[v+1, u+1]))
        free[inside] &= z[inside] + depth_guard < stop

    # A visible point at any height blocks its own cell. Never fill the hidden
    # part of an object or expand a detection into unobserved cells.
    hits = valid & (depth < far) & (depth <= plane_z)
    points = eye + rays[hits] * depth[hits, None]
    ij = np.floor((points[:, :2] - [grid.x_range[0], grid.y_range[0]]) / grid.pitch).astype(int)
    on_grid = ((ij >= 0) & (ij < np.array(free.shape))).all(axis=1)
    surface = np.zeros_like(free)
    surface[tuple(ij[on_grid].T)] = True
    candidate = free & ~surface
    # A 5 mm output grid is finer than the source image. Withhold cells
    # within one projected pixel of unknown space or visible surfaces.
    if margin_px and not candidate.all():
        clear = distance_transform_edt(candidate, sampling=grid.pitch) > margin_px * pitch_xy
        free = candidate & clear
    else:
        free = candidate.copy()
    return SpaceMap(candidate, free, surface, grid)


class ShelfRectangle(NamedTuple):
    """Grid edges in cells. The rectangle occupies [back:front, left:right]."""

    back: int
    left: int
    front: int
    right: int

    @property
    def cells(self):
        return (self.front - self.back) * (self.right - self.left)


def _largest_rectangle(free: np.ndarray, *, short_side_first: bool = False) -> ShelfRectangle:
    """Pick a rectangle by area or its shorter dimension in a nonempty component."""
    if free.all():
        return ShelfRectangle(0, 0, *free.shape)
    # For each front edge use the histogram of consecutive free cells behind it.
    # A shorter bar closes all rectangles taller than it. The sentinel closes
    # rectangles reaching the right shelf edge.
    heights = np.zeros(free.shape[1] + 1, dtype=np.intp)
    best_key = (0, 0, 0, 0)
    for front, row in enumerate(free, 1):
        heights[:-1] = (heights[:-1] + 1) * row
        stack = []
        for right, height in enumerate(heights.tolist()):
            left = right
            while stack and stack[-1][1] > height:
                left, depth = stack.pop()
                width = right - left
                # Both criteria are monotone on extension. The same histogram
                # sweep suffices, including both original geometric tie breaks.
                area, short = width * depth, min(width, depth)
                key = (short, area, front, depth) if short_side_first else (area, short, front, depth)
                if key > best_key:
                    best_key = key
                    best = ShelfRectangle(front - depth, left, front, right)
            if height and (not stack or height > stack[-1][1]):
                stack.append((left, height))
    return best


def partition_free_space(free: np.ndarray, *, priority: str = "area") -> list[ShelfRectangle]:
    """Tile every detected free cell exactly once, before any policy selection.

    Work on separate four-connected components. "area" maximizes area first,
    then the shorter dimension. "short_side" exchanges these two priorities.
    Neither requires object geometry. This greedy decomposition need not minimize tile count.
    All fragments, including single cells, are returned in spatial order.
    """
    free = np.asarray(free)
    if free.ndim != 2 or free.dtype != np.bool_:
        raise ValueError("Expected a 2D boolean free mask (SpaceMap.free or labels == 2).")
    if priority not in ("area", "short_side"):
        raise ValueError("Expected priority='area' or 'short_side'.")
    rectangles = []
    pending = [(0, 0, free)] if free.any() else []
    while pending:
        row, col, remaining = pending.pop()
        components, count = label(remaining)
        for index, (rows, cols) in enumerate(find_objects(components, count), 1):
            part = components[rows, cols] == index
            x, y = row + rows.start, col + cols.start
            back, left, front, right = _largest_rectangle(part, short_side_first=priority == "short_side")
            rectangles.append(ShelfRectangle(x + back, y + left, x + front, y + right))
            part[back:front, left:right] = False
            if part.any():
                pending.append((x, y, part))
    return sorted(rectangles)


def select_space_nodes(space: SpaceMap, blocker_xy, blocker_area: float, *, capacity: int = 6) -> np.ndarray:
    """Encode the largest disjoint initial spaces in the calibrated shelf frame.

    Area and tie-breaking distance use only the visible-surface Blocker fit.
    Each row is [center, half-width (+Y), half-depth (+X)] in metres. A zero
    row is padding. A shared boundary is not a physical obstacle.
    """
    nodes = np.zeros((capacity, 9), dtype=np.float32)
    grid = space.grid
    tiles = partition_free_space(space.free, priority="short_side")
    kept = [t for t in tiles if t.cells * grid.pitch**2 >= blocker_area]
    if not kept:
        return nodes

    origin = np.array([grid.x_range[0], grid.y_range[0]])
    position = (np.asarray(blocker_xy) - origin) / grid.pitch
    bounds = np.asarray(kept)
    lo, hi = bounds[:, :2], bounds[:, 2:]
    distance = np.linalg.norm(np.maximum(0, np.maximum(lo - position, position - hi)), axis=1)
    # Equal area and distance retain the partition's stable spatial order.
    order = np.lexsort((distance, -(hi - lo).prod(1)))[:capacity]
    selected = nodes[:len(order)]
    selected[:, :2] = origin + (hi[order] + lo[order]) * (.5 * grid.pitch)
    selected[:, 2] = grid.top
    selected[:, 4] = (hi[order, 1] - lo[order, 1]) * (.5 * grid.pitch)
    selected[:, 6] = (hi[order, 0] - lo[order, 0]) * (.5 * grid.pitch)
    return nodes
