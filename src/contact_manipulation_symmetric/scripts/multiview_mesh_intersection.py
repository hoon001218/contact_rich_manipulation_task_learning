"""Check authored collider pieces at recorded OBB poses with CPU HPP-FCL.

Each authored convex collider is reconstructed separately. Meshes configured
for convex decomposition need the cooked convex pieces to establish overlap.
In their absence this module checks the enclosing hull and reports possible
overlap. Results describe the archived geometry at a sampled pose. PhysX
cooking, contact offsets, and contacts between samples are outside this query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import json
from pathlib import Path

import hppfcl
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


_CONVEX_MODES = frozenset(("convexHull", "cube", "cookedConvex", "cookedConvexHull"))
_STATUS_PRECEDENCE = {"separate": 0, "touching": 1, "possible_overlap": 2, "confirmed_overlap": 3}
_UNAVAILABLE_DEPTH = -np.finfo(np.float64).max


@dataclass(frozen=True)
class ColliderPiece:
    """One authored collider or its enclosing hull in the local OBB frame."""

    vertices: np.ndarray
    faces: np.ndarray
    mode: str
    source_prim: str
    raw_vertices: np.ndarray = field(repr=False)
    raw_faces: np.ndarray = field(repr=False)
    shape: hppfcl.Convex = field(repr=False)
    face_axes: np.ndarray = field(repr=False)
    edge_axes: np.ndarray = field(repr=False)

    @property
    def reliable(self) -> bool:
        """Whether the reconstructed hull is the specified collider geometry."""
        return self.mode in _CONVEX_MODES


@dataclass(frozen=True)
class ColliderAsset:
    name: str
    pieces: tuple[ColliderPiece, ...]

    @cached_property
    def piece_bounds(self):
        lower = np.stack([piece.vertices.min(axis=0) for piece in self.pieces])
        upper = np.stack([piece.vertices.max(axis=0) for piece in self.pieces])
        return (lower + upper) * 0.5, (upper - lower) * 0.5


@dataclass(frozen=True)
class PreparedColliderPose:
    """Reusable rigid transform and enclosing world AABBs of an asset's pieces."""

    transform: hppfcl.Transform3f
    centers_w: np.ndarray
    half_extents_w: np.ndarray


@dataclass(frozen=True)
class Intersection:
    """Signed distance and witness of the most conclusive collider pair.

    Distances are positive for separation and negative for overlap. For an
    overlap the magnitude measures the selected pair, not the compound asset
    as a whole. Piece indices refer to the assets in the order supplied.
    """

    status: str
    signed_distance_m: float
    piece_a: int
    piece_b: int
    position_w: np.ndarray


def build_collider_piece(vertices, triangles, mode, source_prim="") -> ColliderPiece:
    """Prepare a convex collider, preserving authored triangles for inspection."""
    raw_vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(triangles)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1] != 3 or not np.isfinite(raw_vertices).all():
        raise ValueError(f"Invalid collider vertices for {source_prim or mode}.")
    if (
        raw_faces.ndim != 2
        or raw_faces.shape[1] != 3
        or not np.issubdtype(raw_faces.dtype, np.integer)
        or np.any(raw_faces < 0)
        or np.any(raw_faces >= len(raw_vertices))
    ):
        raise ValueError(f"Invalid collider triangles for {source_prim or mode}.")
    try:
        hull = ConvexHull(raw_vertices)
    except QhullError as error:
        raise ValueError(f"Collider must enclose a 3D volume for {source_prim or mode}.") from error

    hull_vertices = np.ascontiguousarray(raw_vertices[hull.vertices])
    remap = np.full(len(raw_vertices), -1, dtype=np.int32)
    remap[hull.vertices] = np.arange(len(hull_vertices))
    faces = remap[hull.simplices]
    surfaces = hull_vertices[faces]
    normals = np.cross(surfaces[:, 1] - surfaces[:, 0], surfaces[:, 2] - surfaces[:, 0])
    reversed_winding = (normals * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reversed_winding] = faces[reversed_winding][:, [0, 2, 1]]

    points = hppfcl.StdVec_Vec3f()
    for vertex in hull_vertices:
        points.append(vertex)
    polygons = hppfcl.StdVec_Triangle()
    for first, second, third in faces.tolist():
        polygons.append(hppfcl.Triangle(first, second, third))
    shape = hppfcl.Convex(points, polygons)
    face_normals = hull.equations[:, :3]
    edges = []
    for face_index, neighbors in enumerate(hull.neighbors):
        for opposite_vertex, neighbor in enumerate(neighbors):
            if neighbor < face_index:
                continue
            if np.linalg.norm(np.cross(face_normals[face_index], face_normals[neighbor])) <= 1.e-12:
                continue
            left = raw_vertices[hull.simplices[face_index, (opposite_vertex + 1) % 3]]
            right = raw_vertices[hull.simplices[face_index, (opposite_vertex + 2) % 3]]
            edges.append(left - right)
    return ColliderPiece(
        hull_vertices, faces, mode, source_prim, raw_vertices, raw_faces, shape,
        _distinct_axes(face_normals), _distinct_axes(np.asarray(edges)),
    )


def load_collider_assets(mesh_archive_path, layout_assets_path=None) -> dict[str, ColliderAsset]:
    """Read canonical collider pieces, preferring checked native cooked data."""
    with np.load(mesh_archive_path, allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest_json"].item())
        if (
            manifest["schema_version"] != 1
            or manifest["units"] != "m"
            or manifest["coordinate_frame"] != "canonical_upright_obb_center"
        ):
            raise ValueError("Expected a canonical upright OBB-centered collider archive in metres.")
        assets = {}
        for name, entry in manifest["assets"].items():
            raw_parts = entry["parts"]
            cooked_parts = entry.get("cooked_parts", ())
            cooked_sources = {part["source_prim"] for part in cooked_parts}
            parts = (*cooked_parts, *(part for part in raw_parts if part["source_prim"] not in cooked_sources))
            pieces = tuple(
                build_collider_piece(
                    archive[part["vertices_key"]],
                    archive[part["triangles_key"]],
                    part["collision_mode"],
                    part["source_prim"],
                )
                for part in parts
            )
            if not pieces:
                raise ValueError(f"Collider archive has no pieces for {name}.")
            assets[name] = ColliderAsset(name, pieces)

    if layout_assets_path is not None:
        layout_assets = json.loads(Path(layout_assets_path).read_text(encoding="utf-8"))["geometries"]
        for entry in layout_assets:
            assets[entry["name"]] = assets[entry["asset_name"]]
    return assets


def make_collision_transform(matrix, center):
    """Convert a local-to-world rotation matrix and center once per sampled pose."""
    return hppfcl.Transform3f(np.asarray(matrix, dtype=np.float64), np.asarray(center, dtype=np.float64))


def _prepared_pose(asset, transform):
    local_centers, local_extents = asset.piece_bounds
    rotation = np.asarray(transform.getRotation()).T
    centers_w = local_centers @ rotation + transform.getTranslation()
    half_extents_w = local_extents @ np.abs(rotation)
    return PreparedColliderPose(transform, centers_w, half_extents_w)


def prepare_collider_pose(asset, matrix, center) -> PreparedColliderPose:
    """Compute one asset pose and per-piece broad-phase bounds for reuse."""
    return _prepared_pose(asset, make_collision_transform(matrix, center))


def _piece_pairs(asset_a, pose_a, asset_b, pose_b):
    count_a, count_b = len(asset_a.pieces), len(asset_b.pieces)
    if count_a * count_b <= 4:
        for index_a in range(count_a):
            for index_b in range(count_b):
                yield index_a, index_b, 0.0
        return
    a = pose_a if isinstance(pose_a, PreparedColliderPose) else _prepared_pose(asset_a, pose_a)
    b = pose_b if isinstance(pose_b, PreparedColliderPose) else _prepared_pose(asset_b, pose_b)
    offset = np.abs(a.centers_w[:, None] - b.centers_w[None, :])
    extents = a.half_extents_w[:, None] + b.half_extents_w[None, :]
    lower_bounds = np.linalg.norm(np.maximum(offset - extents, 0.), axis=2).reshape(-1)
    for flat_index in np.argsort(lower_bounds, kind="stable"):
        index_a, index_b = divmod(int(flat_index), count_b)
        yield index_a, index_b, float(lower_bounds[flat_index])


def _distinct_axes(vectors):
    """Normalize axes and drop their sign and duplicate representations."""
    vectors = np.asarray(vectors).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1.e-12
    axes = vectors[valid] / lengths[valid, None]
    reference = np.argmax(np.abs(axes), axis=1)
    axes[axes[np.arange(len(axes)), reference] < 0] *= -1
    _, index = np.unique(np.round(axes, 12), axis=0, return_index=True)
    return axes[index]


def _minimum_axis_depth(vertices_a, vertices_b, axes):
    depth = np.inf
    for start in range(0, len(axes), 128):
        directions = axes[start:start + 128].T
        projections_a = vertices_a @ directions
        projections_b = vertices_b @ directions
        forward = projections_a.max(axis=0) - projections_b.min(axis=0)
        backward = projections_b.max(axis=0) - projections_a.min(axis=0)
        depth = min(depth, float(np.minimum(forward, backward).min()))
    return depth


def _sat_signed_distance(piece_a, transform_a, piece_b, transform_b):
    """Recover overlap depth when HPP-FCL cannot expand its GJK simplex.

    The separating axes of convex polyhedra are the face normals and pairs
    of crossed edge directions. Using all separations gives the minimum depth
    needed to separate overlapping solids by translation. When separated, the
    maximum axis separation is a lower bound on the Euclidean distance.
    """
    rotation_a = np.asarray(transform_a.getRotation()).T
    rotation_b = np.asarray(transform_b.getRotation()).T
    vertices_a = piece_a.vertices @ rotation_a + transform_a.getTranslation()
    vertices_b = piece_b.vertices @ rotation_b + transform_b.getTranslation()
    face_axes = np.concatenate((piece_a.face_axes @ rotation_a, piece_b.face_axes @ rotation_b))
    depth = _minimum_axis_depth(vertices_a, vertices_b, face_axes)
    edges_a = piece_a.edge_axes @ rotation_a
    edges_b = piece_b.edge_axes @ rotation_b
    for start in range(0, len(edges_a), 16):
        cross = np.cross(edges_a[start:start + 16, None], edges_b[None])
        depth = min(depth, _minimum_axis_depth(vertices_a, vertices_b, _distinct_axes(cross)))
    return -depth


def intersection_at_transforms(asset_a, transform_a, asset_b, transform_b, *, tolerance_m=1.e-5) -> Intersection:
    """Check component geometry, optionally reusing prepared per-piece bounds."""
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Collision tolerance must be finite and positive.")
    request = hppfcl.DistanceRequest(True)
    request.gjk_tolerance = min(request.gjk_tolerance, tolerance_m / 8)
    result = hppfcl.DistanceResult()
    best = None
    raw_a = transform_a.transform if isinstance(transform_a, PreparedColliderPose) else transform_a
    raw_b = transform_b.transform if isinstance(transform_b, PreparedColliderPose) else transform_b
    for index_a, index_b, gap_lower_bound in _piece_pairs(asset_a, transform_a, asset_b, transform_b):
        if best is not None and gap_lower_bound > max(tolerance_m, best[1].signed_distance_m) + 1.e-10:
            break
        piece_a, piece_b = asset_a.pieces[index_a], asset_b.pieces[index_b]
        result.clear()
        distance = float(hppfcl.distance(piece_a.shape, raw_a, piece_b.shape, raw_b, request, result))
        if distance == _UNAVAILABLE_DEPTH:
            distance = _sat_signed_distance(piece_a, raw_a, piece_b, raw_b)
        if not np.isfinite(distance):
            raise RuntimeError(f"Nonfinite collider distance for {asset_a.name} and {asset_b.name}.")
        if distance < -tolerance_m:
            status = "confirmed_overlap" if piece_a.reliable and piece_b.reliable else "possible_overlap"
        else:
            status = "separate" if distance > tolerance_m else "touching"
        rank = (_STATUS_PRECEDENCE[status], -distance)
        if best is None or rank > best[0]:
            point_a = np.asarray(result.getNearestPoint1(), dtype=np.float64)
            point_b = np.asarray(result.getNearestPoint2(), dtype=np.float64)
            best = rank, Intersection(status, distance, index_a, index_b, (point_a + point_b) / 2)
    if best is None:
        raise ValueError("Both assets must have at least one collider piece.")
    return best[1]


def collider_intersection(asset_a, pose_a, asset_b, pose_b, *, tolerance_m=1.e-5) -> Intersection:
    """Check one pair from XYZ and WXYZ poses in the recorded canonical frame."""
    pose = np.asarray((pose_a, pose_b), dtype=np.float64)
    if pose.shape != (2, 7) or not np.isfinite(pose).all():
        raise ValueError("Expected two finite rigid poses in XYZ and WXYZ order.")
    matrices = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
    transform_a = make_collision_transform(matrices[0], pose[0, :3])
    transform_b = make_collision_transform(matrices[1], pose[1, :3])
    return intersection_at_transforms(asset_a, transform_a, asset_b, transform_b, tolerance_m=tolerance_m)
