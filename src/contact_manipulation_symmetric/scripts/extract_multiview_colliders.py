"""Export authored object collision geometry from an archived USD body library."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


_ASSET_SIGNATURES = {
    "bottle_1": "alive_transposed",
    "cup_1": "SM_PencilCup",
    "cup_2": "glass_cup",
    "mug_1": "SM_Mug_B1",
    "mug_2": "SM_Cup_empty",
    "can_1": "coca_cola_transformed",
    "ycb_003_cracker_box": "_03_cracker_box",
    "ycb_004_sugar_box": "_04_sugar_box",
    "ycb_005_tomato_soup_can": "_05_tomato_soup_can",
    "ycb_006_mustard_bottle": "_06_mustard_bottle",
}
_YCB_UPRIGHT = np.array(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))
_BOX_TRIANGLES = np.array([
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
    (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
    (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
], dtype=np.int32)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _triangulate(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if len(indices) != counts.sum() or np.any(counts < 3):
        raise ValueError(f"Invalid face topology at {mesh.GetPath()}.")
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    offsets = np.r_[0, np.cumsum(counts)]
    faces = [indices[a:b] for a, b in zip(offsets, offsets[1:])]
    return np.array([(face[0], face[i], face[i + 1]) for face in faces
                     for i in range(1, len(face) - 1)], dtype=np.int32)


def _body_paths(stage, usd, usd_physics):
    matches = {}
    for body in stage.GetPseudoRoot().GetChildren():
        if not body.HasAPI(usd_physics.RigidBodyAPI):
            continue
        names = {prim.GetName() for prim in usd.PrimRange(body, usd.TraverseInstanceProxies())}
        types = [asset for asset, signature in _ASSET_SIGNATURES.items() if signature in names]
        if len(types) > 1:
            raise ValueError(f"Several object types match {body.GetPath()}: {types}")
        if types:
            matches.setdefault(types[0], []).append(str(body.GetPath()))
    return matches


def _rigid_body_transform(matrix):
    left, _, right = np.linalg.svd(matrix[:3, :3])
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, matrix[:3, 3]
    return transform


def _cooked_hull_vertices(buffer, mode):
    """Decode the versioned little-endian PhysX convex streams stored in USD."""
    if mode == "convexHull":
        payloads = [buffer[17:]]
    else:
        if len(buffer) < 21:
            raise ValueError("Truncated PhysX convex decomposition header.")
        count = struct.unpack_from("<I", buffer, 17)[0]
        if not 0 < count <= (len(buffer) - 21) // 48:
            raise ValueError("Invalid PhysX convex decomposition piece count.")
        offset = 21
        payloads = []
        for _ in range(count):
            if offset + 4 > len(buffer):
                raise ValueError("Truncated PhysX convex decomposition piece header.")
            size = struct.unpack_from("<I", buffer, offset)[0]
            offset += 4
            if offset + size > len(buffer):
                raise ValueError("Truncated PhysX convex decomposition piece.")
            payloads.append(buffer[offset:offset + size])
            offset += size
        if offset != len(buffer):
            raise ValueError("Unexpected bytes after the PhysX convex decomposition.")
    for payload in payloads:
        if (len(payload) < 44 or payload[:8] != b"NXS\x01CVXM"
                or payload[16:24] != b"ICE\x01CLHL"
                or struct.unpack_from("<I", payload, 8)[0] != 14
                or struct.unpack_from("<I", payload, 24)[0] != 9):
            raise ValueError("Unsupported PhysX convex stream header or version.")
        count = struct.unpack_from("<I", payload, 28)[0]
        if count < 4 or 44 + count * 12 > len(payload):
            raise ValueError("Invalid PhysX convex stream vertex count.")
        points = np.frombuffer(payload, dtype="<f4", count=3 * count, offset=44).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError("PhysX convex stream contains nonfinite vertices.")
        yield points


def _convex_faces(points):
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    triangles = points[faces]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    reversed_winding = np.sum(normal * hull.equations[:, :3], axis=1) < 0.0
    faces[reversed_winding] = faces[reversed_winding][:, [0, 2, 1]]
    return faces.astype(np.int32, copy=False)


def _parts(body, asset, cache, usd, usd_geom, usd_physics):
    world = np.asarray(cache.GetLocalToWorldTransform(body)).T
    body_from_world = np.linalg.inv(_rigid_body_transform(world))
    upright = _YCB_UPRIGHT if asset.startswith("ycb_") else np.eye(3)
    result = []
    for prim in usd.PrimRange(body, usd.TraverseInstanceProxies()):
        if not prim.HasAPI(usd_physics.CollisionAPI):
            continue
        if usd_physics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        transform = body_from_world @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        linear = upright @ transform[:3, :3]
        shift = upright @ transform[:3, 3]
        if prim.IsA(usd_geom.Mesh):
            mesh = usd_geom.Mesh(prim)
            raw = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            mode = str(usd_physics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
            if mode not in {"convexHull", "convexDecomposition"}:
                raise ValueError(f"Unsupported mesh collision approximation {mode!r} at {prim.GetPath()}.")
            triangles = _triangulate(mesh)
            left_handed = mesh.GetOrientationAttr().Get() == usd_geom.Tokens.leftHanded
        elif prim.IsA(usd_geom.Cube):
            half_size = 0.5 * usd_geom.Cube(prim).GetSizeAttr().Get()
            raw = np.array(list(product((-half_size, half_size), repeat=3)))
            mode, triangles, left_handed = "cube", _BOX_TRIANGLES, False
        else:
            raise ValueError(f"Unsupported collider prim {prim.GetTypeName()} at {prim.GetPath()}.")
        if len(raw) < 4 or not np.isfinite(raw).all() or triangles.min() < 0 or triangles.max() >= len(raw):
            raise ValueError(f"Unusable collision mesh at {prim.GetPath()}.")
        if left_handed != (np.linalg.det(linear) < 0):
            triangles = triangles[:, [0, 2, 1]]
        cooked = []
        if mode != "cube":
            buffer_attr = prim.GetAttribute(f"physxCookedData:{mode}:buffer")
            if buffer_attr and buffer_attr.Get() is not None:
                for points in _cooked_hull_vertices(bytes(buffer_attr.Get()), mode):
                    points = points @ linear.T + shift
                    cooked.append((points, _convex_faces(points)))
        result.append((prim, raw @ linear.T + shift, triangles, mode, cooked))
    if not result:
        raise ValueError(f"No enabled colliders found at {body.GetPath()}.")
    return result


def export_collider_catalog(stage_path, layout_assets_path, output_path, *, body_paths=None):
    """Export individual collider meshes in canonical upright, OBB-centered metres.

    The flattened body library keeps the native scene's numeric transforms.
    Its newly created layer may have fallback USD units of 0.01, so this
    function instead checks measured asset bounds against the layout's known
    metric bounds. An authored convex hull is reconstructed when loading;
    convex decomposition stores raw triangles and does not invent cooked
    PhysX component hulls.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage_path, layout_assets_path, output_path = map(Path, (stage_path, layout_assets_path, output_path))
    data = json.loads(layout_assets_path.read_text(encoding="utf-8"))
    references = {obj["name"]: obj for obj in data["geometries"] if obj["name"] == obj["asset_name"]}
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise ValueError(f"Cannot open archived collider stage {stage_path}.")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    if body_paths is None:
        matches = _body_paths(stage, Usd, UsdPhysics)
        if set(matches) != set(references):
            raise ValueError(f"Body library does not match the layout asset types: {set(matches) ^ set(references)}.")
    else:
        if set(body_paths) != set(references):
            raise ValueError("Explicit body paths must cover exactly the layout asset types.")
        matches = {name: [body_path] for name, body_path in body_paths.items()}
    manifest = {
        "schema_version": 1,
        "units": "m",
        "coordinate_frame": "canonical_upright_obb_center",
        "source_stage_file": stage_path.name,
        "source_stage_sha256": _sha256(stage_path),
        "layout_asset_sha256": _sha256(layout_assets_path),
        "source_stage_meters_per_unit_metadata": UsdGeom.GetStageMetersPerUnit(stage),
        "assets": {},
    }
    arrays = {}
    for index, (asset, reference) in enumerate(sorted(references.items())):
        path = matches[asset][0]
        body = stage.GetPrimAtPath(path)
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Invalid rigid body for {asset!r}: {path}")
        parts = _parts(body, asset, cache, Usd, UsdGeom, UsdPhysics)
        lower = np.min([v.min(axis=0) for _, v, _, _, _ in parts], axis=0)
        upper = np.max([v.max(axis=0) for _, v, _, _, _ in parts], axis=0)
        bounds = np.stack((lower, upper))
        expected = np.array([reference["lower"], reference["upper"]])
        error = float(np.max(np.abs(bounds - expected)))
        if error > 5.0e-6:
            raise ValueError(f"Collider bounds for {asset} differ from the recorded layout by {error:.6g} m.")
        center = expected.mean(axis=0)
        entries = []
        native_entries = []
        covered = 0

        def add_mesh(key, prim, vertices, triangles, mode):
            vertices_key, triangles_key = f"{key}_vertices", f"{key}_triangles"
            arrays[vertices_key] = vertices - center
            arrays[triangles_key] = triangles
            return {
                "source_prim": str(prim.GetPath()),
                "collision_mode": mode,
                "vertices_key": vertices_key,
                "triangles_key": triangles_key,
                "vertex_count": len(vertices),
                "triangle_count": len(triangles),
            }

        for part_index, (prim, vertices, triangles, mode, cooked) in enumerate(parts):
            key = f"asset{index}_part{part_index}"
            entry = add_mesh(key, prim, vertices, triangles, mode)
            entry["runtime_cooked_mesh_available"] = mode == "cube" or bool(cooked)
            entries.append(entry)
            if mode == "cube":
                native_entries.append(entry)
            else:
                for piece, (points, faces) in enumerate(cooked):
                    native_entries.append(add_mesh(f"{key}_cooked{piece}", prim, points, faces, "cookedConvex"))
            covered += int(entry["runtime_cooked_mesh_available"])
        coverage = "complete" if covered == len(parts) else ("partial" if covered else "unavailable")
        manifest["assets"][asset] = {
            "source_prim": path,
            "matching_body_prims": matches[asset],
            "bounds_m": expected.tolist(),
            "max_source_bounds_error_m": error,
            "parts": entries,
            "cooked_parts": native_entries,
            "cooked_coverage": coverage,
        }
    arrays["manifest_json"] = np.asarray(json.dumps(manifest, sort_keys=True))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".npz", delete=False) as stream:
        pending = Path(stream.name)
    try:
        np.savez_compressed(pending, **arrays)
        os.replace(pending, output_path)
    finally:
        pending.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="Resolved USD body library.")
    parser.add_argument("--layout-assets", required=True, type=Path, help="Metric archived asset geometry JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output collider catalogue NPZ.")
    parser.add_argument("--body-paths", type=Path, help="Optional JSON map of asset names to USD body prim paths.")
    args = parser.parse_args()
    paths = json.loads(args.body_paths.read_text(encoding="utf-8")) if args.body_paths else None
    manifest = export_collider_catalog(args.stage, args.layout_assets, args.output, body_paths=paths)
    print(f"Exported {len(manifest['assets'])} assets to {args.output}")


if __name__ == "__main__":
    main()
