"""Fast footprint measurements and validated legacy reset reconstruction."""

from __future__ import annotations

import ast
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from evaluate_multiview_metrics import reset_geometry

NATIVE_SOURCE = Path(__file__).with_suffix(".cpp")
_DEFAULT_ASSETS = Path("outputs/contact_manipulation_symmetric/layout_curriculum/layout_assets.json")
DEFAULT_LAYOUT_SOURCE = Path(__file__).resolve().parents[1] / "contact_manipulation_symmetric/placement/sampling.py"
DEFAULT_ASSETS = Path(__file__).resolve().parents[3] / _DEFAULT_ASSETS


class FootprintGeometry:
    """Compile the two measurement kernels once per source version."""

    def __init__(self, cache):
        digest = hashlib.sha256(NATIVE_SOURCE.read_bytes()).hexdigest()[:16]
        library = cache / f"footprints-{digest}.so"
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                pending = Path(work) / library.name
                subprocess.run(
                    ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", str(NATIVE_SOURCE), "-o", str(pending)],
                    check=True,
                )
                os.replace(pending, library)
        dll = ctypes.CDLL(str(library))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        dll.access_overlaps.argtypes = [ctypes.c_int, f64, *([ctypes.c_double] * 4), f64]
        dll.access_overlaps.restype = None
        dll.frame_geometry.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, f64, f64, f64]
        dll.frame_geometry.restype = None
        self._library = dll

    def overlap(self, corners, access):
        corners = np.ascontiguousarray(corners, dtype=np.float64)
        result = np.empty(len(corners), dtype=np.float64)
        self._library.access_overlaps(len(corners), corners, *access, result)
        return result

    def measure(self, corners, blocker, reset):
        corners = np.ascontiguousarray(corners, dtype=np.float64)
        result = np.empty((len(corners), 3), dtype=np.float64)
        self._library.frame_geometry(
            *corners.shape[:2], blocker, corners, np.ascontiguousarray(reset, dtype=np.float64), result,
        )
        return result


def _legacy_layout_module(source):
    """Load the pure sequential planner without importing Kit or Warp."""
    wanted = {"SequentialSceneGenerator", "object_spawn_height", "_episode_seed", "background_object_count"}
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    definitions = []
    for node in tree.body:
        name = getattr(node, "name", "")
        if name in wanted or name.startswith("_sequential_"):
            definitions.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_SEQUENTIAL_EPS" for target in node.targets
        ):
            definitions.append(node)
    scope = dict(np=np, math=math, random=random, copy=copy, MIN_ACTIVE_OBJECTS=15, MAX_ACTIVE_OBJECTS=15)
    if source == DEFAULT_LAYOUT_SOURCE:
        rules = ast.parse(source.with_name("rules.py").read_text(encoding="utf-8"))
        definitions.extend(node for node in rules.body if getattr(node, "name", "") == "background_object_count")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), scope)
    return scope


class ArchivedLayout:
    """Resolve reset OBBs and the initial Access rectangle from telemetry or replay."""

    def __init__(self, assets_path, legacy_source):
        data = json.loads(assets_path.read_text(encoding="utf-8"))
        self.assets = data["geometries"]
        self._rules = data["rules"]
        self._legacy_source = legacy_source
        self._layout = None

    def scene(self, h5, scene, metadata, ids, target):
        first = scene["first_frame"]
        initial, corners, sizes = reset_geometry(h5, first, ids)
        volume = metadata["cameras"]["top_working_volume"]
        shelf = (*volume["x_range"], *volume["y_range"])
        if "access_region_xy_w" in h5 and "object_initial_obb_rotation_w" in h5:
            access = h5["access_region_xy_w"][first].astype(float)
            return initial, corners, sizes, shelf, access, "recorded"

        if self._layout is None:
            self._layout = _legacy_layout_module(self._legacy_source)
        seed = self._layout["_episode_seed"](metadata["seed"], 0, int(scene["scene_generation"]))
        builder = self._layout["SequentialSceneGenerator"](self.assets, self._rules, seed=seed, capture_snapshots=False)
        for name in ("step1_target", "step2_place_target", "step3_clearance", "step4_blocker",
                     "step5_place_blocker", "step6_pockets", "step7_background"):
            getattr(builder, name)()
        state = builder.state
        center = np.asarray([state["positions"][index][:2] for index in ids]) if set(state["active_ids"]) == set(ids) else None
        if center is None or ids[target] != builder.target or not np.allclose(center, initial[:, :2], rtol=0, atol=2e-6):
            raise ValueError(f"Legacy layout does not match recorded reset geometry for seed {metadata['seed']}, {scene['directory']}.")
        corners = sizes[:, None, :] * (np.asarray(list(np.ndindex(2, 2, 2))) - .5)
        yaw = np.asarray([state["yaws"][index] for index in ids])[:, None]
        x, y = corners[..., :2].transpose(2, 0, 1).copy()
        corners[..., 0] = x * np.cos(yaw) - y * np.sin(yaw)
        corners[..., 1] = x * np.sin(yaw) + y * np.cos(yaw)
        return initial, corners + initial[:, None], sizes, shelf, (shelf[0], *state["clearance"][1:]), "seed_replay"
