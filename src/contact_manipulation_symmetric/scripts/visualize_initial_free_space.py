"""Plot the initial depth-only shelf estimate and independently check its XY coverage.

First run tests/capture_initial_space_views.py for the two archived layout sets.
Then run this file with the Isaac Lab Python environment. Physics and training
are not started. The original top-view photos are optional for the HTML report.
"""

import argparse
import base64
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from matplotlib.path import Path as Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import detect_free_space


BASE = Path(__file__).resolve().parents[3] / "outputs/contact_manipulation_symmetric"
SOURCES = {
    "sparse": "balanced_layout_seed42_20261214",
    "dense": "balanced_layout_max15_seed42_20261214",
}


def infer(path):
    """Finish every prediction without opening layout or validation data."""
    with np.load(path, allow_pickle=False) as data:
        k = data["intrinsics"]
        return {
            int(key): (depth, detect_free_space(depth, k, pose))
            for key, depth, pose in zip(data["scene"], data["depth"], data["camera_pose"], strict=True)
        }


def reference_mask(scene, grid):
    """Independent cell-center check using the saved projected collision outlines."""
    x, y = grid.centers()
    ref = np.zeros_like(x, dtype=np.uint8)
    for obj in scene["objects"]:
        polygon = np.array(obj["collision"])
        lo, hi = polygon.min(0), polygon.max(0)
        inside = (lo[0] <= x) & (x <= hi[0]) & (lo[1] <= y) & (y <= hi[1])
        inside[inside] = Polygon(polygon).contains_points(np.c_[x[inside], y[inside]])
        ref[inside] = {"neighbor": 1, "target": 2, "blocker": 3}[obj["role"]]
    return ref


def metrics(pred, ref):
    empty = ref == 0
    result = {"total_cells": ref.size, "empty_cells": int(empty.sum()), "surface_cells": int(pred.surface.sum())}
    for name, mask in (("raw", pred.candidate), ("free", pred.free)):
        true = int((mask & empty).sum())
        result[name + "_cells"] = int(mask.sum())
        result[name + "_overlap_cells"] = int(mask.sum()) - true
    return result


def encode(array):
    """Byte run lengths for a small, offline browser viewer."""
    raw = array.ravel().astype(np.uint8)
    indexes = np.flatnonzero(np.r_[True, raw[1:] != raw[:-1]])
    counts = np.diff(np.r_[indexes, raw.size])
    result = bytearray()
    for value, count in zip(raw[indexes], counts):
        while count > 255:
            result.extend((255, value))
            count -= 255
        result.extend((count, value))
    return base64.b64encode(result).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=BASE / "initial_free_space_20261214")
    parser.add_argument("--layouts", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.views / "report"
    out.mkdir(parents=True, exist_ok=True)
    predictions = {key: infer(args.views / f"{key}_vision.npz") for key in SOURCES}
    rows, pairs, arrays = [], {}, {}
    for key, source in SOURCES.items():
        directory = args.layouts / source
        archive = json.loads((directory / "scenes.json").read_text())
        for scene in archive["scenes"]:
            index = scene["generation"]
            depth, pred = predictions[key][index]
            grid = pred.grid
            if not (np.allclose(archive["bounds"], (*grid.x_range, *grid.y_range))
                    and np.isclose(archive["top"], grid.top)):
                raise ValueError("Workspace frame differs from the calibration.")
            ref = reference_mask(scene, grid)
            stats = metrics(pred, ref)
            rows.append(dict(group=key, scene=index, objects=len(scene["objects"]), **stats))
            # 0 unknown, 1 edge buffer, 2 detected free, 3 measured surface.
            labels = pred.candidate.astype(np.uint8) + pred.free + 3 * pred.surface.astype(np.uint8)
            arrays[f"{key}_{index:04d}"] = labels
            # Quantization is for display only, after inference.
            shade = np.where(depth == 2.5, 0, 1 + 254 * np.clip((depth - .735) / .4, 0., 1.))
            photo = directory / "clean" / scene["file"]
            pairs.setdefault(index, {})[key] = dict(
                n=len(scene["objects"]), depth=encode(shade), labels=encode(labels), reference=encode(ref),
                photo=os.path.relpath(photo, start=out), stats=stats,
            )
        group = [row for row in rows if row["group"] == key]
        for variant in ("raw", "free"):
            detected = sum(r[variant + "_cells"] for r in group)
            overlap = sum(r[variant + "_overlap_cells"] for r in group)
            empty = sum(r["empty_cells"] for r in group)
            print(key, variant, f"detected={detected}, overlap={overlap}, empty={empty}, "
                  f"coverage={(detected - overlap) / empty:.3%}")
    if not pairs or any(pair.keys() != SOURCES.keys() for pair in pairs.values()):
        raise ValueError("Both sets must have the same nonempty scene indices.")
    with (out / "cells.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    np.savez_compressed(out / "masks.npz", **arrays)
    page = Path(__file__).with_name("initial_free_space_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(pairs, separators=(",", ":")).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("/*__DATA__*/{}", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
