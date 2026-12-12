"""Collect CPU-only regression inputs from the 324 original multiview evaluations.

Run this script from the repository with the Isaac Lab Python environment. It does
not start Kit. Archive inputs are read from --root and the reset asset catalogue.
The NPZ stores geometry in metres. For each (recording, scene) it includes

* archive_reset: a reconstructed initial OBB from the evaluation's recorded
  pose or verified legacy seed replay, with the offline area for comparison.
* archive_motion: all recorded post-step corners. frame is zero-based within a
  scene and h5_frame is the row in telemetry.h5. Both are -1 for reset inputs.
* archive_perturbed: the ten independently labelled sensitivity reproductions,
  with small float32 changes to YCB upright quaternions taken from the prior
  perturbation CSV. These are synthetic inputs, not measured GPU reset bits.

With --sweep-only, sweep each quaternion component over nine small perturbations
and keep each distinct set of projected corners just once per scene.

logged_inferred_mm2 recovers the archived denominator from the first policy
frame (overlap / (1 - quality)). This is a diagnostic, not a reference area.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from test_mdp import task  # Load the task's quaternion helpers without Kit.

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
from multiview_offline_geometry import ArchivedLayout, DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE, _legacy_layout_module

DEFAULT_ROOT = (REPO / "test_logs/base_computer/contact_manipulation_symmetric"
                / "2026-11-19_18-49-12/videos/multiview")
DEFAULT_OUTPUT = REPO / "outputs/contact_manipulation_symmetric/hull_validation/archive.npz"
PERTURBATIONS = Path(__file__).parent / "fixtures/hull_perturbations.csv"


def perturbed_obb(catalog, layout, seed, scene, row, delta=None):
    """Replay the prior float32 reset perturbation without rerunning the search."""
    rng_seed = layout["_episode_seed"](seed, 0, scene)
    builder = layout["SequentialSceneGenerator"](
        catalog["geometries"], catalog["rules"], seed=rng_seed, capture_snapshots=False,
    )
    builder.step1_target()
    builder.step2_place_target()
    builder.step3_clearance()
    builder.step4_blocker()
    builder.step5_place_blocker()
    obj = builder.blocker
    asset = catalog["geometries"][obj]
    if not row["blocker"].startswith("ycb_") or asset["asset_name"] != row["blocker"]:
        raise ValueError(f"Perturbation needs its original YCB asset at {seed}/{scene}.")
    lo, hi = (torch.tensor(asset[key], dtype=torch.float32) for key in ("lower", "upper"))
    center = (hi + lo) * .5
    signs = torch.tensor(list(np.ndindex(2, 2, 2)), dtype=torch.float32) * 2. - 1.
    local = center + (hi - lo) * .5 * signs
    center[2] = 0.0
    half_angle = np.float32(builder.state["yaws"][obj] * .5)
    yaw = torch.tensor([np.cos(half_angle), 0., 0., np.sin(half_angle)], dtype=torch.float32)
    upright = torch.tensor([.5**.5, -(.5**.5), 0., 0.], dtype=torch.float32)
    if delta is None:
        delta = torch.tensor([float(row["delta_" + k]) for k in "wxyz"], dtype=torch.float32)
    pos = torch.tensor(builder.state["positions"][obj], dtype=torch.float32) - task.quat_apply(yaw, center)
    pose = torch.cat([pos.expand(*delta.shape[:-1], 3), task.quat_mul(yaw, upright) + delta], -1)
    _, corners, _ = task.object_geometry(pose, center, local.expand(*delta.shape[:-1], 8, 3), upright)
    return corners.numpy(), np.array([catalog["rules"]["x_range"][0], *builder.state["clearance"][1:]])


def sweep(assets, output):
    """Stress the archived upright configurations without loading video or telemetry."""
    legacy = _legacy_layout_module(DEFAULT_LAYOUT_SOURCE)
    catalog = json.loads(assets.read_text())
    catalog["rules"]["spawn_height_offset"] = 0.0001
    offsets = torch.arange(-4, 5, dtype=torch.float32) * 2.**-25
    delta = torch.cartesian_prod(*[offsets] * 4)
    arrays = defaultdict(list)
    with PERTURBATIONS.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed, sid = int(row["seed"]), int(row["scene"])
            corners, rect = perturbed_obb(catalog, legacy, seed, sid, row, delta)
            _, idx = np.unique(corners[..., :2], axis=0, return_index=True)
            arrays["corners"].append(corners[idx])
            arrays["region"].append(np.broadcast_to(rect.astype(np.float32), (len(idx), 4)))
            arrays["group"].append(np.repeat(f"{seed}_{sid:04}", len(idx)))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{key: np.concatenate(values) for key, values in arrays.items()})
    print(output, sum(map(len, arrays["corners"])), "distinct XY inputs")


def prepare(root, assets, output):
    discussion = root / "evaluation_discussion"
    with (discussion / "scene_comparisons.csv").open(newline="") as stream:
        records = defaultdict(list)
        for row in csv.DictReader(stream):
            records[row["recording"]].append(row)
    with PERTURBATIONS.open(newline="") as stream:
        perturbations = {(int(row["seed"]), int(row["scene"])): row for row in csv.DictReader(stream)}
    legacy = _legacy_layout_module(DEFAULT_LAYOUT_SOURCE)
    archive = ArchivedLayout(assets, DEFAULT_LAYOUT_SOURCE)
    catalog = json.loads(assets.read_text())
    # The asset export uses a 1 mm spawn gap. This archived run used 0.1 mm.
    catalog["rules"]["spawn_height_offset"] = 0.0001
    arrays = defaultdict(list)
    seen = set()
    for recording, rows in records.items():
        metadata = json.loads((root / recording / "metadata.json").read_text())
        scenes = {int(scene["scene_generation"]): scene for scene in metadata["cameras"]["scenes"]}
        with h5py.File(root / recording / "telemetry.h5") as h5:
            for row in rows:
                seed, sid = int(row["seed"]), int(row["scene"])
                scene = scenes[sid]
                if (seed, sid) in seen or metadata["seed"] != seed or not scene["encoding_complete"]:
                    raise ValueError(f"Invalid archive key for {recording}/{sid}.")
                seen.add((seed, sid))
                start, n = scene["first_frame"], scene["frame_count"]
                window = slice(start, start + n)
                ids = np.flatnonzero(h5["object_active"][start])
                target, = np.flatnonzero(h5["object_target"][start, ids])
                blocker, = np.flatnonzero(h5["object_blocker"][start, ids])
                obj = ids[blocker]
                if (not np.all(h5["scene_generation"][window] == sid)
                        or not np.array_equal(h5["scene_frame_index"][window], np.arange(n))
                        or not np.all(h5["object_blocker"][window, obj] & h5["object_obb_valid"][window, obj])):
                    raise ValueError(f"Incomplete or invalid Blocker samples in {recording}/{sid}.")
                _, reset, _, _, access, source = archive.scene(h5, scene, metadata, ids, target)
                corners = h5["object_obb_corners_w"][window, obj]
                overlap = h5["task_blocker_overlap_m2"][window].astype(float) * 1.e6
                quality = float(h5["task_clearance_quality"][start])
                inferred = overlap[0] / (1 - quality) if quality != 1 else np.nan
                reference = float(row["initial_overlap_mm2"])
                regions = np.broadcast_to(access, (n + 1, 4))
                boxes = np.concatenate([reset[blocker: blocker+1], corners])
                labels = ["archive_reset"] + ["archive_motion"] * n
                if (seed, sid) in perturbations:
                    extra, rect = perturbed_obb(catalog, legacy, seed, sid, perturbations[seed, sid])
                    np.testing.assert_allclose(rect, access, atol=2.e-6, rtol=0.)
                    np.testing.assert_allclose(extra.mean(axis=0), reset[blocker].mean(axis=0), atol=2.e-6, rtol=0.)
                    regions = np.vstack([regions, rect])
                    boxes = np.concatenate([boxes, extra[None]])
                    labels.append("archive_perturbed")

                frames = np.full(len(labels), -1, dtype=np.int32)
                frames[1:n+1] = np.arange(n)
                log = np.full(len(labels), np.nan)
                log[1:n+1] = overlap
                batch = dict(
                    corners=boxes.astype(np.float32), region=regions.astype(np.float32), group=np.asarray(labels),
                    frame=frames, h5_frame=np.where(frames >= 0, frames + start, -1),
                    recorded_reference_mm2=np.where(frames < 0, reference, np.nan),
                    logged_inferred_mm2=np.where(frames < 0, inferred, np.nan), logged_overlap_mm2=log,
                    recording=recording, seed=seed, scene=sid, reset_source=source, blocker=row["blocker"],
                )
                for key, values in batch.items():
                    arrays[key].append(np.repeat(values, len(labels)) if np.isscalar(values) else values)
    result = {key: np.concatenate(parts) for key, parts in arrays.items()}
    counts = Counter(result["group"].tolist())
    if counts != {"archive_reset": 324, "archive_motion": 324 * 400, "archive_perturbed": 10}:
        raise ValueError(f"Unexpected validation sample counts {counts}")
    if not all(np.isfinite(result[key]).all() for key in ("corners", "region")):
        raise ValueError("Non-finite geometry in archive.")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    print(output, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sweep-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.sweep_only:
        sweep(args.assets, args.output or DEFAULT_OUTPUT.with_name("sensitivity.npz"))
    else:
        prepare(args.root, args.assets, args.output or DEFAULT_OUTPUT)
