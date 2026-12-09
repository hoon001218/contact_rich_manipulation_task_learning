"""Check object collider intersections at every saved multi-view frame on CPU."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import hppfcl
import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_multiview_archive import _open_recording, _read_cache, _write_json
from multiview_mesh_intersection import (
    intersection_at_transforms,
    load_collider_assets,
    prepare_collider_pose,
)


KINDS = ("confirmed_overlap", "possible_overlap")


def _evaluate_scene(h5, scene, metadata, colliders, min_depth_m):
    first, count = int(scene["first_frame"]), int(scene["frame_count"])
    frames = slice(first, first + count)
    numbers = h5["scene_frame_index"][frames]
    if not np.array_equal(numbers, np.arange(count)):
        raise ValueError(f"Invalid frame indices for Scene {scene['scene_generation']}.")
    active = h5["object_active"][frames]
    ids = np.flatnonzero(active.any(axis=0))
    names = [metadata["telemetry"]["object_names"][i] for i in ids]
    assets = [colliders.get(name, colliders.get(name.split("_copy_", 1)[0])) for name in names]
    missing = [name for name, asset in zip(names, assets) if asset is None]
    active = active[:, ids]
    corners = h5["object_obb_corners_w"][frames][:, ids]
    center = h5["object_obb_center_w"][frames][:, ids]
    quat = h5["object_obb_rotation_w"][frames][:, ids].astype(float)
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    roles = np.full(len(ids), "background", dtype=object)
    roles[h5["object_target"][frames][:, ids].any(axis=0)] = "target"
    roles[h5["object_blocker"][frames][:, ids].any(axis=0)] = "blocker"

    valid = h5["object_obb_valid"][frames][:, ids]
    valid &= np.isfinite(corners).all(axis=(2, 3)) & np.isfinite(center).all(axis=2)
    valid &= np.abs(np.linalg.norm(quat, axis=2) - 1.0) < .01
    available = active & valid & np.array([asset is not None for asset in assets], dtype=bool)
    local_bounds = []
    for asset in assets:
        vertices = np.concatenate([piece.vertices for piece in asset.pieces]) if asset else np.zeros((1, 3))
        local_bounds.append((vertices.min(axis=0), vertices.max(axis=0)))
    bounds = np.asarray(local_bounds).reshape(len(ids), 2, 3)
    matrices = np.zeros((count, len(ids), 3, 3))
    matrices[available] = Rotation.from_quat(quat[available][:, [1, 2, 3, 0]]).as_matrix()
    world_center = np.einsum("fnij,nj->fni", matrices, bounds.mean(axis=1)) + center
    world_extent = np.einsum("fnij,nj->fni", np.abs(matrices), (bounds[:, 1] - bounds[:, 0]) * .5)
    lower, upper = world_center - world_extent, world_center + world_extent
    left, right = np.triu_indices(len(ids), k=1)
    candidates = available[:, left] & available[:, right]
    candidates &= (np.minimum(upper[:, left], upper[:, right]) >
                   np.maximum(lower[:, left], lower[:, right])).all(axis=2)

    intervals = []
    previous = {}
    counts = Counter()
    for frame in np.flatnonzero(candidates.any(axis=1)):
        indices = np.flatnonzero(candidates[frame])
        selected = np.unique(np.concatenate((left[indices], right[indices])))
        transforms = {
            i: prepare_collider_pose(assets[i], matrices[frame, i], center[frame, i])
            for i in selected
        }
        episode, step = int(episodes[frame]), int(steps[frame])
        for i, j in zip(left[indices], right[indices]):
            hit = intersection_at_transforms(assets[i], transforms[i], assets[j], transforms[j],
                                             tolerance_m=min_depth_m)
            counts[hit.status] += 1
            if hit.status not in KINDS:
                continue
            depth_mm = -float(hit.signed_distance_m) * 1e3
            key = episode, int(i), int(j), hit.status
            event = previous.get(key)
            if event is None or event["last_frame"] + 1 != frame:
                event = dict(kind=hit.status, episode_index=episode, role_a=roles[i], role_b=roles[j],
                             object_a=names[i], object_b=names[j], first_frame=int(frame),
                             last_frame=int(frame), peak_frame=int(frame), peak_depth_mm=0.,
                             first_step=step, last_step=step, samples_mm=[])
                intervals.append(event)
                previous[key] = event
            event["last_frame"], event["last_step"] = int(frame), step
            event["samples_mm"].append(depth_mm)
            if depth_mm > event["peak_depth_mm"]:
                event.update(peak_frame=int(frame), peak_depth_mm=depth_mm,
                             piece_a=hit.piece_a, piece_b=hit.piece_b)
    return dict(frames=count, counts=dict(counts), missing_colliders=missing,
                invalid_object_poses=int((active & ~valid).sum()), intervals=intervals,
                tested_pair_frames=int(candidates.sum()))


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_outcomes(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            (row["recording"], int(row["scene"])): row
            for row in csv.DictReader(stream)
        }


def _report_event(event, outcome):
    arrival = outcome.get("arrival_frame")
    if not arrival or int(outcome["episode_index"]) != event["episode_index"]:
        return dict(arrival_frame=None, overlap_frames_through_arrival=0, peak_mm_through_arrival=None)
    arrival = int(arrival)
    depths = event["samples_mm"][:max(0, arrival + 1 - event["first_frame"])]
    return dict(arrival_frame=arrival, overlap_frames_through_arrival=len(depths),
                peak_mm_through_arrival=max(depths, default=None))


def run(recordings, collider_path, output, cache, outcomes_path, min_depth_mm):
    colliders = load_collider_assets(collider_path)
    with np.load(collider_path, allow_pickle=False) as archive:
        manifest = json.loads(archive["manifest_json"].item())
    digest = hashlib.blake2b(digest_size=16)
    digest.update(hppfcl.__version__.encode())
    for path in (collider_path, Path(__file__), Path(__file__).with_name("multiview_mesh_intersection.py")):
        digest.update(path.read_bytes())
    signature = digest.hexdigest()
    outcomes = _read_outcomes(outcomes_path)
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    rows, events, pending = [], [], []
    pair_frame_status = Counter()
    hits = 0
    started = time.perf_counter()
    for info in sorted(recordings.glob("*/metadata.json")):
        if not (info.parent / "telemetry.h5").is_file():
            continue
        try:
            with _open_recording(info.parent) as (h5, metadata, identity):
                for scene in metadata["cameras"]["scenes"]:
                    if not scene["encoding_complete"] or scene["frame_count"] != metadata["steps_per_scene"]:
                        continue
                    key = info.parent.name, int(scene["scene_generation"])
                    uid = dict(recording=key[0], seed=metadata["seed"], scene=key[1])
                    content = json.dumps((signature, key, identity, scene, min_depth_mm), sort_keys=True).encode()
                    file = cache / f"mesh-{hashlib.blake2b(content, digest_size=18).hexdigest()}.json"
                    result = _read_cache(file)
                    if result is None:
                        result = _evaluate_scene(h5, scene, metadata, colliders, min_depth_mm * .001)
                        _write_json(file, result)
                    else:
                        hits += 1
                    outcome = outcomes.get(key, {})
                    counts = Counter(e["kind"] for e in result["intervals"])
                    pair_frame_status.update(result["counts"])
                    rows.append({**uid, "frames": result["frames"], "tested_pair_frames": result["tested_pair_frames"],
                                 "invalid_object_poses": result["invalid_object_poses"],
                                 "missing_colliders": result["missing_colliders"], "outcome": outcome.get("status"),
                                 **{kind: counts[kind] for kind in KINDS}})
                    events.extend(
                        {**uid, "outcome": outcome.get("status"), **event, **_report_event(event, outcome)}
                        for event in result["intervals"]
                    )
                print(f'{info.parent.name} (seed {metadata["seed"]}): {len(rows)} scenes inspected', flush=True)
        except BlockingIOError:
            pending.append(info.parent.name)
    if not rows:
        raise ValueError("No complete recorded scenes available for mesh inspection.")

    summary = {
        "scenes": len(rows), "frames": sum(row["frames"] for row in rows),
        "tested_pair_frames": sum(row["tested_pair_frames"] for row in rows),
        "scene_cache_hits": hits, "pending_recordings": pending, "seconds": time.perf_counter() - started,
        "minimum_depth_mm": min_depth_mm, "asset_archive": str(collider_path.resolve()),
        "asset_parts_by_mode": {name: dict(Counter(piece.mode for piece in asset.pieces))
                                for name, asset in colliders.items()},
        "source_usd_sha256": manifest.get("source_stage_sha256"),
        "pair_frame_status": dict(pair_frame_status),
        "scenes_missing_colliders": sum(bool(row["missing_colliders"]) for row in rows),
        "scenes_with_invalid_poses": sum(bool(row["invalid_object_poses"]) for row in rows),
    }
    for kind in KINDS:
        selected = [event for event in events if event["kind"] == kind]
        summary[kind] = dict(intervals=len(selected),
                             scenes=len({(e["recording"], e["scene"]) for e in selected}),
                             peak_depth_mm=max((e["peak_depth_mm"] for e in selected), default=None),
                             scenes_through_first_arrival=len({
                                 (e["recording"], e["scene"]) for e in selected if e["overlap_frames_through_arrival"]
                             }))
    events.sort(key=lambda event: (event["kind"], -event["peak_depth_mm"], event["seed"], event["scene"]))
    _write_json(output / "mesh_overlap_summary.json", summary)
    _write_json(output / "mesh_overlap_events.json", events)
    _write_csv(output / "mesh_overlap_scenes.csv", rows, list(rows[0]))
    fields = ("recording", "seed", "scene", "outcome", "episode_index", "kind", "object_a", "role_a",
              "object_b", "role_b", "piece_a", "piece_b", "first_frame", "last_frame", "first_step",
              "last_step", "peak_frame", "peak_depth_mm", "arrival_frame", "overlap_frames_through_arrival",
              "peak_mm_through_arrival")
    _write_csv(output / "mesh_overlap_events.csv", events, fields)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--colliders", type=Path, required=True, help="Exported USD collider archive (.npz).")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--outcomes", type=Path, help="Scene results CSV for distinguishing pre/post-arrival events.")
    parser.add_argument("--min-depth-mm", type=float, default=.1, help="Minimum depth to report in the diagnostic.")
    args = parser.parse_args()
    if not np.isfinite(args.min_depth_mm) or args.min_depth_mm <= 0:
        parser.error("--min-depth-mm must be finite and positive.")
    output = args.output_dir or args.recordings / "evaluation_metrics_qc_latest"
    cache = args.cache_dir or args.recordings / ".multiview_assessment_cache"
    outcomes = args.outcomes or args.recordings / "evaluation_metrics_qc_latest" / "scenes.csv"
    if args.outcomes is not None and not outcomes.is_file():
        parser.error(f"Missing outcomes file {outcomes}.")
    summary = run(args.recordings, args.colliders, output, cache,
                  outcomes if outcomes.is_file() else None, args.min_depth_mm)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
