"""Measure labeled multiview Scenes directly from their saved HDF5 telemetry."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from multiview_geometry import recover_access_y
from multiview_path import shortest_relocation_path
from multiview_state import _quat_apply


SCENE_STATUSES = ("success", "failure", "excluded")
DISTANCES = ("displacement", "peak_displacement", "path")
METRIC_FIELDS = (
    "blocker_path_mm", "lattice_path_mm", "shortest_path_mm", "blocker_path_ratio",
    *(f"background_mean_{measure}_mm" for measure in DISTANCES),
    *(f"target_{measure}_mm" for measure in DISTANCES),
    *(f"combined_mean_{measure}_mm" for measure in DISTANCES),
)


def load_scene_index(path):
    """Group validated Scene decisions by recording name."""
    grouped = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["recording"]
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError(f"Expected a recording directory name, got {name!r}.")
            scene = int(row["scene"])
            status = row["status"]
            if scene < 0 or status not in SCENE_STATUSES or scene in grouped[name]:
                raise ValueError(f"Invalid or duplicate Scene {name}/{scene} ({status}).")
            arrival = row["arrival_frame"]
            if status == "success":
                if not arrival or int(arrival) < 0:
                    raise ValueError(f"Success needs a first arrival frame for {name}/{scene}.")
            elif arrival:
                raise ValueError(f"Only a success should have an arrival frame for {name}/{scene}.")
            grouped[name][scene] = (status, int(arrival) if arrival else None)
    if not grouped:
        raise ValueError("Scene index is empty.")
    return grouped


def measure_motion(centers, initial):
    """Return per-object displacement, maximum displacement and path length."""
    trajectory = np.concatenate((initial[None], centers), axis=0)
    from_reset = np.linalg.norm(trajectory - initial, axis=-1)
    step_distance = np.linalg.norm(np.diff(trajectory, axis=0), axis=-1)
    return dict(zip(DISTANCES, (from_reset[-1], from_reset.max(axis=0), step_distance.sum(axis=0))))


def reset_geometry(h5, frame, object_ids):
    """Restore the exact recorded reset OBB or recenter the legacy first OBB."""
    origin = h5["env_origin_w"][frame].astype(float)
    initial = h5["object_initial_obb_center_w"][frame, object_ids].astype(float) + origin
    corners = h5["object_obb_corners_w"][frame, object_ids].astype(float)
    sizes = np.linalg.norm(corners[:, [4, 2, 1]] - corners[:, :1], axis=-1)
    if "object_initial_obb_rotation_w" not in h5:
        centers = h5["object_obb_center_w"][frame, object_ids].astype(float)
        return initial, corners + (initial - centers)[:, None], sizes
    rotation = h5["object_initial_obb_rotation_w"][frame, object_ids].astype(float)
    rotation /= np.linalg.norm(rotation, axis=-1, keepdims=True)
    signs = np.asarray(list(np.ndindex(2, 2, 2)), dtype=float) - .5
    centered_corners = sizes[:, None] * signs
    return initial, initial[:, None] + _quat_apply(rotation[:, None], centered_corners), sizes


def measure_success(h5, scene, arrival):
    """Use the marked first successful episode and its first arrival frame."""
    first = scene["first_frame"]
    if not scene["encoding_complete"] or not 0 <= arrival < scene["frame_count"]:
        raise ValueError("Success frame must lie in a completed Scene.")
    end = first + arrival + 1
    episode = h5["episode_index"][end - 1].item()
    start = end - h5["episode_step"][end - 1].item()
    if (
        start < first or start >= end or h5["episode_step"][start] != 1
        or not np.all(h5["episode_index"][start:end] == episode)
        or not np.array_equal(h5["scene_frame_index"][start:end], np.arange(start - first, arrival + 1))
    ):
        raise ValueError("Cannot identify an uninterrupted episode up to the marked arrival.")
    active = h5["object_active"][start]
    ids = np.flatnonzero(active)
    if not np.all(h5["object_active"][start:end] == active):
        raise ValueError("Active object set changed within the episode.")
    is_blocker = h5["object_blocker"][start, ids]
    is_target = h5["object_target"][start, ids]
    if np.count_nonzero(is_blocker) != 1 or np.count_nonzero(is_target) != 1 or (is_blocker & is_target).any():
        raise ValueError("Expected distinct, active Blocker and Target roles.")
    blocker = int(np.flatnonzero(is_blocker)[0])
    target = int(np.flatnonzero(is_target)[0])
    non_blocker = ~is_blocker
    background = non_blocker & ~is_target

    reset_xy = (h5["object_initial_obb_center_w"][start, ids, :2] + h5["env_origin_w"][start, :2]).astype(float)
    center_xy = h5["object_obb_center_w"][start:end, ids, :2].astype(float)
    if not np.isfinite(reset_xy).all() or not np.isfinite(center_xy).all():
        raise ValueError("Pose history for an active object contains missing values.")
    motion = measure_motion(center_xy, reset_xy)
    result = dict(
        episode_index=episode,
        background_count=int(background.sum()),
        blocker_path_mm=float(motion["path"][blocker] * 1000),
    )
    for measure, values in motion.items():
        result[f"background_mean_{measure}_mm"] = float(values[background].mean() * 1000) if background.any() else None
        result[f"target_{measure}_mm"] = float(values[target] * 1000)
        result[f"combined_mean_{measure}_mm"] = float(values[non_blocker].mean() * 1000)
    return result, ids, blocker, target


def reference_geometry(h5, scene, volume, ids, blocker, target):
    """Read recorded geometry and recover only observable legacy Access bounds."""
    first = scene["first_frame"]
    initial, corners, sizes = reset_geometry(h5, first, ids)
    if not np.isfinite(corners).all() or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Initial OBB geometry for an active object is unavailable.")
    shelf = (*volume["x_range"], *volume["y_range"])
    if "access_region_xy_w" in h5:
        access_y = tuple(map(float, h5["access_region_xy_w"][first, 2:]))
        source = "recorded"
    else:
        end = first + scene["frame_count"]
        access_y, status = recover_access_y(
            h5["object_obb_corners_w"][first:end, ids[blocker], :, :2],
            h5["task_blocker_overlap_m2"][first:end],
            (shelf[0], shelf[1] - .015),
            corners[target, :, :2], shelf[2:],
        )
        source = f"legacy_{status}"
    return initial, corners, sizes, shelf, access_y, source


def measure_reference(h5, scene, volume, ids, blocker, target, grid_step, yaw_step_deg, *, goal_margin_m=0.003):
    initial, corners, sizes, shelf, access_y, source = reference_geometry(h5, scene, volume, ids, blocker, target)
    initial_obb = "recorded" if "object_initial_obb_rotation_w" in h5 else "legacy_first_frame"
    result = dict(access_source=source, initial_obb_source=initial_obb, reference_status=source)
    if access_y is None:
        return result, None
    blocker_x = corners[blocker, 4, :2] - corners[blocker, 0, :2]
    yaw = float(np.arctan2(blocker_x[1], blocker_x[0]))
    obstacles = [obj[:, :2] for index, obj in enumerate(corners) if index != blocker]
    plan = shortest_relocation_path(
        initial[blocker, :2], yaw, sizes[blocker, :2], shelf, access_y, obstacles,
        grid_step=grid_step, yaw_step_deg=yaw_step_deg, goal_margin=goal_margin_m,
    )
    result["reference_status"] = plan.status
    result["reference_grid_mm"] = plan.grid_step_m * 1000
    result["reference_yaw_step_deg"] = plan.yaw_step_deg
    if plan.length_m is not None:
        result["lattice_path_mm"] = float(plan.lattice_length_m * 1000)
        result["shortest_path_mm"] = float(plan.length_m * 1000)
        if plan.length_m == 0:
            result["reference_status"] = "zero_length_reference"
    return result, plan if plan.length_m is not None else None


def evaluate(recordings, index, *, grid_step, yaw_step_deg, goal_margin_m=0.003):
    rows, paths = [], {}
    for name, labels in index.items():
        location = recordings / name
        manifest = json.loads((location / "metadata.json").read_text(encoding="utf-8"))
        if not manifest["complete"]:
            raise ValueError(f"Recording is still incomplete: {location}")
        cameras = manifest["cameras"]
        recorded_scenes = {int(item["scene_generation"]): item for item in cameras["scenes"]}
        volume = cameras["top_working_volume"]
        with h5py.File(location / "telemetry.h5", "r") as h5:
            for scene_id, (status, arrival) in labels.items():
                scene = recorded_scenes[scene_id]
                if not scene["encoding_complete"]:
                    raise ValueError(f"Selected Scene is incomplete: {location}/{scene['directory']}")
                row = dict(recording=name, seed=manifest["seed"], scene=scene_id, status=status, arrival_frame=arrival)
                if status == "success":
                    motion, ids, blocker, target = measure_success(h5, scene, arrival)
                    reference, plan = measure_reference(
                        h5, scene, volume, ids, blocker, target, grid_step, yaw_step_deg, goal_margin_m=goal_margin_m,
                    )
                    row.update(motion, **reference)
                    if row.get("shortest_path_mm", 0) > 0:
                        row["blocker_path_ratio"] = row["blocker_path_mm"] / row["shortest_path_mm"]
                    if plan is not None:
                        paths[f"{name}/{scene['directory']}"] = plan
                rows.append(row)
    return rows, paths


def summarize(rows):
    counts = {status: sum(row["status"] == status for row in rows) for status in SCENE_STATUSES}
    valid = counts["success"] + counts["failure"]
    summary = dict(
        counts=counts, scene_count=valid, success_rate=counts["success"] / valid if valid else None,
        successful_scene_metrics={},
    )
    successful = [row for row in rows if row["status"] == "success"]
    for field in METRIC_FIELDS:
        values = np.array([row[field] for row in successful if row.get(field) is not None])
        summary["successful_scene_metrics"][field] = dict(
            count=len(values), mean=float(values.mean()) if len(values) else None,
            median=float(np.median(values)) if len(values) else None,
        )
    summary["reference_status_counts"] = {
        status: sum(row["reference_status"] == status for row in successful)
        for status in sorted({row["reference_status"] for row in successful})
    }
    return summary


def write_results(directory, rows, paths, *, grid_step, yaw_step_deg, goal_margin_m=0.003):
    directory.mkdir(parents=True, exist_ok=False)
    fields = (
        "recording", "seed", "scene", "status", "arrival_frame", "episode_index", "background_count",
        "reference_status", "reference_grid_mm", "reference_yaw_step_deg", "access_source", "initial_obb_source",
        *METRIC_FIELDS,
    )
    with (directory / "scenes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    params = dict(grid_step_m=grid_step, yaw_step_deg=yaw_step_deg, goal_margin_m=goal_margin_m,
                  refinement="collision-checked shortcuts and quadratic Bezier curves")
    summary["reference_planner"] = params
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    geometry = dict(
        planner=params, pose_order=["x_m", "y_m", "yaw_rad"],
        paths={key: plan.poses.tolist() for key, plan in paths.items()},
        segment_controls={key: [segment.tolist() for segment in plan.segments] for key, plan in paths.items()},
    )
    (directory / "reference_paths.json").write_text(json.dumps(geometry, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True, help="Directory containing multiview recordings.")
    parser.add_argument("--scene-index", type=Path, required=True, help="CSV with recording, scene, status, arrival_frame.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for metrics and reference paths.")
    parser.add_argument("--grid-mm", type=float, default=5.0, help="XY resolution of the reference planner.")
    parser.add_argument("--yaw-deg", type=float, default=10.0, help="Yaw resolution of the reference planner.")
    parser.add_argument("--goal-margin-mm", type=float, default=3.0, help="Extra gap at the reference path endpoint.")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    grid_step = args.grid_mm * .001
    if not np.isfinite(grid_step) or grid_step <= 0 or not np.isfinite(args.yaw_deg) or not 0 < args.yaw_deg <= 90:
        parser.error("The XY step must be positive and the yaw step must be in (0, 90].")
    if not np.isfinite(args.goal_margin_mm) or args.goal_margin_mm < 0:
        parser.error("The reference goal margin must be finite and nonnegative.")
    index = load_scene_index(args.scene_index)
    planner = dict(grid_step=grid_step, yaw_step_deg=args.yaw_deg, goal_margin_m=args.goal_margin_mm * .001)
    rows, paths = evaluate(args.recordings, index, **planner)
    print(json.dumps(write_results(args.output_dir, rows, paths, **planner), indent=2))


if __name__ == "__main__":
    main()
