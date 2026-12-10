"""Compare saved multi-view evaluation outcomes under alternate scoring conditions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_multiview_archive import AREA_ZERO_M2, _open_recording
from evaluate_multiview_metrics import measure_motion
from multiview_geometry import convex_hull
from multiview_offline_geometry import ArchivedLayout, DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE, FootprintGeometry
from multiview_path import _clear_anchors


ACCESS_PCT = (25, 50, 75, 90, 95, 99, 100)
TIME_S = (1, 2, 4, 8)
HOLD_S = (.2, .5, 1, 2)
BACKGROUND_LIMIT_MM = (5, 10, 20, 30)
METRICS = (
    "blocker_path_mm", "target_end_mm", "target_peak_mm", "background_end_mean_mm",
    "background_peak_mean_mm", "background_peak_max_mm", "combined_end_mean_mm",
    "blocker_contact_fraction", "blocker_peak_pads", "endpoint_elapsed_s",
    "initial_overlap_mm2", "remaining_overlap_mm2",
)


def _stats(values):
    values = [value for value in values if value is not None]
    if not values:
        return dict(n=0)
    p25, p50, p75, p90 = np.percentile(values, [25, 50, 75, 90])
    return dict(n=len(values), mean=float(np.mean(values)), p25=float(p25),
                median=float(p50), p75=float(p75), p90=float(p90), maximum=float(np.max(values)))


def _prefix(mask, clean, supported, boundaries):
    result = np.zeros(len(mask), dtype=bool)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if clean[start]:
            result[start:end] = np.logical_and.accumulate(mask[start:end])
    return result & supported


def _measure_endpoint(h5, first, start, end, center, reset_xy, blocker, target, background):
    span = slice(start, end + 1)
    motion = measure_motion(center[span, :, :2].astype(float), reset_xy[start].astype(float))
    other = np.arange(center.shape[1]) != blocker
    valid = h5["tactile_blocker_valid"][first + start:first + end + 1].all(axis=1)
    pads = h5["tactile_blocker_contact"][first + start:first + end + 1][valid].sum(axis=1)
    return dict(
        blocker_path_mm=float(motion["path"][blocker] * 1000),
        target_end_mm=float(motion["displacement"][target] * 1000),
        target_peak_mm=float(motion["peak_displacement"][target] * 1000),
        background_end_mean_mm=float(motion["displacement"][background].mean() * 1000) if len(background) else None,
        background_peak_mean_mm=float(motion["peak_displacement"][background].mean() * 1000) if len(background) else None,
        background_peak_max_mm=float(motion["peak_displacement"][background].max() * 1000) if len(background) else None,
        combined_end_mean_mm=float(motion["displacement"][other].mean() * 1000),
        blocker_contact_fraction=float((pads > 0).mean()) if len(pads) else None,
        blocker_peak_pads=int(pads.max()) if len(pads) else None,
        blocker_contact_valid_fraction=float(valid.mean()),
    )


def _clearance_by_contact(h5, first, start, end, blocker_id, initial_overlap, overlap, admissible, dt):
    if initial_overlap <= 0:
        return {}
    frames = slice(first + start, first + end + 1)
    scored = slice(start, end + 1)
    valid = h5["tactile_blocker_valid"][frames]
    positive_pad = h5["tactile_blocker_contact"][frames]
    identity = h5["tactile_blocker_collection_index"][frames]
    valid &= np.where(positive_pad, identity == blocker_id, identity == -1)
    pad_count = (valid & positive_pad).sum(axis=1)
    contact = pad_count > 0
    known = valid.all(axis=1) | contact
    previous = np.r_[False, contact[:-1]]
    usable = admissible[scored]
    gains = -np.diff(np.r_[initial_overlap, overlap[scored]]) * 1.e6
    gains = np.where(usable & np.r_[True, usable[:-1]] & (gains > .05), gains, 0.)
    first_contacts = np.flatnonzero(contact & usable)
    first_contact = int(first_contacts[0]) if len(first_contacts) else len(contact)
    phases = {
        "before_detected_touch": known & (np.arange(len(contact)) < first_contact) & ~contact,
        "new_touch": contact & ~previous,
        "consecutive_touch": contact & previous,
        "after_touch_without_signal": known & (np.arange(len(contact)) >= first_contact) & ~contact,
        "unknown": ~known,
    }
    total = float(gains.sum())
    result = {f"area_gain_share_{key}": float(gains[mask].sum() / total) for key, mask in phases.items()} if total else {}
    interruptions = np.r_[-1, np.flatnonzero((pad_count < 3) | ~usable), len(pad_count)]
    result["sustained_3pads_5_frames"] = bool((np.diff(interruptions) > 5).any())
    window = round(.2 / dt)
    stop = first_contact + window
    if stop <= len(contact) and usable[first_contact:stop].all():
        baseline = initial_overlap if first_contact == 0 else overlap[start + first_contact - 1]
        result["first_tactile_200_ms_net_gain_pp"] = float((baseline - overlap[start + stop - 1]) / initial_overlap * 100)
        result["first_tactile_200_ms_mean_pads"] = float(pad_count[first_contact:stop].mean())
        xy = h5["object_obb_center_w"][frames, blocker_id, :2].astype(float)
        if first_contact == 0:
            initial = h5["object_initial_obb_center_w"][first + start, blocker_id, :2] + h5["env_origin_w"][first + start, :2]
            trajectory = np.vstack((initial, xy[:stop]))
        else:
            trajectory = xy[first_contact - 1:stop]
        result["first_tactile_200_ms_moved_mm"] = float(np.linalg.norm(np.diff(trajectory, axis=0), axis=1).sum() * 1000)
    return result


def _load_vertices(path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["manifest_json"].item())
        vertices = {}
        for name, asset in metadata["assets"].items():
            cooked = asset.get("cooked_parts", [])
            cooked_prims = {part["source_prim"] for part in cooked}
            parts = [*cooked, *(p for p in asset["parts"] if p["source_prim"] not in cooked_prims)]
            vertices[name] = np.concatenate([archive[p["vertices_key"]] for p in parts])
    return vertices


def _vertical_collider_arrival(h5, first, object_id, candidates, vertices, volume):
    for frame in candidates:
        w, x, y, z = h5["object_obb_rotation_w"][first + frame, object_id].astype(float)
        up = Rotation.from_quat([x, y, z, w]).as_matrix()[2]
        vertical = vertices @ up + h5["object_obb_center_w"][first + frame, object_id, 2]
        if vertical.min() >= volume["shelf_top"] - .005 and vertical.max() <= volume["ceiling"] + .005:
            return int(frame)
    return None


def _straight_sides(reset, start, blocker, shelf, gaps):
    obstacles = [convex_hull(corners[:, :2]) for i, corners in enumerate(reset) if i != blocker]
    blocker_xy = convex_hull(reset[blocker, :, :2] - start)
    feasible = []
    for side, gap in zip((-1, 1), gaps):
        swept = convex_hull(np.vstack((blocker_xy, blocker_xy + (0., side * gap))))
        feasible.append(bool(_clear_anchors(start[:1], start[1:], swept, shelf, obstacles)[0, 0]))
    return ("both" if all(feasible) else "left_only" if feasible[0]
            else "right_only" if feasible[1] else "neither")


def _measure_failure(h5, meta, first, clean, safe, boundaries, endpoint):
    seconds_per_step = float(meta["step_dt_s"])
    names = meta["telemetry"]["termination_term_names"]
    all_terms = h5["termination_terms"][first:first + len(clean)]
    contacts = h5["tactile_blocker_contact"][first:first + len(clean)]
    valid_contact = h5["tactile_blocker_valid"][first:first + len(clean)]
    pad_count = (contacts & valid_contact).sum(axis=1)
    result = dict(failure_attempt_terms=[], failure_best_attempt_terms=[], failure_clean_2_s=False,
                  failure_any_blocker_contact=False, failure_sustained_contact=False)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if not clean[start]:
            continue
        terms = [name for name, present in zip(names, all_terms[end - 1]) if present] or ["capture_end"]
        result["failure_attempt_terms"].extend(terms)
        if endpoint is not None and start <= endpoint < end:
            result["failure_best_attempt_terms"] = terms
            result["failure_time_after_best_s"] = float((end - 1 - endpoint) * seconds_per_step)
        result["failure_clean_2_s"] |= bool((end - start) * seconds_per_step >= 2 and safe[start:end].all())
        pads = pad_count[start:end]
        result["failure_any_blocker_contact"] |= bool((pads > 0).any())
        breaks = np.r_[-1, np.flatnonzero(pads < 3), len(pads)]
        result["failure_sustained_contact"] |= bool((np.diff(breaks) > 5).any())
    return result


def _inspect_scene(h5, meta, scene, record, qc, archived, geometry, reference, collider_vertices):
    first, count = scene["first_frame"], scene["frame_count"]
    frames = slice(first, first + count)
    ids = np.flatnonzero(h5["object_active"][first])
    blocker = int(np.flatnonzero(h5["object_blocker"][first, ids])[0])
    target = int(np.flatnonzero(h5["object_target"][first, ids])[0])
    background = np.setdiff1d(np.arange(len(ids)), [blocker, target])
    initial, reset, _, shelf, access, _ = archived.scene(h5, scene, meta, ids, target)
    corners = h5["object_obb_corners_w"][frames][:, ids]
    center = h5["object_obb_center_w"][frames][:, ids]
    good = h5["object_obb_valid"][frames][:, ids].all(axis=1) & np.isfinite(corners).all(axis=(1, 2, 3))
    corners[~good] = reset
    overlap = geometry.overlap(corners[:, blocker], access)
    initial_overlap = float(geometry.overlap(reset[blocker:blocker + 1], access)[0])
    departure, _, _ = geometry.measure(corners, blocker, reset).T
    lo, hi = corners[:, blocker].min(axis=1), corners[:, blocker].max(axis=1)
    volume = meta["cameras"]["top_working_volume"]
    inside_xy = (lo[:, 0] >= shelf[0]) & (hi[:, 0] <= shelf[1]) & (lo[:, 1] >= shelf[2]) & (hi[:, 1] <= shelf[3])
    inside_z = (lo[:, 2] >= volume["shelf_top"] - .005) & (hi[:, 2] <= volume["ceiling"] + .005)
    supported = inside_xy & inside_z
    flags = dict(zip(meta["telemetry"]["failure_reason_names"], h5["task_failure_reasons"][frames].T))
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    boundaries = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, count]
    starts = boundaries[:-1]
    frame_start = np.repeat(starts, np.diff(boundaries))
    reset_xy = h5["object_initial_obb_center_w"][frames][:, ids, :2] + h5["env_origin_w"][frames][:, None, :2]
    displacement = np.linalg.norm(center[..., :2] - reset_xy, axis=-1)
    max_background = np.max(displacement[:, background], axis=1, initial=0.)
    accepted = good & ~flags["invalid_state"]
    clean = (steps[frame_start] == 1) & ~np.isin(episodes, [int(key) for key in qc["episode_issues"]])
    for event in qc["evidence"]:
        if event["kind"] == "collider_pass_through":
            accepted &= (episodes != event["episode_index"]) | (np.arange(count) < event["frame"])
    protect = h5["task_target_protected"][frames] & ~flags["target_displacement"]
    retention = departure > 1.e-8
    support_and_shelf = ~flags["shelf_displacement"] & ~flags["object_drop"]
    safe = accepted & protect & retention & support_and_shelf
    admissible = _prefix(safe, clean, supported, boundaries)
    goal = overlap <= AREA_ZERO_M2
    arrivals = np.flatnonzero(admissible & goal)
    actual = int(arrivals[0]) if len(arrivals) else None
    expected = int(record["arrival_frame"]) if record["status"] == "success" else None
    if actual != expected:
        raise ValueError(f"Arrival mismatch for {record['recording']}/{record['scene']}: {actual} vs {expected}.")

    names = meta["telemetry"]["object_names"]
    delta_t = float(meta["step_dt_s"])
    lateral_left = float(max(0., reset[blocker, :, 1].max() - access[2]) * 1000)
    lateral_right = float(max(0., access[3] - reset[blocker, :, 1].min()) * 1000)
    usable = np.flatnonzero(admissible)
    endpoint = actual if actual is not None else (int(usable[np.argmin(overlap[usable])]) if len(usable) else None)
    blocker_name = names[ids[blocker]].split("_copy_", 1)[0]
    result = dict(recording=record["recording"], seed=int(record["seed"]), scene=int(record["scene"]),
                  status=record["status"], background_count=len(background),
                  blocker=blocker_name, target=names[ids[target]].split("_copy_", 1)[0],
                  initial_overlap_mm2=initial_overlap * 1e6,
                  blocker_initial_y_width_mm=float(np.ptp(reset[blocker, :, 1]) * 1000),
                  access_width_mm=float((access[3] - access[2]) * 1000),
                  geometric_left_mm=lateral_left, geometric_right_mm=lateral_right,
                  near_side="left" if lateral_left < lateral_right else "right",
                  playback_config="singularity_termination" if "singularity" in meta["telemetry"]["termination_term_names"]
                  else "singularity_penalty" if "motion_singularity" in meta["telemetry"]["reward_term_names"]
                  else "other",
                  endpoint_frame=endpoint)
    result["straight_lateral_path"] = _straight_sides(reset, initial[blocker, :2], blocker, shelf,
                                                     (lateral_left * .001, lateral_right * .001))
    if collider_vertices:
        candidates = np.flatnonzero(_prefix(safe, clean, inside_xy, boundaries) & goal)
        result["collider_vertical_arrival"] = _vertical_collider_arrival(
            h5, first, ids[blocker], candidates, collider_vertices[blocker_name], volume,
        )
        result["collider_vertical_success"] = result["collider_vertical_arrival"] is not None
    if endpoint is not None:
        result.update(best_improvement_pct=float(max(0., 1 - overlap[endpoint] / initial_overlap) * 100)
                      if initial_overlap > 0 else None,
                      endpoint_elapsed_s=float(steps[endpoint] * delta_t),
                      remaining_overlap_mm2=float(overlap[endpoint] * 1e6))
        result.update(_measure_endpoint(h5, first, frame_start[endpoint], endpoint, center, reset_xy,
                                        blocker, target, background))
        result.update(_clearance_by_contact(h5, first, frame_start[endpoint], endpoint, ids[blocker],
                                           initial_overlap, overlap, admissible, delta_t))
    for pct in ACCESS_PCT:
        limit = max(AREA_ZERO_M2, initial_overlap * (1 - pct / 100))
        result[f"clearance_at_least_{pct}"] = bool((admissible & (overlap <= limit)).any())
    for horizon in TIME_S:
        result[f"success_within_{horizon}_s"] = actual is not None and (actual + 1) * delta_t <= horizon + 1.e-9

    variants = {
        "ignore_footprint_retention": accepted & protect & support_and_shelf,
        "ignore_target_protection": accepted & retention & support_and_shelf,
        "ignore_drop_and_shelf_protection": accepted & retention & protect,
        "geometry_only_same_qc": accepted,
    }
    for mm in BACKGROUND_LIMIT_MM:
        variants[f"background_peak_cap_{mm}_mm"] = safe & (max_background <= mm * .001)
    for label, mask in variants.items():
        alternatives = np.flatnonzero(_prefix(mask, clean, supported, boundaries) & goal)
        result[label] = bool(len(alternatives))
        if label == "ignore_footprint_retention" and actual is None and len(alternatives):
            alternative = int(alternatives[0])
            departures = np.flatnonzero(~retention[frame_start[alternative]:alternative + 1])
            result["relaxed_footprint_arrival_frame"] = alternative
            result["footprint_loss_frame"] = int(frame_start[alternative] + departures[0]) if len(departures) else None

    if actual is not None:
        result["scene_arrival_time_s"] = float((actual + 1) * delta_t)
        clip = slice(frame_start[actual], actual + 1)
        if initial_overlap > 0:
            result["worst_clearance_gain_before_arrival_pp"] = float(
                (1. - overlap[clip][admissible[clip]].max() / initial_overlap) * 100
            )
        result["exit_side"] = ("left" if hi[actual, 1] <= access[2] + 1.e-6 else
                               "right" if lo[actual, 1] >= access[3] - 1.e-6 else "other")
        if reference is not None and record["blocker_path_ratio"]:
            final_y = reference[-1][1]
            if access[2] <= final_y <= access[3]:
                raise ValueError(f"Reference endpoint is inside the Access boundaries in {record['recording']}/{record['scene']}.")
            result["reference_side"] = "left" if final_y < access[2] else "right"
            result["reference_mm"] = float(record["shortest_path_mm"])
            result["path_ratio"] = float(record["blocker_path_ratio"])
        end = int(boundaries[np.searchsorted(boundaries, actual, side="right")])
        losses = np.flatnonzero(~(admissible & goal)[actual:end])
        if len(losses):
            frame = actual + int(losses[0])
            reasons = {
                "access_overlap": not goal[frame], "outside_shelf_xy": not inside_xy[frame],
                "outside_shelf_z": not inside_z[frame], "non_blocker_footprint": not retention[frame],
                "target_protection": not protect[frame], "shelf_displacement": flags["shelf_displacement"][frame],
                "object_drop": flags["object_drop"][frame], "trace_or_mesh_fault": not accepted[frame],
            }
            result["post_arrival_first_loss"] = "|".join(name for name, present in reasons.items() if present)
        for duration in HOLD_S:
            required = round(duration / delta_t)
            if len(losses) and losses[0] <= required:
                outcome = "lost"
            elif end > actual + required:
                outcome = "held"
            else:
                outcome = "censored"
            result[f"hold_{duration:g}_s"] = outcome
        after_second = actual + round(1 / delta_t)
        if result["hold_1_s"] == "held":
            block_xy = center[actual:after_second + 1, blocker, :2]
            result["held_1_s_peak_blocker_mm"] = float(np.linalg.norm(block_xy - block_xy[0], axis=1).max() * 1000)
            if h5["tactile_blocker_valid"][first + after_second].all():
                result["held_1_s_blocker_pads"] = int(h5["tactile_blocker_contact"][first + after_second].sum())
        elif result["hold_1_s"] == "censored":
            terms = h5["termination_terms"][first + end - 1]
            result["hold_1_s_censor_reason"] = "|".join(
                name for name, active in zip(meta["telemetry"]["termination_term_names"], terms) if active
            ) or "recording_boundary"
    else:
        result.update(_measure_failure(h5, meta, first, clean, safe, boundaries, endpoint))
    return result


def _by_groups(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return [dict(group=key, total=len(group), success=sum(r["status"] == "success" for r in group))
            for key, group in sorted(groups.items())]


def _write_csv(path, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plots", action="store_true", help="Also render PNG figures using Matplotlib.")
    parser.add_argument("--layout-assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--legacy-layout-source", type=Path, default=DEFAULT_LAYOUT_SOURCE)
    args = parser.parse_args()
    source = args.evaluation or args.recordings / "evaluation_metrics_qc_latest"
    output = args.output_dir or args.recordings / "evaluation_discussion"
    archived = ArchivedLayout(args.layout_assets, args.legacy_layout_source)
    cache = args.recordings / ".multiview_assessment_cache"
    cache.mkdir(parents=True, exist_ok=True)
    geometry = FootprintGeometry(cache)
    collider_vertices = _load_vertices(args.recordings / "collider_meshes.npz")
    with (source / "scenes.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    qc_data = json.loads((source / "quality_control.json").read_text(encoding="utf-8"))
    qc = {(item["recording"], item["scene"]): item for item in qc_data}
    paths = json.loads((source / "reference_paths.json").read_text(encoding="utf-8"))["paths"]
    diagnostics = {(item["recording"], item["scene"]): item for item in
                   json.loads((source / "scene_diagnostics.json").read_text(encoding="utf-8"))}
    groups = defaultdict(dict)
    for record in records:
        if record["status"] != "excluded":
            groups[record["recording"]][int(record["scene"])] = record

    rows = []
    for name, records_by_scene in groups.items():
        with _open_recording(args.recordings / name) as (h5, metadata, _):
            for scene in metadata["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in records_by_scene:
                    record = records_by_scene[number]
                    reference = paths.get(f"{name}/scene_{number:04d}")
                    row = _inspect_scene(h5, metadata, scene, record, qc[name, number],
                                         archived, geometry, reference, collider_vertices)
                    if row["status"] == "success":
                        row["reference_status"] = record["reference_status"]
                        row["vacated_space_obb_signal"] = int(diagnostics[name, number]["route_first"])
                    rows.append(row)
    if len(rows) != sum(map(len, groups.values())):
        raise ValueError("Evaluation references Scenes missing from the recording metadata.")
    if not rows:
        raise ValueError("Evaluation contains no usable Scenes.")
    successful = [r for r in rows if r["status"] == "success"]
    failed = [r for r in rows if r["status"] == "failure"]
    for row in rows:
        neighbors = row["background_count"]
        row["background_band"] = "≤14" if neighbors <= 14 else ("15–19" if neighbors <= 19 else "≥20")
    quartiles = np.quantile([r["initial_overlap_mm2"] for r in rows], [.25, .5, .75]).tolist()
    for row in rows:
        row["initial_overlap_quartile"] = int(np.searchsorted(quartiles, row["initial_overlap_mm2"], side="right") + 1)
    metrics = {key: {name: _stats(r.get(name) for r in group) for name in METRICS}
               for key, group in (("success", successful), ("failure_best_valid_frame", failed))}
    conditions = {
        key: sum(row[key] for row in rows)
        for key in rows[0]
        if key != "sustained_3pads_5_frames" and all(isinstance(row.get(key), bool) for row in rows)
    }
    paired = [r for r in successful if "path_ratio" in r]
    direction_pairs = Counter(f"{r['reference_side']}_to_{r['exit_side']}" for r in paired)
    side_breakdown = []
    for group in ("left", "right"):
        near = [r for r in rows if r["near_side"] == group]
        side_breakdown.append(dict(nearest=group, total=len(near),
                                   exit_sides=Counter(r.get("exit_side", "failure") for r in near)))
    hold_reasons = {
        f"{duration:g}": Counter(reason for row in successful if row[f"hold_{duration:g}_s"] == "lost"
                                 for reason in row["post_arrival_first_loss"].split("|"))
        for duration in HOLD_S
    }
    straight_breakdown = {
        kind: Counter(r.get("exit_side", "failure") for r in rows if r["straight_lateral_path"] == kind)
        for kind in ("left_only", "right_only", "both", "neither")
    }
    held = [r for r in successful if r["hold_1_s"] == "held"]
    near_misses = [r for r in failed if (r.get("best_improvement_pct") or 0) >= 90]
    positive_failures = [r for r in failed if (r.get("best_improvement_pct") or 0) >= 5]
    phases = ("before_detected_touch", "new_touch", "consecutive_touch", "after_touch_without_signal", "unknown")
    clearance_groups = (("success", successful), ("failure", failed))
    worst_gain = {}
    for name, group in (("all", successful), ("left_near", [r for r in successful if r["near_side"] == "left"]),
                        ("right_near_exited_left",
                         [r for r in successful if r["near_side"] == "right" and r["exit_side"] == "left"])):
        values = [r["worst_clearance_gain_before_arrival_pp"] for r in group if "worst_clearance_gain_before_arrival_pp" in r]
        worst_gain[name] = dict(distribution=_stats(values), worsened_at_least_20_pp=sum(v <= -20. for v in values),
                               worsened_at_least_50_pp=sum(v <= -50. for v in values))
    summary = dict(
        scenes=len(rows), success=len(successful), failure=len(failed), excluded=len(records) - len(rows),
        scene_arrival_time_s=_stats(r["scene_arrival_time_s"] for r in successful),
        failed_best_improvement_pct=_stats(r.get("best_improvement_pct") for r in failed),
        clearance_gain_share_by_contact={
            name: {phase: _stats(r.get(f"area_gain_share_{phase}") for r in group) for phase in phases}
            for name, group in (("success", successful), ("failures_at_least_5_pp_improvement", positive_failures))
        },
        first_tactile_200_ms={
            name: {field: _stats(r.get(f"first_tactile_200_ms_{field}") for r in group)
                   for field in ("net_gain_pp", "mean_pads", "moved_mm")}
            for name, group in clearance_groups
        },
        first_tactile_200_ms_with_sustained_contact={
            name: {field: _stats(r.get(f"first_tactile_200_ms_{field}") for r in group
                                 if r.get("sustained_3pads_5_frames"))
                   for field in ("net_gain_pp", "mean_pads", "moved_mm")}
            for name, group in clearance_groups
        },
        worst_clearance_before_arrival=worst_gain,
        conditions=conditions, hold={f"{s:g}": Counter(r[f"hold_{s:g}_s"] for r in successful) for s in HOLD_S},
        post_arrival_first_loss=Counter(r["post_arrival_first_loss"] for r in successful
                                        if "post_arrival_first_loss" in r),
        hold_reasons=hold_reasons, by_straight_lateral_path=straight_breakdown,
        failed_attempts=dict(
            term_counts=Counter(term for r in failed for term in r["failure_attempt_terms"]),
            best_attempt_term_counts=Counter(term for r in failed for term in r["failure_best_attempt_terms"]),
            scenes_with_clean_2_s=sum(r["failure_clean_2_s"] for r in failed),
            at_least_90_pct=len(near_misses),
            at_least_90_pct_with_contact=sum(r["failure_any_blocker_contact"] for r in near_misses),
            at_least_90_pct_with_sustained_contact=sum(r["failure_sustained_contact"] for r in near_misses),
            at_least_90_pct_timeout_remaining_s=_stats(r["failure_time_after_best_s"] for r in near_misses
                                                       if "time_out" in r["failure_best_attempt_terms"]),
        ),
        hold_1_s_motion=dict(
            blocker_peak_mm=_stats(r["held_1_s_peak_blocker_mm"] for r in held),
            pads=_stats(r.get("held_1_s_blocker_pads") for r in held),
            no_contact=sum(r.get("held_1_s_blocker_pads") == 0 for r in held),
            no_contact_and_peak_le_5_mm=sum(r.get("held_1_s_blocker_pads") == 0 and
                                            r["held_1_s_peak_blocker_mm"] <= 5 for r in held),
            censor_reasons=Counter(r["hold_1_s_censor_reason"] for r in successful if "hold_1_s_censor_reason" in r),
        ),
        collider_vertical_reclassified=[
            {k: r[k] for k in ("seed", "scene", "status", "collider_vertical_arrival")}
            for r in rows if "collider_vertical_success" in r and r["collider_vertical_success"] != (r["status"] == "success")
        ],
        strata={field: _by_groups(rows, field) for field in
                 ("seed", "background_band", "blocker", "target", "initial_overlap_quartile",
                 "playback_config", "near_side")},
        exits=Counter(r["exit_side"] for r in successful), by_nearest_side=side_breakdown,
        reference_to_actual_exit=direction_pairs, reference_status=Counter(r["reference_status"] for r in successful),
        path_ratio=_stats(r["path_ratio"] for r in paired),
        path_ratio_reference_ge_10_mm=_stats(r["path_ratio"] for r in paired if r["reference_mm"] >= 10),
        path_ratio_reference_ge_20_mm=_stats(r["path_ratio"] for r in paired if r["reference_mm"] >= 20),
        overlap_quartiles_mm2=quartiles, motion=metrics,
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "scene_comparisons.csv", rows)
    (output / "condition_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    if args.plots:
        from plot_multiview_conditions import write_figures

        write_figures(summary, rows, args.recordings, archived, geometry, output)
    print(f"{len(rows)} evaluated Scenes, {len(successful)} confirmed successes. {output}")


if __name__ == "__main__":
    main()
