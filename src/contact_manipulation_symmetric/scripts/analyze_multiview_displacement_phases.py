"""Measure Target and neighbor motion through first arrival in successful episodes."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_multiview_conditions import _stats, _write_csv
from analyze_multiview_contact_phases import (BLOCKER_MOVE_MM, MOVE_THRESHOLDS_MM, ONSET_MM,
                                              TIMING_TOLERANCE_FRAMES, _load_mesh_events, _onset, _phase)
from evaluate_multiview_archive import _open_recording

PHASES = ("approach", "contact", "move")
ONSET_GROUP = {"before_blocker_contact": "before", "contact_setup": "before",
               "movement_boundary": "transition", "blocker_moving": "after"}


def _inspect(h5, meta, scene, decision, mesh_events):
    first = scene["first_frame"]
    arrival = int(decision["arrival_frame"])
    episode = int(decision["episode_index"])
    indices = np.flatnonzero(h5["episode_index"][first:first + arrival + 1] == episode)
    if not len(indices) or indices[-1] != arrival or np.any(np.diff(indices) != 1):
        raise ValueError(f"Invalid arrival episode for {decision['recording']}/{decision['scene']}.")
    start = first + int(indices[0])
    frames = slice(start, first + arrival + 1)
    if h5["episode_step"][start] != 1:
        raise ValueError("Successful prefix does not start at reset.")
    ids = np.flatnonzero(h5["object_active"][start])
    blocker = int(np.flatnonzero(h5["object_blocker"][start, ids]).item())
    target = int(np.flatnonzero(h5["object_target"][start, ids]).item())
    neighbors = np.array([i for i in range(len(ids)) if i not in (blocker, target)], dtype=int)
    xy = h5["object_obb_center_w"][frames][:, ids, :2].astype(float)
    reset = h5["object_initial_obb_center_w"][start, ids, :2].astype(float) + h5["env_origin_w"][start, :2]
    if not h5["object_obb_valid"][frames][:, ids].all() or not np.isfinite(xy).all():
        raise ValueError("Incomplete object trace in a successful episode.")
    displacement = np.linalg.norm(xy - reset, axis=2) * 1000.
    path_steps = np.linalg.norm(np.diff(xy, axis=0, prepend=reset[None]), axis=2) * 1000.
    reported = h5["tactile_blocker_contact"][frames]
    identity = h5["tactile_blocker_collection_index"][frames]
    valid = h5["tactile_blocker_valid"][frames] & np.where(reported, identity == ids[blocker], identity == -1)
    tactile = (reported & valid).any(axis=1)
    detection = np.flatnonzero(tactile)
    contact = int(detection[0]) if len(detection) else None
    _, movement = _onset(displacement[:, blocker], BLOCKER_MOVE_MM)
    ticks = np.arange(len(xy))
    before_motion = ticks < (movement if movement is not None else len(xy))
    before_contact = ticks < (contact if contact is not None else len(xy))
    masks = dict(approach=before_motion & before_contact, contact=before_motion & ~before_contact, move=~before_motion)
    dt = float(meta["step_dt_s"])
    fields = dict(recording=decision["recording"], seed=int(decision["seed"]), scene=int(decision["scene"]), episode=episode)
    row = dict(**fields, background_count=len(neighbors), arrival_frame=arrival, episode_start_frame=int(indices[0]),
               contact_step=contact, move_step=movement)
    totals = {}
    for phase, mask in masks.items():
        totals[phase] = path_steps[mask].sum(axis=0)
        bg = totals[phase][neighbors]
        row.update({f"{phase}_s": float(mask.sum() * dt), f"{phase}_target_path_mm": float(totals[phase][target]),
                    f"{phase}_neighbor_sum_path_mm": float(bg.sum()),
                    f"{phase}_neighbor_mean_path_mm": float(bg.mean()) if len(bg) else 0.})
    objects, events = [], []
    blocker_name = meta["telemetry"]["object_names"][int(ids[blocker])]
    for i, idx in enumerate(ids):
        role = "target" if i == target else ("blocker" if i == blocker else "neighbor")
        obj = dict(**fields, object_name=meta["telemetry"]["object_names"][int(idx)], role=role,
                   peak_to_arrival_mm=float(displacement[:, i].max()), end_mm=float(displacement[-1, i]),
                   path_mm=float(path_steps[:, i].sum()))
        obj["pre_tactile_peak_mm"] = float(displacement[before_contact, i].max(initial=0))
        obj["approach_peak_mm"] = float(displacement[masks["approach"], i].max(initial=0))
        obj["pre_tactile_path_mm"] = float(path_steps[before_contact, i].sum())
        obj.update({f"{p}_path_mm": float(totals[p][i]) for p in PHASES})
        objects.append(obj)
        if role == "blocker":
            continue
        for threshold in MOVE_THRESHOLDS_MM:
            crossed, onset = _onset(displacement[:, i], threshold)
            if onset is None:
                continue
            label = _phase(onset, movement, contact, valid.all(axis=1), None)
            lo = max(0, onset - TIMING_TOLERANCE_FRAMES)
            hi = min(len(xy) - 1, onset + TIMING_TOLERANCE_FRAMES)
            corroborated = None
            if mesh_events is not None:
                overlaps = any({e["object_a"], e["object_b"]} == {blocker_name, obj["object_name"]}
                               and e["first_frame"] <= indices[hi] and e["last_frame"] >= indices[lo]
                               for e in mesh_events)
                local_motion = np.linalg.norm(xy[hi, blocker] - xy[lo, blocker]) * 1000
                corroborated = bool(overlaps and tactile[onset] and local_motion >= ONSET_MM)
            event = dict(**obj, threshold_mm=threshold, onset_phase=label, onset_group=ONSET_GROUP.get(label, "unknown"),
                         onset_frame=int(indices[0]) + onset, crossed_frame=int(indices[0]) + crossed,
                         observation_from_pre_onset_s=(len(xy) - onset) * dt,
                         local_blocker_tactile_motion_mesh=corroborated)
            initial = xy[onset - 1, i] if onset else reset[i]
            for duration_ms in (100, 200):
                stop = onset + round(duration_ms / (dt * 1000))
                event[f"peak_first_{duration_ms}_ms_mm"] = (
                    float(np.linalg.norm(xy[onset:stop, i] - initial, axis=1).max() * 1000)
                    if stop <= len(xy) else None)
            events.append(event)
    return row, objects, events


def _scene_key(row):
    return row["recording"], row["scene"]


def _approach_contribution(objects, field, threshold):
    selected = [r for r in objects if r[field] >= threshold]
    if not selected:
        return dict(objects=0)
    path = sum(r["path_mm"] for r in selected)
    scenes = defaultdict(list)
    for r in selected:
        scenes[_scene_key(r)].append(r)
    peak_per_scene = [max(group, key=lambda r: r[field]) for group in scenes.values()]
    return dict(objects=len(selected), scenes=len(scenes),
                threshold_reached_during_approach=sum(r["approach_peak_mm" if field == "peak_to_arrival_mm"
                                                        else "approach_path_mm"] >= threshold for r in selected),
                threshold_reached_before_tactile=sum(r["pre_tactile_peak_mm" if field == "peak_to_arrival_mm"
                                                       else "pre_tactile_path_mm"] >= threshold for r in selected),
                majority_path_in_approach=sum(r["approach_path_mm"] > .5 * r["path_mm"] for r in selected),
                largest_per_scene_majority_path_in_approach=sum(r["approach_path_mm"] > .5 * r["path_mm"]
                                                                for r in peak_per_scene),
                approach_fraction_of_path=sum(r["approach_path_mm"] for r in selected) / path,
                pre_tactile_fraction_of_path=sum(r["pre_tactile_path_mm"] for r in selected) / path)


def _summary(rows, objects, events):
    neighbors = [r for r in objects if r["role"] == "neighbor"]
    targets = [r for r in objects if r["role"] == "target"]
    summary = dict(scenes=len(rows), neighbor_instances=len(neighbors))
    summary["large_neighbor_motion"] = {
        field: {t: _approach_contribution(neighbors, field, t) for t in (10, 20, 30, 40, 50, 60)}
        for field in ("peak_to_arrival_mm", "path_mm")}
    summary["phases"] = {p: {field: sum(r[f"{p}_{field}"] for r in rows)
                             for field in ("s", "target_path_mm", "neighbor_mean_path_mm", "neighbor_sum_path_mm")}
                         for p in PHASES}
    metrics = ("end_mm", "peak_to_arrival_mm", "path_mm")
    summary["objects"] = {role: {key: _stats(r[key] for r in group) for key in metrics}
                          for role, group in (("target", targets), ("neighbor", neighbors))}
    summary["target_peak_at_least"] = {threshold: sum(r["peak_to_arrival_mm"] >= threshold for r in targets)
                                      for threshold in (1, 2, 5, 10)}
    affected = [r for r in neighbors if r["peak_to_arrival_mm"] >= 10.]
    summary["share_from_neighbors_reaching_10_mm"] = {
        key: sum(r[key] for r in affected) / sum(r[key] for r in neighbors) for key in ("end_mm", "path_mm")
        if sum(r[key] for r in neighbors) > 0}
    summary["events"] = {}
    for threshold in MOVE_THRESHOLDS_MM:
        chosen = [r for r in events if r["threshold_mm"] == threshold and r["role"] == "neighbor"]
        groups = defaultdict(list)
        scenes = defaultdict(list)
        for event in chosen:
            groups[event["onset_group"]].append(event)
            scenes[_scene_key(event)].append(event)
        info = {phase: dict(scenes=len({_scene_key(r) for r in group}),
                            peak_mm=_stats(r["peak_to_arrival_mm"] for r in group),
                            endpoint_mm=_stats(r["end_mm"] for r in group),
                            peak_first_100_ms_mm=_stats(r["peak_first_100_ms_mm"] for r in group),
                            peak_first_200_ms_mm=_stats(r["peak_first_200_ms_mm"] for r in group),
                            onset_labels=dict(Counter(r["onset_phase"] for r in group)),
                            with_local_blocker_tactile_motion_mesh=sum(r["local_blocker_tactile_motion_mesh"] is True
                                                                        for r in group)
                            if all(r["local_blocker_tactile_motion_mesh"] is not None for r in group) else None,
                            over_50_mm=sum(r["peak_to_arrival_mm"] >= 50 for r in group),
                            observation_from_pre_onset_s=_stats(r["observation_from_pre_onset_s"] for r in group))
                for phase, group in groups.items()}
        paired = []
        for group in scenes.values():
            before = [r["peak_to_arrival_mm"] for r in group if r["onset_group"] == "before"]
            after = [r["peak_to_arrival_mm"] for r in group if r["onset_group"] == "after"]
            if before and after:
                paired.append(np.median(after) - np.median(before))
        summary["events"][threshold] = dict(
            instances=len(chosen), affected_scenes=len(scenes), by_onset=info,
            affected_objects_per_scene=dict(Counter(len(scenes.get(_scene_key(r), ())) for r in rows)),
            first_event_in_scene=dict(Counter(min(rs, key=lambda r: (r["onset_frame"], r["crossed_frame"]))["onset_group"]
                                              for rs in scenes.values())),
            magnitude_by_scene_median_after_minus_before_mm=_stats(paired),
            paired_after_larger=int(np.count_nonzero(np.array(paired) > 0)),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    source = args.evaluation or args.recordings / "evaluation_metrics_qc_latest"
    output = args.output_dir or args.recordings / "evaluation_discussion"
    with (source / "scenes.csv").open(newline="", encoding="utf-8") as stream:
        decisions = [r for r in csv.DictReader(stream) if r["status"] == "success"]
    grouped = defaultdict(dict)
    for row in decisions:
        grouped[row["recording"]][int(row["scene"])] = row
    rows, objects, events = [], [], []
    mesh_path = source / "mesh_overlap_events.csv"
    mesh = _load_mesh_events(mesh_path) if mesh_path.is_file() else None
    for recording, wanted in grouped.items():
        with _open_recording(args.recordings / recording) as (h5, meta, _):
            for scene in meta["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in wanted:
                    episode = int(wanted[number]["episode_index"])
                    overlaps = mesh.get((recording, number), {}).get(episode, ()) if mesh is not None else None
                    row, members, movements = _inspect(h5, meta, scene, wanted[number], overlaps)
                    rows.append(row)
                    objects.extend(members)
                    events.extend(movements)
    if not rows or len(rows) != len(decisions):
        raise ValueError("Expected exactly one full trace per successful scene.")
    summary = _summary(rows, objects, events)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("scenes", rows), ("objects", objects), ("events", events)):
        _write_csv(output / f"displacement_phase_{name}.csv", records)
    (output / "displacement_phase_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        from plot_multiview_displacement_phases import write_displacement_figure

        write_displacement_figure(rows, [r for r in events if r["threshold_mm"] == 10 and r["role"] == "neighbor"], output)


if __name__ == "__main__":
    main()
