"""Compare approach, tactile contact and manipulation on common Scene clocks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analyze_multiview_conditions import _prefix, _stats, _write_csv
from evaluate_multiview_archive import SAFETY_FLAGS, _open_recording
from multiview_offline_geometry import ArchivedLayout, DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE, FootprintGeometry


LANDMARKS_S = (.8, 1., 1.2)
TOUCH_WINDOW_S = .2
CLOSE_MM = 15.
ROUND_WIDTH_RATIO = 1.05
STAGE_FIELDS = ("approached", "touched", "sustained_contact", "moved_20_mm_after_touch", "cleared_half_after_touch")
SHAPES = {
    "bottle_1": "round_body", "can_1": "round_body", "cup_1": "round_body", "cup_2": "round_body",
    "ycb_005_tomato_soup_can": "round_body", "mug_1": "handled", "mug_2": "handled",
    "ycb_003_cracker_box": "box", "ycb_004_sugar_box": "box", "ycb_006_mustard_bottle": "nonround_bottle",
}


def _longest_run(mask, episodes):
    """Return the longest consecutive positive run without crossing a reset."""
    longest = length = 0
    previous = None
    for active, episode in zip(mask, episodes):
        length = length + 1 if active and episode == previous else int(active)
        longest = max(longest, length)
        previous = episode
    return longest


def _pad_box_distances(corners, pads):
    axes = corners[:, (4, 2, 1)] - corners[:, :1]
    extent = np.linalg.norm(axes, axis=2) * .5
    axes /= np.maximum(2 * extent[..., None], 1.e-12)
    offset = pads - corners.mean(axis=1)[:, None]
    in_box_axes = np.einsum("fpj,fkj->fpk", offset, axes)
    outside = np.maximum(np.abs(in_box_axes) - extent[:, None], 0.)
    distances = np.linalg.norm(outside, axis=2)
    return np.min(np.where(np.isfinite(distances), distances, np.inf), axis=1) * 1000


def _landmark(pads, episodes, n, arrival, dt):
    seen = pads[:n] >= 0
    if arrival is not None and arrival < n:
        return {"status": "completed_before_landmark"}
    if not seen.any():
        return {"status": "unavailable"}
    first = np.flatnonzero(pads[:n] > 0)
    return dict(status="eligible", max_pads=int(pads[:n].max()),
                any_touch_frames=int((pads[:n] > 0).sum()),
                longest_touch_frames=_longest_run(pads[:n] > 0, episodes[:n]),
                longest_three_pad_frames=_longest_run(pads[:n] >= 3, episodes[:n]),
                first_contact_s=float((first[0] + 1) * dt) if len(first) else None)


def _inspect(h5, meta, scene, decision, qc, layout, geometry):
    first, count = scene["first_frame"], scene["frame_count"]
    frames = slice(first, first + count)
    ids = np.flatnonzero(h5["object_active"][first])
    blocker = int(np.flatnonzero(h5["object_blocker"][first, ids])[0])
    target = int(np.flatnonzero(h5["object_target"][first, ids])[0])
    blocker_id = int(ids[blocker])
    name = meta["telemetry"]["object_names"][blocker_id].split("_copy_", 1)[0]
    _, reset, _, shelf, access, _ = layout.scene(h5, scene, meta, ids, target)
    near_left = reset[blocker, :, 1].max() - access[2] < access[3] - reset[blocker, :, 1].min()
    corners = h5["object_obb_corners_w"][frames][:, ids].astype(float)
    valid = h5["object_obb_valid"][frames][:, ids].all(axis=1) & np.isfinite(corners).all(axis=(1, 2, 3))
    corners[~valid] = reset
    overlap = geometry.overlap(corners[:, blocker], access)
    overlap0 = float(geometry.overlap(reset[blocker:blocker + 1], access)[0])
    if not overlap0 > 0:
        raise ValueError(f"Nonpositive initial Access overlap in {decision['recording']}/{decision['scene']}.")
    clearance = 100 * (1 - overlap / overlap0)
    departure = geometry.measure(corners, blocker, reset)[:, 0]
    lo, hi = corners[:, blocker].min(axis=1), corners[:, blocker].max(axis=1)
    volume = meta["cameras"]["top_working_volume"]
    supported = ((lo[:, 0] >= shelf[0]) & (hi[:, 0] <= shelf[1]) & (lo[:, 1] >= shelf[2]) & (hi[:, 1] <= shelf[3])
                 & (lo[:, 2] >= volume["shelf_top"] - .005) & (hi[:, 2] <= volume["ceiling"] + .005))
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    bounds = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, count]
    starts = np.repeat(bounds[:-1], np.diff(bounds))
    clean = (steps[starts] == 1) & ~np.isin(episodes, [int(key) for key in qc["episode_issues"]])
    flags = dict(zip(meta["telemetry"]["failure_reason_names"], h5["task_failure_reasons"][frames].T))
    safe = valid & (departure > 1.e-8) & h5["task_target_protected"][frames]
    for key in SAFETY_FLAGS:
        safe &= ~flags[key]
    for event in qc["evidence"]:
        if event["kind"] == "collider_pass_through":
            safe &= (episodes != event["episode_index"]) | (np.arange(count) < event["frame"])
    usable = _prefix(safe, clean, supported, bounds)
    contact = h5["tactile_blocker_contact"][frames]
    identity = h5["tactile_blocker_collection_index"][frames]
    tactile_valid = h5["tactile_blocker_valid"][frames] & np.where(contact, identity == blocker_id, identity == -1)
    pads = (contact & tactile_valid).sum(axis=1).astype(int)
    pads[~usable | (~tactile_valid.all(axis=1) & (pads == 0))] = -1
    box_distance = _pad_box_distances(corners[:, blocker], h5["tactile_pad_pose_w"][frames, :, :3])
    xy = h5["object_obb_center_w"][frames, blocker_id, :2].astype(float)
    dt = float(meta["step_dt_s"])
    arrival = int(decision["arrival_frame"]) if decision["arrival_frame"] else None
    stop = arrival + 1 if arrival is not None else count
    row = dict(recording=decision["recording"], seed=int(decision["seed"]), scene=int(decision["scene"]),
               success=arrival is not None, arrival_frame=arrival, object=name, shape=SHAPES[name],
               near_side="left" if near_left else "right", background_count=len(ids) - 2)

    found = np.flatnonzero(((box_distance <= CLOSE_MM) | (pads > 0)) & usable & (np.arange(count) < stop))
    contacts = np.flatnonzero(pads[:stop] > 0)
    row["approached"] = bool(len(found))
    row["touched"] = bool(len(contacts))
    row["first_approach_s"] = float((found[0] + 1) * dt) if len(found) else None
    row["first_contact_s"] = float((contacts[0] + 1) * dt) if len(contacts) else None
    row["winning_episode_touched"] = bool((pads[starts[arrival]:arrival + 1] > 0).any()) if arrival is not None else None
    row["sustained_contact"] = _longest_run(pads[:stop] >= 3, episodes[:stop]) >= round(.1 / dt)
    row["moved_20_mm_after_touch"] = False
    row["cleared_half_after_touch"] = False
    row["improved_20_pp_after_touch"] = False
    for start, end in zip(bounds[:-1], bounds[1:]):
        end = min(end, stop)
        indices = np.flatnonzero(pads[start:end] > 0)
        if not len(indices):
            continue
        begin = start + indices[0]
        valid_after_touch = np.flatnonzero(usable[begin:end]) + begin
        moved = np.linalg.norm(xy[valid_after_touch] - xy[begin], axis=1)
        row["moved_20_mm_after_touch"] |= bool((moved >= .020).any())
        row["cleared_half_after_touch"] |= bool((clearance[valid_after_touch] >= 50).any())
        reference = clearance[begin - 1] if begin > start else 0.
        row["improved_20_pp_after_touch"] |= bool((clearance[valid_after_touch] - reference >= 20).any())
    for landmark in LANDMARKS_S:
        n = round(landmark / dt)
        row.update({f"by_{landmark:g}_s_touched": bool((pads[:min(n, stop)] > 0).any()),
                    f"by_{landmark:g}_s_sustained": _longest_run(pads[:min(n, stop)] >= 3,
                                                               episodes[:min(n, stop)]) >= round(.1 / dt)})
        row.update({f"at_{landmark:g}_s_{key}": value
                    for key, value in _landmark(pads, episodes, n, arrival, dt).items()})

    if not len(contacts):
        row["first_touch_window"] = "no_contact"
    else:
        start = int(contacts[0])
        end = start + round(TOUCH_WINDOW_S / dt)
        if arrival is not None and arrival < end:
            row["first_touch_window"] = "completed_before_landmark"
        elif end > count or episodes[start] != episodes[end - 1]:
            row["first_touch_window"] = "episode_or_scene_ended"
        elif not (pads[start:end] >= 0).all():
            row["first_touch_window"] = "window_unavailable"
        else:
            prev = start - 1
            if prev >= 0 and episodes[prev] == episodes[start]:
                area_before = clearance[prev]
                xy_window = xy[prev:end]
            else:
                area_before = 0.
                xy_window = np.vstack((reset[blocker, :, :2].mean(axis=0), xy[start:end]))
            row.update(first_touch_window="eligible",
                       first_touch_max_pads=int(pads[start:end].max()),
                       first_touch_mean_pads=float(pads[start:end].mean()),
                       first_touch_longest_frames=_longest_run(pads[start:end] > 0, episodes[start:end]),
                       first_touch_longest_three_pad_frames=_longest_run(pads[start:end] >= 3, episodes[start:end]),
                       first_touch_clearance_gain_pp=float(clearance[end - 1] - area_before),
                       first_touch_xy_path_mm=float(np.linalg.norm(np.diff(xy_window, axis=0), axis=1).sum() * 1000),
                       first_touch_delta_y_mm=float((xy_window[-1, 1] - xy_window[0, 1]) * 1000))
    return row


def _count(rows):
    return dict(n=len(rows), success=sum(r["success"] for r in rows))


def _stratify(rows, field):
    keys = sorted({r[field] for r in rows})
    return {key: _count([r for r in rows if r[field] == key]) for key in keys}


def _correlate(rows, fields):
    out = {}
    labels = [r["success"] for r in rows]
    for field in fields:
        x = [r[field] for r in rows]
        out[field] = float(spearmanr(x, labels).statistic) if len(set(x)) > 1 and len(set(labels)) > 1 else None
    return out


def _groups(rows, pad_key, hold_key, long_frames):
    counts = dict()
    for lower, upper, label in ((0, 0, "0"), (1, 2, "1–2"), (3, 4, "3–4"), (5, 17, "5+")):
        counts[label] = _count([r for r in rows if lower <= r[pad_key] <= upper])
    hold = {label: _count([r for r in rows if lo <= r[hold_key] <= hi]) for lo, hi, label in
            ((0, 0, "0"), (1, long_frames - 1, "short"), (long_frames, 9999, "long"))}
    detailed_hold = {label: _count([r for r in rows if lo <= r[hold_key] <= hi]) for lo, hi, label in
                     ((0, 0, "0"), (1, 4, "1–4"), (5, 9, "5–9"), (10, 9999, "10+"))}
    joint = {
        (f"{'3+' if high else '1–2'}_pads_{'long' if long else 'short'}"):
        _count([r for r in rows if r[pad_key] > 0 and (r[pad_key] >= 3) == high and
                (r[hold_key] >= long_frames) == long])
        for high in (False, True) for long in (False, True)
    }
    return dict(max_pads=counts, hold=hold, hold_frames=detailed_hold, joint=joint)


def _by_outcome(rows, fields):
    return {
        name: {field: _stats(r.get(field) for r in rows if r["success"] == success) for field in fields}
        for name, success in (("success", True), ("failure", False))
    }


def _yaw_width_ratios(assets):
    """Measure the range of directional widths of each upright footprint."""
    angle = np.deg2rad(np.arange(180))
    directions = np.stack((np.cos(angle), np.sin(angle)))
    ratios = {}
    for asset in assets:
        name = asset["asset_name"]
        if name not in ratios:
            widths = np.ptp(np.asarray(asset["visual_footprint_vertices"]) @ directions, axis=0)
            ratios[name] = float(widths.max() / widths.min())
    return ratios


def _summarize(rows, dt, assets):
    phases = {stage: _count([r for r in rows if r[stage]]) for stage in STAGE_FIELDS}
    phases["close_without_touch"] = _count([r for r in rows if r["approached"] and not r["touched"]])
    phases["touch_without_half_clearance"] = _count([r for r in rows if r["touched"] and not r["cleared_half_after_touch"]])
    phases["movement_without_half_clearance"] = _count([r for r in rows if r["moved_20_mm_after_touch"]
                                                        and not r["cleared_half_after_touch"]])
    phases["improved_20_pp_after_touch"] = _count([r for r in rows if r["improved_20_pp_after_touch"]])
    phases["winning_episode_touched"] = _count([r for r in rows if r["winning_episode_touched"]])
    landmarks = {}
    for t in LANDMARKS_S:
        prefix = f"at_{t:g}_s_"
        cohort = [r for r in rows if r[prefix + "status"] == "eligible"]
        pad_key, hold_key = prefix + "max_pads", prefix + "longest_touch_frames"
        contact = [r for r in cohort if r[pad_key] > 0]
        comparable_peak = [r for r in cohort if r[pad_key] >= 3]
        landmarks[f"{t:g}"] = dict(
            eligibility=_stratify(rows, prefix + "status"),
            **_groups(cohort, pad_key, hold_key, round(.1 / dt)),
            rank_correlation=_correlate(cohort, (pad_key, hold_key)),
            tactile_present_rank_correlation=_correlate(contact, (pad_key, hold_key)),
            max_pads_by_near_side={side: _groups([r for r in cohort if r["near_side"] == side],
                                                pad_key, hold_key, round(.1 / dt))["max_pads"]
                                   for side in ("left", "right")},
            at_least_three_pads_by_sustained_contact={
                key: _count([r for r in comparable_peak if
                             (r[prefix + "longest_three_pad_frames"] >= round(.1 / dt)) == sustained])
                for key, sustained in (("sustained", True), ("not_sustained", False))
            },
            scene_progress={stage: _count([r for r in rows if r[f"by_{t:g}_s_{stage}"]])
                            for stage in ("touched", "sustained")} | {
                                "approached": _count([r for r in rows if r["first_approach_s"] is not None
                                                      and r["first_approach_s"] <= t])
                            },
        )
    aligned = [r for r in rows if r["first_touch_window"] == "eligible"]
    fields = ("first_touch_mean_pads", "first_touch_max_pads", "first_touch_longest_frames",
              "first_touch_longest_three_pad_frames", "first_touch_clearance_gain_pp", "first_touch_xy_path_mm",
              "first_touch_delta_y_mm")
    widths = _yaw_width_ratios(assets)
    for r in rows:
        r["round_body"] = "round" if widths[r["object"]] <= ROUND_WIDTH_RATIO else "nonround"
    return dict(
        scenes=_count(rows), stages=phases, stage_timing_s=_by_outcome(rows, ("first_approach_s", "first_contact_s")),
        landmarks=landmarks,
        after_first_tactile=dict(eligibility=_stratify(rows, "first_touch_window"),
                                 measurements=_by_outcome(aligned, fields),
                                 by_near_side={side: _by_outcome([r for r in aligned if r["near_side"] == side], fields)
                                               for side in ("left", "right")},
                                 rank_correlation=_correlate(aligned, fields),
                                 groups=_groups(aligned, "first_touch_max_pads", "first_touch_longest_frames", round(.1 / dt))),
        shape=_stratify(rows, "shape"), object_type=_stratify(rows, "object"),
        shape_by_near_side={side: _stratify([r for r in rows if r["near_side"] == side], "shape") for side in ("left", "right")},
        shape_touch={shape: _count([r for r in rows if r["shape"] == shape and r["touched"]])
                     for shape in sorted(set(SHAPES.values()))},
        round_vs_nonround=_stratify(rows, "round_body"),
        round_by_near_side={side: _stratify([r for r in rows if r["near_side"] == side], "round_body")
                            for side in ("left", "right")},
        round_excluding_seed_42=_stratify([r for r in rows if r["seed"] != 42], "round_body"),
        round_body_max_width_ratio=ROUND_WIDTH_RATIO,
        yaw_footprint_width_ratios=widths,
        control_dt_s=dt,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--layout-assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--legacy-layout-source", type=Path, default=DEFAULT_LAYOUT_SOURCE)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    evaluation = args.evaluation or args.recordings / "evaluation_metrics_qc_latest"
    output = args.output_dir or args.recordings / "evaluation_discussion"
    with (evaluation / "scenes.csv").open(newline="", encoding="utf-8") as handle:
        decisions = [r for r in csv.DictReader(handle) if r["status"] in ("success", "failure")]
    audits = {(r["recording"], r["scene"]): r for r in
              json.loads((evaluation / "quality_control.json").read_text(encoding="utf-8"))}
    groups = defaultdict(dict)
    for decision in decisions:
        groups[decision["recording"]][int(decision["scene"])] = decision
    layout = ArchivedLayout(args.layout_assets, args.legacy_layout_source)
    cache = args.recordings / ".multiview_assessment_cache"
    cache.mkdir(parents=True, exist_ok=True)
    geometry = FootprintGeometry(cache)
    rows, clocks = [], set()
    for recording, selected in groups.items():
        with _open_recording(args.recordings / recording) as (h5, meta, _):
            clocks.add(float(meta["step_dt_s"]))
            for scene in meta["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in selected:
                    rows.append(_inspect(h5, meta, scene, selected[number], audits[recording, number], layout, geometry))
    if not rows or len(rows) != len(decisions) or len(clocks) != 1:
        raise ValueError("Expected one recorded trace per evaluated Scene with a common time step.")
    summary = _summarize(rows, clocks.pop(), layout.assets)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "stage_scene_comparisons.csv", rows)
    (output / "stage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                               encoding="utf-8")
    if args.plot:
        from plot_multiview_stages import write_stage_figures

        write_stage_figures(summary, rows, output)
    print(json.dumps(summary["stages"], ensure_ascii=False))


if __name__ == "__main__":
    main()
