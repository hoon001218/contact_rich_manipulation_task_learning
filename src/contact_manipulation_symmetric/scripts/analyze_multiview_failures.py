"""Find where failed Scenes stopped progressing, without extrapolating past resets."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from analyze_multiview_conditions import _prefix, _stats, _write_csv
from analyze_multiview_stages import CLOSE_MM, _pad_box_distances
from evaluate_multiview_archive import AREA_ZERO_M2, SAFETY_FLAGS, _open_recording
from multiview_offline_geometry import DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE, ArchivedLayout, FootprintGeometry


def _key(row):
    return row["recording"], int(row["scene"])


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {_key(row): row for row in csv.DictReader(stream)}


def _inspect(h5, meta, scene, decision, audit, stage, layout, geometry):
    first = scene["first_frame"]
    count = scene["frame_count"]
    frames = slice(first, first + count)
    ids = np.flatnonzero(h5["object_active"][first])
    blocker = np.flatnonzero(h5["object_blocker"][first, ids]).item()
    target = np.flatnonzero(h5["object_target"][first, ids]).item()
    blocker_id = ids[blocker]
    _, reset, _, shelf, access, _ = layout.scene(h5, scene, meta, ids, target)
    corners = h5["object_obb_corners_w"][frames][:, ids].astype(float)
    valid = h5["object_obb_valid"][frames][:, ids].all(axis=1) & np.isfinite(corners).all(axis=(1, 2, 3))
    corners[~valid] = reset
    overlap = geometry.overlap(corners[:, blocker], access)
    baseline = float(geometry.overlap(reset[blocker:blocker + 1], access)[0])
    clearance = 100 * (1 - overlap / baseline)
    retention = geometry.measure(corners, blocker, reset)[:, 0] > 1.e-8
    volume = meta["cameras"]["top_working_volume"]
    lower = np.array((shelf[0], shelf[2], volume["shelf_top"] - .005))
    upper = np.array((shelf[1], shelf[3], volume["ceiling"] + .005))
    supported = (corners[:, blocker] >= lower).all(axis=(1, 2)) & (corners[:, blocker] <= upper).all(axis=(1, 2))
    episode = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    boundaries = np.r_[0, np.flatnonzero(np.diff(episode)) + 1, count]
    starts = np.repeat(boundaries[:-1], np.diff(boundaries))
    clean = (steps[starts] == 1) & ~np.isin(episode, [int(key) for key in audit["episode_issues"]])
    flags = dict(zip(meta["telemetry"]["failure_reason_names"], h5["task_failure_reasons"][frames].T))
    accepted = valid & ~flags["invalid_state"]
    for event in audit["evidence"]:
        if event["kind"] == "collider_pass_through":
            accepted &= (episode != event["episode_index"]) | (np.arange(count) < event["frame"])
    safe = accepted & retention & h5["task_target_protected"][frames]
    for name in SAFETY_FLAGS:
        safe &= ~flags[name]
    usable = _prefix(safe, clean, supported, boundaries)
    checked = _prefix(accepted, clean, np.ones(count, dtype=bool), boundaries)
    zero = checked & (overlap <= AREA_ZERO_M2)
    if (usable & zero).any():
        raise ValueError(f"Unexpected success in {_key(decision)}.")

    terminal = h5["termination_terms"][frames]
    term_names = meta["telemetry"]["termination_term_names"]
    endpoints = [(start, end) for start, end in zip(boundaries[:-1], boundaries[1:]) if clean[start]]
    episode_end = {episode[start]: end for start, end in endpoints}
    reasons = {episode[start]: [name for name, active in zip(term_names, terminal[end - 1]) if active] or ["capture_end"]
               for start, end in endpoints}
    dt = float(meta["step_dt_s"])
    best = int(decision["endpoint_frame"])
    contact = h5["tactile_blocker_contact"][frames]
    ids_at_contact = h5["tactile_blocker_collection_index"][frames]
    valid_tactile = h5["tactile_blocker_valid"][frames]
    pads = (contact & (ids_at_contact == blocker_id) & valid_tactile).sum(axis=1)
    lateral = h5["object_obb_center_w"][frames, blocker_id, 1].astype(float)
    first_lateral_side = None
    for start, end in endpoints:
        touched = np.flatnonzero(usable[start:end] & (pads[start:end] > 0))
        if not len(touched):
            continue
        begin = start + touched[0]
        delta = lateral[begin:end] - lateral[begin]
        crossed = np.flatnonzero(usable[begin:end] & (abs(delta) >= .010))
        if len(crossed):
            first_lateral_side = "left" if delta[crossed[0]] < 0 else "right"
            break
    if decision["phase"] == "no_tactile":
        pad_positions = h5["tactile_pad_pose_w"][frames, :, :3]
        distance = _pad_box_distances(corners[:, blocker], pad_positions)
        known_tactile = valid_tactile.all(axis=1)
        after_approach = []
        for start, end in endpoints:
            close = np.flatnonzero(usable[start:end] & (distance[start:end] <= CLOSE_MM))
            if len(close):
                trial_tail = slice(start + close[0], end)
                after_approach.append(int(np.count_nonzero(usable[trial_tail] & known_tactile[trial_tail])) * dt)
        opportunity = max(after_approach, default=0.)
    else:
        opportunity = None
    end = int(episode_end[episode[best]])
    unavailable = np.flatnonzero(~usable[best+1:end])
    continuous = int(unavailable[0]) if len(unavailable) else end - 1 - best
    row = dict(
        recording=decision["recording"], scene=int(decision["scene"]), seed=int(decision["seed"]),
        phase=decision["phase"], near_side=stage["near_side"], straight_lateral_path=decision["straight_lateral_path"],
        reached_zero=bool(zero.any()), reached_zero_on_shelf=bool((zero & supported).any()),
        footprint_only_relax_passes=decision["ignore_footprint_retention"] == "True",
        target_only_relax_passes=decision["ignore_target_protection"] == "True",
        best_improvement_pct=float(decision["best_improvement_pct"]),
        best_frame=best, best_episode_start=int(starts[best]), best_episode_end=int(end-1),
        best_termination="+".join(reasons[episode[best]]),
        best_to_terminal_s=round((end-1-best)*dt, 4),
        continuous_usable_after_best_s=round(continuous*dt, 4),
        first_10_mm_lateral_side_after_tactile=first_lateral_side,
        longest_usable_after_approach_no_tactile_s=opportunity,
        moved_20_mm_after_tactile=stage["moved_20_mm_after_touch"] == "True",
        observed_attempts=len(reasons), observed_terminations="|".join(sorted({name for names in reasons.values() for name in names})),
    )
    assert np.isclose(max(0., clearance[best]), row["best_improvement_pct"], atol=.002), row
    return row


def _summarize(rows):
    no_tactile = [r for r in rows if r["phase"] == "no_tactile"]
    near = [r for r in rows if r["best_improvement_pct"] >= 90]
    near_timeout = [r for r in near if r["best_termination"] == "time_out"]
    speed = [r for r in rows if r["best_termination"] == "hand_velocity"]
    right_tactile = [r for r in rows if r["near_side"] == "right" and r["phase"] != "no_tactile"]
    phases = {}
    for label in ("no_tactile", "tactile_under_half", "tactile_at_least_half"):
        group = [r for r in rows if r["phase"] == label]
        phases[label] = dict(n=len(group),
                             best_termination=dict(Counter(r["best_termination"] for r in group)),
                             n_moved_20_mm_after_tactile=sum(r["moved_20_mm_after_tactile"] for r in group),
                             near_side=dict(Counter(r["near_side"] for r in group)))
    return dict(
        scenes=len(rows), attempts=sum(r["observed_attempts"] for r in rows),
        phases=phases,
        reached_zero=sum(r["reached_zero"] for r in rows),
        reached_zero_on_shelf=sum(r["reached_zero_on_shelf"] for r in rows),
        footprint_only_relax_passes=sum(r["footprint_only_relax_passes"] for r in rows),
        target_only_relax_passes=sum(r["target_only_relax_passes"] for r in rows),
        best_terminations=dict(Counter(r["best_termination"] for r in rows)),
        scenes_with_any_termination=dict(Counter(reason for row in rows for reason in row["observed_terminations"].split("|"))),
        no_tactile_later_observed_s=_stats(r["longest_usable_after_approach_no_tactile_s"] for r in no_tactile),
        no_tactile_at_least_1_s_after_approach=sum(r["longest_usable_after_approach_no_tactile_s"] >= 1 for r in no_tactile),
        no_tactile_at_least_2_s_after_approach=sum(r["longest_usable_after_approach_no_tactile_s"] >= 2 for r in no_tactile),
        speed_ended_within_point_1_s=sum(r["best_to_terminal_s"] <= .1 for r in speed),
        speed_best_to_terminal_s=_stats(r["best_to_terminal_s"] for r in speed),
        right_near_first_lateral_side_after_tactile=dict(Counter(
            r["first_10_mm_lateral_side_after_tactile"] or "under_10_mm" for r in right_tactile)),
        near_90=dict(n=len(near), termination=dict(Counter(r["best_termination"] for r in near)),
                     zero_reached=sum(r["reached_zero"] for r in near),
                     timeout_best_to_terminal_s=_stats(r["best_to_terminal_s"] for r in near_timeout),
                     timeout_continuous_usable_after_best_s=_stats(
                         r["continuous_usable_after_best_s"] for r in near_timeout),
                     timeout_usable_at_least_1_s=sum(r["continuous_usable_after_best_s"] >= 1 for r in near_timeout)),
    )


def _plot(summary, rows, output):
    from plot_multiview_conditions import AMBER, BLUE, GREEN, GRAY, _configure

    plt = _configure()
    fig, (progress, remaining) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    phases = list(summary["phases"].values())
    x = np.arange(len(phases))
    base = np.zeros(len(phases))
    for term, label, color in (("time_out", "시간 종료", BLUE), ("hand_velocity", "팔 과속", AMBER),
                               ("target_displacement", "Target 변위·회전", GREEN), ("other", "특이점·낙하", GRAY)):
        counts = [(p["best_termination"].get(term, 0) if term != "other" else
                   sum(p["best_termination"].get(t, 0) for t in ("singularity", "object_drop"))) for p in phases]
        progress.bar(x, counts, bottom=base, width=.61, label=label, color=color)
        for xx, yy, n in zip(x, base, counts):
            if n >= 4:
                progress.text(xx, yy+n/2, str(n), ha="center", va="center", color="white")
        base += counts
    for xx, n in zip(x, base):
        progress.text(xx, n+1.2, f"{int(n)}개", ha="center")
    progress.set(title="(a) 실패 단계와 최고 개선 시도의 종료", ylabel="실패 Scene 수", ylim=(0, 60),
                 xticks=x, xticklabels=["tactile 미검출", "접촉 후\n겹침 50% 미만 제거", "접촉 후\n겹침 50% 이상 제거"])
    progress.legend(loc="upper center", ncols=2, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.15))

    eligible = [r for r in rows if r["best_improvement_pct"] >= 90 and r["best_termination"] == "time_out"]
    if eligible:
        total = [r["best_to_terminal_s"] for r in eligible]
        useful = [r["continuous_usable_after_best_s"] for r in eligible]
        limit = max(total) + .3
        remaining.plot([0, limit], [0, limit], color=GRAY, ls="--", lw=1)
        remaining.scatter(total, useful, color=BLUE, s=45, alpha=.8)
        remaining.scatter([np.median(total)], [np.median(useful)], color=AMBER, marker="D", s=48, label="두 시간의 중앙값")
        remaining.set(xlim=(-.15, limit), ylim=(-.15, limit), xlabel="최고 개선 이후 종료까지 기록 (s)",
                      ylabel="그중 연속으로 조건을 만족한 시간 (s)", title=f"(b) 90% 이상 개선 후 시간 종료 (n={len(eligible)})")
        remaining.legend(loc="upper left", frameon=False, fontsize=9)
        remaining.grid(alpha=.48)
    folder = output / "manuscript_figures"
    folder.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"failure_stage_diagnostics.{ext}", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    recordings = args.recordings
    evaluation = recordings / "evaluation_metrics_qc_latest"
    output = recordings / "evaluation_discussion"
    comparisons = _read_csv(output / "scene_comparisons.csv")
    stages = _read_csv(output / "stage_scene_comparisons.csv")
    audits = {_key(r): r for r in json.loads((evaluation / "quality_control.json").read_text())}
    grouped = {}
    for key, decision in comparisons.items():
        if decision["status"] != "failure":
            continue
        stage = stages[key]
        decision["phase"] = ("no_tactile" if stage["touched"] != "True" else
                             "tactile_at_least_half" if stage["cleared_half_after_touch"] == "True" else "tactile_under_half")
        grouped.setdefault(key[0], {})[key[1]] = decision
    layout = ArchivedLayout(DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE)
    geometry = FootprintGeometry(recordings / ".multiview_assessment_cache")
    rows = []
    for recording, selected in grouped.items():
        with _open_recording(recordings / recording) as (h5, metadata, _):
            for scene in metadata["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in selected:
                    key = recording, number
                    rows.append(_inspect(h5, metadata, scene, selected[number], audits[key], stages[key], layout, geometry))
    if not rows or len(rows) != sum(map(len, grouped.values())):
        raise ValueError("Expected a valid telemetry trace for each failed Scene.")
    summary = _summarize(rows)
    _write_csv(output / "failure_diagnostics_by_scene.csv", rows)
    (output / "failure_diagnostics_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot:
        _plot(summary, rows, output)


if __name__ == "__main__":
    main()
