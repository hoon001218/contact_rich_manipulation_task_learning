"""Compare initial neighbor locations and large XY displacements across a multiview evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from analyze_multiview_conditions import _write_csv
from analyze_multiview_contact_phases import BLOCKER_MOVE_MM, _onset
from evaluate_multiview_archive import _open_recording


THRESHOLD_MM = 50.0
BIN_MM = 50
MIN_BIN_COUNT = 20


def _scene_samples(h5, meta, scene, decision, audit):
    first = scene["first_frame"]
    count = scene["frame_count"]
    if not scene["encoding_complete"] or count != meta["steps_per_scene"]:
        raise ValueError(f"Inconsistent completed scene in evaluation: {scene['scene_generation']}.")

    indices = np.arange(count)
    frames = slice(first, first + count)
    active = h5["object_active"][frames]
    if not (active == active[0]).all():
        raise ValueError(f"Active objects changed within scene {scene['scene_generation']}.")
    ids = np.flatnonzero(active[0])
    blocker = np.flatnonzero(h5["object_blocker"][first, ids]).item()
    target = np.flatnonzero(h5["object_target"][first, ids]).item()
    neighbors = np.flatnonzero((np.arange(len(ids)) != blocker) & (np.arange(len(ids)) != target))
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    bounds = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, count]
    starts = bounds[:-1]
    reset = h5["object_initial_obb_center_w"][first + starts][:, ids, :2].astype(float)
    offsets = (reset - reset[:, blocker:blocker + 1]) * 1000
    if not np.allclose(offsets, offsets[0], rtol=0, atol=0.1):
        raise ValueError(f"Initial relative placement changed within scene {scene['scene_generation']}.")

    origins = h5["env_origin_w"][first + starts, :2].astype(float)
    reset_world = np.repeat(reset + origins[:, None], np.diff(bounds), axis=0)
    center = h5["object_obb_center_w"][frames][:, ids, :2].astype(float)
    valid = h5["object_obb_valid"][frames][:, ids].all(axis=1) & np.isfinite(center).all(axis=(1, 2))
    invalid_state_id = meta["telemetry"]["failure_reason_names"].index("invalid_state")
    valid &= ~h5["task_failure_reasons"][frames, invalid_state_id]
    ignored_episodes = set(map(int, audit["episode_issues"]))
    for event in audit["evidence"]:
        if event["kind"] == "collider_pass_through":
            valid &= (episodes != event["episode_index"]) | (indices < event["frame"])
    for start, end in zip(starts, bounds[1:]):
        valid[start:end] &= steps[start] == 1 and episodes[start] not in ignored_episodes
        valid[start:end] = np.logical_and.accumulate(valid[start:end])

    success = decision["status"] == "success"
    arrival = int(decision["arrival_frame"]) if success else count - 1
    observed = valid & (indices <= arrival)
    if not observed.any() or (success and not observed[arrival]):
        raise ValueError(f"No usable outcome window for {decision['recording']}/{decision['scene']}.")
    # Include physical terminal samples. Drop/footprint constraints describe the
    # outcome of a trial and do not remove a physically observed perturbation.
    distance = np.linalg.norm(center - reset_world, axis=2) * 1000
    peaks = np.where(observed[:, None], distance, -np.inf).argmax(axis=0)
    full = distance[valid].max(axis=0)
    winning = distance[observed & (episodes == episodes[arrival])].max(axis=0) if success else None
    hits = valid[:, None] & (distance >= THRESHOLD_MM)
    first_hits = np.where(hits.any(axis=0), hits.argmax(axis=0), count)
    tactile = h5["tactile_blocker_contact"][frames]
    tactile_valid = h5["tactile_blocker_valid"][frames]
    tactile_objects = h5["tactile_blocker_collection_index"][frames]
    blocker_contact = (tactile & tactile_valid & (tactile_objects == ids[blocker])).any(axis=1)
    approach = np.zeros(count, dtype=bool)
    for start, end in zip(starts, bounds[1:]):
        usable = np.count_nonzero(observed[start:end])
        tactile_hits = np.flatnonzero(blocker_contact[start:start + usable])
        _, moving = _onset(distance[start:start + usable, blocker], BLOCKER_MOVE_MM)
        first_touch = tactile_hits[0] if len(tactile_hits) else usable
        approach[start:start + min(first_touch, usable if moving is None else moving)] = True
    names = meta["telemetry"]["object_names"]
    for i in neighbors:
        frame = peaks[i]
        hit = first_hits[i]
        x, y = map(float, offsets[0, i])
        peak_mm = float(distance[frame, i])
        yield dict(
            recording=decision["recording"], seed=int(decision["seed"]), scene=int(decision["scene"]),
            status=decision["status"], blocker=names[ids[blocker]], neighbor=names[ids[i]],
            initial_lateral_mm=y, initial_depth_mm=-x, initial_radius_mm=float(np.hypot(x, y)),
            peak_xy_mm=peak_mm, moved_at_least_50_mm=peak_mm >= THRESHOLD_MM,
            peak_episode=int(episodes[frame]), peak_scene_frame=int(frame),
            peak_shift_lateral_mm=float((center[frame, i, 1] - reset_world[frame, i, 1]) * 1000),
            peak_shift_depth_mm=float((reset_world[frame, i, 0] - center[frame, i, 0]) * 1000),
            first_50_mm_scene_frame=int(hit) if hit < count else None,
            first_50_mm_episode=int(episodes[hit]) if hit < count else None,
            reached_50_mm_during_approach=bool(approach[hit]) if hit <= arrival else None,
            first_success_episode=int(episodes[arrival]) if success else None,
            full_scene_peak_xy_mm=float(full[i]),
            winning_episode_peak_xy_mm=float(winning[i]) if success else None,
            outcome_observation_frames=int(observed.sum()), full_observation_frames=int(valid.sum()),
        )


def _summary(rows):
    groups = []
    for status, cohort in (("all", rows),
                           ("success", [row for row in rows if row["status"] == "success"]),
                           ("failure", [row for row in rows if row["status"] == "failure"])):
        moved = [row for row in cohort if row["moved_at_least_50_mm"]]
        full_scene = [row for row in cohort if row["full_scene_peak_xy_mm"] >= THRESHOLD_MM]
        after_arrival = [row for row in full_scene if not row["moved_at_least_50_mm"]]
        group = dict(status=status, scenes=len({(row["recording"], row["scene"]) for row in cohort}),
                     neighbors=len(cohort), moved=len(moved),
                     moved_scenes=len({(row["recording"], row["scene"]) for row in moved}),
                     reached_50_mm_during_approach=sum(row["reached_50_mm_during_approach"] for row in moved),
                     full_scene_moved=len(full_scene),
                     full_scene_moved_scenes=len({(row["recording"], row["scene"]) for row in full_scene}),
                     first_50_mm_after_arrival_in_success_episode=sum(
                         row["first_50_mm_episode"] == row["first_success_episode"] for row in after_arrival),
                     winning_episode_moved=sum((row["winning_episode_peak_xy_mm"] or 0) >= THRESHOLD_MM
                                               for row in cohort) if status == "success" else None)
        groups.append(group)
    masks = {
        "front_left": lambda r: r["initial_depth_mm"] < 0 and r["initial_lateral_mm"] < 0,
        "front_right": lambda r: r["initial_depth_mm"] < 0 and r["initial_lateral_mm"] >= 0,
        "rear_left": lambda r: r["initial_depth_mm"] >= 0 and r["initial_lateral_mm"] < 0,
        "rear_right": lambda r: r["initial_depth_mm"] >= 0 and r["initial_lateral_mm"] >= 0,
        "within_150_mm": lambda r: r["initial_radius_mm"] <= 150,
        "beyond_150_mm": lambda r: r["initial_radius_mm"] > 150,
    }
    regions = []
    for status in ("all", "success", "failure"):
        cohort = [row for row in rows if status == "all" or row["status"] == status]
        total_moved = sum(row["moved_at_least_50_mm"] for row in cohort)
        for name, mask in masks.items():
            selected = [row for row in cohort if mask(row)]
            moved = sum(row["moved_at_least_50_mm"] for row in selected)
            full_moved = sum(row["full_scene_peak_xy_mm"] >= THRESHOLD_MM for row in selected)
            regions.append(dict(status=status, position=name, neighbors=len(selected), moved=moved,
                                initial_share_pct=100 * len(selected) / len(cohort) if cohort else None,
                                moved_share_pct=100 * moved / total_moved if total_moved else None,
                                moved_rate_pct=100 * moved / len(selected) if selected else None,
                                full_scene_moved=full_moved,
                                full_scene_moved_rate_pct=100 * full_moved / len(selected) if selected else None))
    return groups, regions


def _plot(rows, output):
    from plot_multiview_conditions import _configure

    plt = _configure()
    from matplotlib.colors import LogNorm, Normalize

    points = np.array([(row["initial_lateral_mm"], row["initial_depth_mm"]) for row in rows])
    moved = np.array([row["moved_at_least_50_mm"] for row in rows])
    edges = [np.arange(np.floor(low / BIN_MM) * BIN_MM, np.ceil(high / BIN_MM) * BIN_MM + BIN_MM, BIN_MM)
             for low, high in zip(points.min(axis=0), points.max(axis=0))]
    counts = np.histogram2d(*points.T, bins=edges)[0]
    large_counts = np.histogram2d(*points[moved].T, bins=edges)[0]
    rate = np.divide(100 * large_counts, counts, out=np.zeros_like(counts), where=counts > 0)
    rate = np.ma.masked_where(counts < MIN_BIN_COUNT, rate)
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 9.25), sharex=True, sharey=True, layout="constrained")
    for ax, values, cmap, norm, title, unit in zip(
        axes, (np.ma.masked_equal(counts, 0), np.ma.masked_equal(large_counts, 0), rate),
        ("Blues", "Oranges", "YlOrRd"),
        (LogNorm(1, max(2, counts.max())), Normalize(0, max(1, large_counts.max())),
         Normalize(0, max(1, rate.max()) if rate.count() else 1)),
        (f"주변 물체 전체의 초기 위치  (n = {len(rows):,})",
         f"50 mm 이상 움직인 주변 물체의 초기 위치  (n = {moved.sum():,})",
         f"위치별 50 mm 이상 이동 비율  (구간 내 물체 {MIN_BIN_COUNT}개 이상)"),
        ("물체 수 · 로그 눈금", "물체 수", "이동 비율 (%)"),
    ):
        mesh = ax.pcolormesh(*edges, values.T, cmap=cmap, norm=norm, edgecolors="#ffffff", linewidth=.6)
        ax.axhline(0, lw=.8, color="#354454", alpha=.65)
        ax.axvline(0, lw=.8, color="#354454", alpha=.65)
        ax.scatter(0, 0, c="#202e3c", s=34, marker="+", linewidth=1.8, zorder=4)
        ax.set(aspect="equal", ylabel="앞 (−) / 뒤 (+) [mm]", title=title)
        fig.colorbar(mesh, ax=ax, shrink=.94, label=unit)
    axes[-1].set_xlabel("왼쪽 (−) / 오른쪽 (+) [mm], Blocker 초기 중심 기준")
    fig.savefig(output / "neighbor_initial_location_distribution.png", dpi=180)
    fig.savefig(output / "neighbor_initial_location_distribution.pdf")
    plt.close(fig)

    full_moved = np.array([row["full_scene_peak_xy_mm"] >= THRESHOLD_MM for row in rows])
    full_counts = np.histogram2d(*points[full_moved].T, bins=edges)[0]
    full_rate = np.divide(100 * full_counts, counts, out=np.zeros_like(counts), where=counts > 0)
    full_rate = np.ma.masked_where(counts < MIN_BIN_COUNT, full_rate)
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True, sharey=True, layout="constrained")
    norm = Normalize(0, max(1, rate.max(), full_rate.max()) if rate.count() else 1)
    for ax, values, title in zip(axes, (rate, full_rate),
                                 (f"성공은 최초 확보까지, 실패는 관측 종료까지  (n = {moved.sum():,})",
                                  f"성공·실패 모두 장면 8초 전체  (n = {full_moved.sum():,})")):
        mesh = ax.pcolormesh(*edges, values.T, cmap="YlOrRd", norm=norm, edgecolors="#ffffff", linewidth=.6)
        ax.axhline(0, lw=.8, color="#354454", alpha=.65)
        ax.axvline(0, lw=.8, color="#354454", alpha=.65)
        ax.scatter(0, 0, c="#202e3c", s=34, marker="+", linewidth=1.8, zorder=4)
        ax.set(aspect="equal", ylabel="앞 (−) / 뒤 (+) [mm]", title=title)
    fig.colorbar(mesh, ax=axes, shrink=.94, label="50 mm 이상 이동 비율 (%)")
    axes[-1].set_xlabel("왼쪽 (−) / 오른쪽 (+) [mm], Blocker 초기 중심 기준")
    fig.savefig(output / "neighbor_location_by_observation_window.png", dpi=180)
    plt.close(fig)


def _success_distances(rows, output):
    """Compare initial center distances in each scene's first successful episode."""
    from plot_multiview_conditions import AMBER, BLUE, _configure

    success = [row for row in rows if row["status"] == "success"]
    if not success:
        return
    radius = np.array([row["initial_radius_mm"] for row in success])
    moved = np.array([row["winning_episode_peak_xy_mm"] >= THRESHOLD_MM for row in success])
    edges = (0, 100, 150, 200, 250, np.inf)
    labels = ("<100", "100–150", "150–200", "200–250", "≥250")
    counts = np.histogram(radius, bins=edges)[0]
    moved_counts = np.histogram(radius[moved], bins=edges)[0]
    rates = np.divide(100 * moved_counts, counts, out=np.zeros_like(counts, dtype=float), where=counts > 0)
    _write_csv(output / "success_neighbor_distance_bands.csv", [
        dict(distance_mm=label, neighbors=int(count), moved_at_least_50_mm=int(moved_count),
             moved_rate_pct=float(rate) if count else None)
        for label, count, moved_count, rate in zip(labels, counts, moved_counts, rates, strict=True)
    ])

    plt = _configure()
    fig, (ecdf, bars) = plt.subplots(1, 2, figsize=(11.6, 4.4), layout="constrained")
    upper = max(250, np.ceil(radius.max() / BIN_MM) * BIN_MM)
    for values, label, color in ((radius, "전체 주변 물체", BLUE), (radius[moved], "50 mm 이상 이동", AMBER)):
        if len(values):
            sorted_values = np.sort(values)
            ecdf.step(np.r_[0, sorted_values, upper], np.r_[np.linspace(0, 100, len(values) + 1), 100],
                      where="post", lw=2.2, color=color, label=f"{label} (n = {len(values):,})")
    ecdf.axvline(200, ls=":", lw=1, color="#698095")
    ecdf.set(title="초기 거리의 누적분포", xlabel="Blocker와 주변 물체의 초기 중심 간 거리 (mm)",
             ylabel="누적 비율 (%)", xlim=(0, upper), ylim=(0, 104))
    ecdf.legend(loc="lower right", frameon=False)
    x = np.arange(len(rates))
    bars.bar(x, rates, width=.66, color=AMBER, zorder=3)
    for i, (rate, numerator, denominator) in enumerate(zip(rates, moved_counts, counts, strict=True)):
        if denominator:
            bars.annotate(f"{rate:.2f}%\n{numerator}/{denominator:,}", (i, rate),
                          xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    bars.set(title="초기 거리 구간별 50 mm 이상 이동 비율", xlabel="초기 중심 간 거리 (mm)",
             ylabel="이동 비율 (%)", xticks=x, xticklabels=labels, ylim=(0, max(1, rates.max() * 1.3)))
    for ax in (ecdf, bars):
        ax.grid(axis="y", zorder=0)
    fig.savefig(output / "success_neighbor_initial_distance.png", dpi=180)
    fig.savefig(output / "success_neighbor_initial_distance.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    evaluation = args.evaluation or args.recordings / "evaluation_metrics_qc_latest"
    output = args.output_dir or args.recordings / "evaluation_discussion" / "neighbor_locations_50mm"
    decisions = defaultdict(dict)
    with (evaluation / "scenes.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["status"] in ("success", "failure"):
                decisions[row["recording"]][int(row["scene"])] = row
    audits = {(entry["recording"], entry["scene"]): entry for entry in
              json.loads((evaluation / "quality_control.json").read_text(encoding="utf-8"))}
    rows, seen = [], set()
    for recording, selected in decisions.items():
        with _open_recording(args.recordings / recording) as (h5, meta, _):
            for scene in meta["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in selected:
                    key = recording, number
                    rows.extend(_scene_samples(h5, meta, scene, selected[number], audits[key]))
                    seen.add(key)
    if len(seen) != sum(map(len, decisions.values())) or not rows:
        raise ValueError("Evaluation does not match the recorded scenes.")
    groups, regions = _summary(rows)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "neighbor_locations.csv", rows)
    _write_csv(output / "spatial_summary.csv", regions)
    (output / "summary.json").write_text(json.dumps(groups, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _plot(rows, output)
    _success_distances(rows, output)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
