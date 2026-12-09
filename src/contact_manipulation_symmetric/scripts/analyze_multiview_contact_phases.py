"""Locate surrounding-object movement relative to Blocker contact and relocation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from analyze_multiview_conditions import _stats, _write_csv
from evaluate_multiview_archive import _open_recording


MOVE_THRESHOLDS_MM = (5, 10, 20)
ONSET_MM = 2.
BLOCKER_MOVE_MM = 5.
TIMING_TOLERANCE_FRAMES = 2
FOLLOW_UP_S = 1.
PHASES = ("before_blocker_contact", "contact_setup", "blocker_moving",
          "movement_boundary", "contact_unobserved", "already_moving_at_reset", "after_arrival")
PHASE_LABELS = ("Blocker tactile 검출 전", "접촉 후 이동 전", "Blocker 이동 시작 후", "이동 시작 ±2프레임", "접촉 신호 누락",
                "첫 프레임부터 변위", "도착 후")


def _onset(distances, threshold):
    """Return the threshold crossing and the first sample of its displacement run."""
    samples = np.flatnonzero(distances >= threshold)
    if not len(samples):
        return None, None
    crossing = int(samples[0])
    earlier = np.flatnonzero(distances[:crossing] < ONSET_MM)
    return crossing, int(earlier[-1]) + 1 if len(earlier) else 0


def _phase(onset, movement, contact, tactile_valid, arrival):
    if arrival is not None and onset > arrival:
        return "after_arrival"
    if onset == 0:
        return "already_moving_at_reset"
    if movement is not None:
        if abs(onset - movement) <= TIMING_TOLERANCE_FRAMES:
            return "movement_boundary"
        if onset > movement:
            return "blocker_moving"
    if contact is not None and onset >= contact:
        return "contact_setup"
    if tactile_valid[:onset + 1].all():
        return "before_blocker_contact"
    return "contact_unobserved"


def _cost_by_phase(cost, displacements, contact):
    steps = np.arange(len(cost))
    contacts = np.flatnonzero(contact)
    movements = np.flatnonzero(displacements >= ONSET_MM)
    has_contact = steps >= (contacts[0] if len(contacts) else len(steps))
    has_movement = steps >= (movements[0] if len(movements) else len(steps))
    phases = {
        "before_either": ~has_contact & ~has_movement,
        "contact_before_motion": has_contact & ~has_movement,
        "motion_before_contact": has_movement & ~has_contact,
        "both_seen_live_contact": has_contact & has_movement & contact,
        "both_seen_no_live_contact": has_contact & has_movement & ~contact,
    }
    return {name: (int(mask.sum()), float(cost[mask].sum())) for name, mask in phases.items()}


def _inspect_scene(h5, metadata, scene, decision, audit, overlaps):
    first, count = scene["first_frame"], scene["frame_count"]
    frames = slice(first, first + count)
    ids = np.flatnonzero(h5["object_active"][first])
    blocker = int(np.flatnonzero(h5["object_blocker"][first, ids])[0])
    target = int(np.flatnonzero(h5["object_target"][first, ids])[0])
    names = [metadata["telemetry"]["object_names"][index] for index in ids]
    arrival = int(decision["arrival_frame"]) if decision["arrival_frame"] else None
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    bounds = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1, count]
    positions = h5["object_obb_center_w"][frames][:, ids, :2]
    reset = h5["object_initial_obb_center_w"][frames][:, ids, :2] + h5["env_origin_w"][frames][:, None, :2]
    displacements = np.linalg.norm(positions - reset, axis=-1) * 1000
    valid = h5["object_obb_valid"][frames][:, ids].all(axis=1) & np.isfinite(displacements).all(axis=1)
    tactile_valid = h5["tactile_blocker_valid"][frames]
    reported_blocker = h5["tactile_blocker_contact"][frames]
    identity = h5["tactile_blocker_collection_index"][frames]
    tactile_valid &= np.where(reported_blocker, identity == ids[blocker], identity == -1)
    tactile = (reported_blocker & tactile_valid).any(axis=1)
    any_contact = h5["tactile_contact"][frames]
    other_pad_signal = (any_contact & tactile_valid & ~reported_blocker).any(axis=1)
    faults = {e["episode_index"]: e["frame"] for e in audit["evidence"] if e["kind"] == "collider_pass_through"}
    censored = {int(episode) for episode in audit["episode_issues"]}
    dt = float(metadata["step_dt_s"])
    events = []
    reward_stages = {}
    components = {}
    for start, end in zip(bounds[:-1], bounds[1:]):
        episode = int(episodes[start])
        if steps[start] != 1 or episode in censored or (arrival is not None and start > arrival):
            continue
        end = min(end, faults.get(episode, end))
        has_arrival = arrival is not None and start <= arrival < end
        if has_arrival:
            end = min(end, arrival + round(FOLLOW_UP_S / dt) + 1)
        if not valid[start:end].all() or start >= end:
            continue
        contact_samples = np.flatnonzero(tactile[start:end])
        contact = int(contact_samples[0]) if len(contact_samples) else None
        _, blocker_motion = _onset(displacements[start:end, blocker], BLOCKER_MOVE_MM)
        arrival_in_episode = arrival - start if has_arrival else None
        pre_end = arrival + 1 if has_arrival else end
        reward_names = metadata["telemetry"]["reward_term_names"]
        if has_arrival and "object_collision" in reward_names:
            reward = h5["reward_contributions"][first + start:first + pre_end, reward_names.index("object_collision")]
            reward_stages = _cost_by_phase(np.maximum(-reward, 0.), displacements[start:pre_end, blocker],
                                           tactile[start:pre_end])
        if has_arrival:
            path = float(decision["blocker_path_mm"])
            direct = float(displacements[arrival, blocker])
            reference = float(decision["shortest_path_mm"]) if decision["blocker_path_ratio"] else None
            earlier_terms, earlier_time = Counter(), Counter()
            names_of_terms = metadata["telemetry"]["termination_term_names"]
            for beginning, ending in zip(bounds[:-1], bounds[1:]):
                if ending > start:
                    break
                flags = h5["termination_terms"][first + ending - 1]
                reasons = "|".join(name for name, flag in zip(names_of_terms, flags) if flag) or "unknown"
                earlier_terms[reasons] += 1
                earlier_time[reasons] += float((ending - beginning) * dt)
            components = dict(
                recording=decision["recording"], seed=int(decision["seed"]), scene=int(decision["scene"]),
                scene_arrival_s=float((arrival + 1) * dt), before_arrival_episode_s=float(start * dt),
                to_first_tactile_s=float((contact + 1) * dt) if contact is not None and contact + start <= arrival else None,
                tactile_to_arrival_s=float((arrival - start - contact) * dt)
                if contact is not None and contact + start <= arrival else None,
                path_mm=path, net_mm=direct, reference_mm=reference,
                observed_path_over_net=path / direct if direct > 0 else None,
                net_over_reference=direct / reference if reference else None,
                actual_over_reference=path / reference if reference else None,
                path_minus_net_mm=path - direct,
                net_minus_reference_mm=direct - reference if reference else None,
                path_minus_reference_mm=path - reference if reference else None,
                prior_segment_end_counts=dict(earlier_terms), prior_segment_time_s=dict(earlier_time),
            )
            post = arrival + round(FOLLOW_UP_S / dt)
            if post < end:
                neighbors = [index for index in range(len(ids)) if index not in (target, blocker)]
                components.update(
                    largest_background_peak_at_arrival_mm=float(displacements[start:pre_end, neighbors].max(initial=0.)),
                    largest_background_peak_after_1_s_mm=float(displacements[start:end, neighbors].max(initial=0.)),
                    target_peak_at_arrival_mm=float(displacements[start:pre_end, target].max()),
                    target_peak_after_1_s_mm=float(displacements[start:end, target].max()),
                    blocker_post_max_mm=float(np.linalg.norm(positions[arrival:end, blocker] -
                                                             positions[arrival, blocker], axis=1).max() * 1000),
                    blocker_tactile_after_1_s=bool(tactile[post]) if tactile_valid[post].all() else None,
                )
        episode_events = overlaps.get(episode, ())
        for index, name in enumerate(names):
            if index == blocker:
                continue
            movement = displacements[start:end, index]
            for threshold in MOVE_THRESHOLDS_MM:
                crossed, onset = _onset(movement, threshold)
                if crossed is None:
                    continue
                earlier_end = max(0, onset - TIMING_TOLERANCE_FRAMES)
                later_end = min(len(movement), onset + TIMING_TOLERANCE_FRAMES + 1)
                nearby = [
                    event for event in episode_events
                    if name in (event["object_a"], event["object_b"])
                    and event["first_frame"] < start + later_end and event["last_frame"] >= start + earlier_end
                ]
                blocker_pair = any(names[blocker] in (event["object_a"], event["object_b"]) for event in nearby)
                if onset != 0:
                    blocker_window = positions[start + earlier_end:start + later_end, blocker]
                    blocker_delta = float(np.linalg.norm(blocker_window[-1] - blocker_window[0]) * 1000)
                else:
                    blocker_delta = None
                events.append(dict(
                    recording=decision["recording"], seed=int(decision["seed"]), scene=int(decision["scene"]),
                    outcome=decision["status"], episode=episode, object_name=name,
                    object_role="target" if index == target else "background", blocker_name=names[blocker],
                    threshold_mm=threshold, onset_frame=int(start + onset), threshold_frame=int(start + crossed),
                    phase=_phase(onset, blocker_motion, contact, tactile_valid[start:end].all(axis=1), arrival_in_episode),
                    blocker_contact_frame=int(start + contact) if contact is not None else None,
                    blocker_motion_frame=int(start + blocker_motion) if blocker_motion is not None else None,
                    arrival_frame=arrival, selected_arrival_episode=has_arrival,
                    reached_through_arrival=start + crossed < pre_end,
                    peak_observed_mm=float(movement.max()), blocker_delta_near_onset_mm=blocker_delta,
                    blocker_tactile_at_onset=bool(tactile[start + onset]),
                    blocker_mesh_overlap_near_onset=blocker_pair,
                    other_mesh_overlap_near_onset=bool(nearby) and any(
                        names[blocker] not in (event["object_a"], event["object_b"]) for event in nearby
                    ),
                    non_blocker_tactile_hint_near_onset=bool(other_pad_signal[start + earlier_end:start + later_end].any()),
                ))
    return events, reward_stages, components


def _load_mesh_events(path):
    groups = defaultdict(lambda: defaultdict(list))
    if not path.is_file():
        return groups
    with path.open(newline="", encoding="utf-8") as handle:
        for event in csv.DictReader(handle):
            if event["kind"] != "confirmed_overlap":
                continue
            for key in ("scene", "episode_index", "first_frame", "last_frame"):
                event[key] = int(event[key])
            groups[event["recording"], event["scene"]][event["episode_index"]].append(event)
    return groups


def _summarize(events, scenes):
    totals = Counter(scene["status"] for scene in scenes)
    summary = dict(cohort=dict(totals), thresholds={}, phases=list(PHASES),
                   blocker_move_threshold_mm=BLOCKER_MOVE_MM, onset_mm=ONSET_MM,
                   ambiguity_window_frames=TIMING_TOLERANCE_FRAMES, post_arrival_s=FOLLOW_UP_S)
    for mm in MOVE_THRESHOLDS_MM:
        events_at_threshold = [event for event in events if event["threshold_mm"] == mm and event["object_role"] == "background"]
        results = {}
        for outcome in ("success", "failure"):
            through = [e for e in events_at_threshold if e["outcome"] == outcome and e["reached_through_arrival"]]
            by_scene = defaultdict(list)
            for event in through:
                by_scene[event["recording"], event["scene"]].append(event)
            first_events = [min(rows, key=lambda r: (r["onset_frame"], r["threshold_frame"]))
                            for rows in by_scene.values()]
            moving = [row for row in through if row["phase"] == "blocker_moving"]
            moving_with_contact = [
                row for row in moving
                if row["blocker_delta_near_onset_mm"] >= ONSET_MM and row["blocker_tactile_at_onset"]
            ]
            results[outcome] = dict(
                total_scenes=totals[outcome], scenes_with_movement=len(by_scene), movement_events=len(through),
                first_movement_scenes_by_phase=dict(Counter(row["phase"] for row in first_events)),
                events_by_phase=dict(Counter(row["phase"] for row in through)),
                scenes_with_blocker_mesh_overlap_in_move_phase=len({
                    (row["recording"], row["scene"]) for row in moving if row["blocker_mesh_overlap_near_onset"]
                }),
                move_phase_events_with_local_blocker_motion_and_contact=len(moving_with_contact),
                move_phase_events_with_local_motion_contact_and_mesh=sum(
                    row["blocker_mesh_overlap_near_onset"] for row in moving_with_contact
                ),
            )
        winning_prefix = [event for event in events_at_threshold if event["selected_arrival_episode"]
                          and event["reached_through_arrival"]]
        winning_scenes = defaultdict(list)
        for event in winning_prefix:
            winning_scenes[event["recording"], event["scene"]].append(event)
        results["selected_success_prefix"] = dict(
            scenes=len(winning_scenes),
            first_movement_scenes_by_phase=dict(Counter(
                min(rows, key=lambda r: (r["onset_frame"], r["threshold_frame"]))["phase"]
                for rows in winning_scenes.values()
            )),
        )
        post = [event for event in events_at_threshold if event["phase"] == "after_arrival"]
        results["after_arrival"] = dict(
            scenes=len({(event["recording"], event["scene"]) for event in post}), movement_events=len(post),
        )
        summary["thresholds"][str(mm)] = results
    return summary


def _metric_components(rows, direction_rows):
    time_keys = ("scene_arrival_s", "before_arrival_episode_s", "to_first_tactile_s", "tactile_to_arrival_s")
    split = float(np.quantile([r["scene_arrival_s"] for r in rows], .75))
    fastest = [r for r in rows if r["scene_arrival_s"] <= split]
    slowest = [r for r in rows if r["scene_arrival_s"] > split]
    path_rows = [r for r in rows if r["actual_over_reference"] is not None and r["observed_path_over_net"] is not None]
    same = [r for r in path_rows if direction_rows.get((r["recording"], r["scene"])) is True]
    different = [r for r in path_rows if direction_rows.get((r["recording"], r["scene"])) is False]
    large = [r for r in path_rows if r["actual_over_reference"] >= 5.]
    path_keys = ("path_mm", "net_mm", "reference_mm", "observed_path_over_net", "net_over_reference",
                 "actual_over_reference", "path_minus_net_mm", "net_minus_reference_mm", "path_minus_reference_mm")
    post = [r for r in rows if "blocker_post_max_mm" in r]
    post_keys = ("largest_background_peak_at_arrival_mm", "largest_background_peak_after_1_s_mm",
                 "target_peak_at_arrival_mm", "target_peak_after_1_s_mm", "blocker_post_max_mm")
    earlier_terms, earlier_time = Counter(), Counter()
    for row in slowest:
        earlier_terms.update(row["prior_segment_end_counts"])
        earlier_time.update(row["prior_segment_time_s"])
    return dict(
        timing=dict(
            slowest_quartile_cutoff_s=split,
            slowest_quartile_prior_segment_end_counts=dict(earlier_terms),
            slowest_quartile_prior_segment_time_s=dict(earlier_time),
            **{name: {key: _stats(r[key] for r in group) for key in time_keys}
               for name, group in (("all", rows), ("other_three_quartiles", fastest), ("slowest_quartile", slowest))},
        ),
        paths={name: {key: _stats(r[key] for r in group) for key in path_keys}
               for name, group in (("reference_available", path_rows), ("same_exit_side", same),
                                   ("different_exit_side", different), ("ratio_at_least_five", large))},
        completed_follow_up={name: {key: _stats(r[key] for r in group) for key in post_keys}
                             for name, group in (("all", post),
                                                 ("contact_at_1_s", [r for r in post if r["blocker_tactile_after_1_s"] is True]),
                                                 ("no_contact_at_1_s", [r for r in post if r["blocker_tactile_after_1_s"] is False]))},
        completed_follow_up_background_peak_increased_10_mm=sum(
            r["largest_background_peak_after_1_s_mm"] - r["largest_background_peak_at_arrival_mm"] >= 10. for r in post
        ),
    )


def _plot(summary, output):
    from plot_multiview_conditions import _configure

    plt = _configure()
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    groups = summary["thresholds"]["10"]
    counts = [groups[key]["first_movement_scenes_by_phase"] for key in ("success", "failure")]
    left = np.zeros(2)
    palette = ("#285c96", "#63a1cb", "#167067", "#b66526", "#a695ab", "#b5bdc8")
    for key, label, color in zip(PHASES[:-1], PHASE_LABELS[:-1], palette):
        values = np.array([count.get(key, 0) for count in counts])
        if not values.any():
            continue
        ax.barh([0, 1], values, left=left, height=.5, label=label, color=color)
        for y, (offset, value) in enumerate(zip(left, values)):
            if value >= 4:
                ax.text(offset + value / 2, y, str(value), ha="center", va="center", color="white")
        left += values
    ax.invert_yaxis()
    labels = [f"성공 ({int(left[0])}/{groups['success']['total_scenes']})",
              f"실패 ({int(left[1])}/{groups['failure']['total_scenes']})"]
    ax.set(yticks=[0, 1], yticklabels=labels, xlabel="해당 단계에서 최초 변위 사건이 시작된 Scene 수",
           title="10 mm 이상 움직인 주변 물체의 첫 변위 사건")
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(.5, -.2), fontsize=9)
    fig.savefig(output / "contact_phase_comparison.png", dpi=170)
    plt.close(fig)


def _plot_metric_components(summary, components, output):
    from plot_multiview_conditions import _configure

    plt = _configure()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
    timing = summary["timing"]
    labels = ("하위 75%", "느린 상위 25%")
    groups = [timing[key] for key in ("other_three_quartiles", "slowest_quartile")]
    bottom = np.zeros(2)
    for key, label, color in (
        ("before_arrival_episode_s", "성공 구간 시작 전", "#b5bdc8"),
        ("to_first_tactile_s", "시작부터 첫 tactile", "#285c96"),
        ("tactile_to_arrival_s", "첫 tactile부터 도착", "#167067"),
    ):
        heights = np.array([group[key]["mean"] for group in groups])
        axes[0].bar(labels, heights, bottom=bottom, label=label, color=color, width=.6)
        bottom += heights
    axes[0].set(title="첫 유효 확보까지 걸린 시간", ylabel="평균 (s)", ylim=(0, max(bottom) * 1.1))
    axes[0].legend(frameon=False, fontsize=8)

    paths = summary["paths"]
    labels = ["참조와 동일 방향", "참조와 다른 방향"]
    groups = [paths[key] for key in ("same_exit_side", "different_exit_side")]
    if all(group["path_minus_net_mm"]["n"] for group in groups):
        endpoint = [group["net_minus_reference_mm"]["mean"] for group in groups]
        curve = [group["path_minus_net_mm"]["mean"] for group in groups]
        axes[1].bar(labels, endpoint, label="순변위 − 참조 길이", color="#b66526", width=.6)
        axes[1].bar(labels, curve, bottom=endpoint, label="실제 길이 − 순변위", color="#285c96", width=.6)
        axes[1].legend(frameon=False, fontsize=8)
    axes[1].set(title="실제 경로의 초과 길이", ylabel="평균 (mm)")

    before = [row["largest_background_peak_at_arrival_mm"] for row in components
              if "largest_background_peak_at_arrival_mm" in row]
    after = [row["largest_background_peak_after_1_s_mm"] for row in components
             if "largest_background_peak_after_1_s_mm" in row]
    if after:
        limit = max(after) * 1.03
        axes[2].scatter(before, after, c="#167067", alpha=.65, s=14, linewidths=0)
        axes[2].plot([0, limit], [0, limit], ls="--", color="#b5bdc8", lw=1)
        axes[2].set(xlim=(0, limit), ylim=(0, limit))
    axes[2].set(title=f"개별 주변 물체 최대 변위 · {len(after)} Scene",
                xlabel="도착까지 (mm)", ylabel="도착 후 1초까지 (mm)")
    fig.savefig(output / "metric_components.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    evaluation = args.evaluation or args.recordings / "evaluation_metrics_qc_latest"
    output = args.output_dir or args.recordings / "evaluation_discussion"
    with (evaluation / "scenes.csv").open(newline="", encoding="utf-8") as handle:
        cohort = [row for row in csv.DictReader(handle) if row["status"] in ("success", "failure")]
    audits = {(item["recording"], item["scene"]): item for item in
              json.loads((evaluation / "quality_control.json").read_text(encoding="utf-8"))}
    mesh_path = evaluation / "mesh_overlap_events.csv"
    meshes = _load_mesh_events(mesh_path)
    recordings = defaultdict(dict)
    for item in cohort:
        recordings[item["recording"]][int(item["scene"])] = item
    events, processed, reward_stages, components = [], set(), [], []
    for recording, decisions in recordings.items():
        with _open_recording(args.recordings / recording) as (h5, metadata, _):
            for scene in metadata["cameras"]["scenes"]:
                number = int(scene["scene_generation"])
                if number in decisions:
                    key = recording, number
                    processed.add(key)
                    scene_events, scene_stages, scene_components = _inspect_scene(
                        h5, metadata, scene, decisions[number], audits[key], meshes[key],
                    )
                    events.extend(scene_events)
                    if scene_stages:
                        reward_stages.append(scene_stages)
                    if scene_components:
                        components.append(scene_components)
    if len(processed) != len(cohort):
        raise ValueError("Evaluation contains Scenes that were not available in the telemetry.")
    if not events:
        raise ValueError("No recorded object moved enough for contact-phase analysis.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "contact_phase_events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)
    summary = _summarize(events, cohort)
    directions = {}
    comparisons = args.recordings / "evaluation_discussion" / "scene_comparisons.csv"
    if comparisons.is_file():
        with comparisons.open(newline="", encoding="utf-8") as handle:
            directions = {(r["recording"], int(r["scene"])): r["reference_side"] == r["exit_side"]
                          for r in csv.DictReader(handle) if r.get("reference_side") and r.get("exit_side")}
    if components:
        summary["metric_components"] = _metric_components(components, directions)
        _write_csv(output / "scene_metric_components.csv", components)
    if reward_stages:
        summary["object_collision_successful_episode_prefixes"] = {
            name: dict(frames=sum(stage[name][0] for stage in reward_stages),
                       cost=sum(stage[name][1] for stage in reward_stages))
            for name in reward_stages[0]
        }
    summary["mesh_overlap_csv_available"] = mesh_path.is_file()
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (output / "contact_phase_summary.json").write_text(text, encoding="utf-8")
    if args.plot:
        _plot(summary, output)
        if components:
            _plot_metric_components(summary["metric_components"], components, output)
    print(json.dumps(summary["thresholds"]["10"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
