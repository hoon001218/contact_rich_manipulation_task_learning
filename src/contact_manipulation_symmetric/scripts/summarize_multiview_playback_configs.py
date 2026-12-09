"""Compare archived relocation metrics with and without singularity termination."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from analyze_multiview_conditions import _stats


def _read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _key(row):
    return row["recording"], int(row["scene"])


def _float(row, field):
    value = row.get(field)
    return float(value) if value else None


def _outcomes(rows):
    return dict(n=len(rows), success=sum(r["status"] == "success" for r in rows))


def _summarize(rows, stages, motions, failure_details, components):
    successful = [r for r in rows if r["status"] == "success"]
    failed = [r for r in rows if r["status"] == "failure"]
    success_keys = {_key(r) for r in successful}
    motion = [r for r in motions if _key(r) in success_keys and r["role"] == "neighbor"]
    motion_10_mm = [r for r in motion if float(r["peak_to_arrival_mm"]) >= 10]
    large_motion = [r for r in motion if float(r["peak_to_arrival_mm"]) >= 50]
    hold = [r for r in successful if r["hold_1_s"] == "held"]
    paired = [components[key] for key in success_keys
              if key in components and components[key]["largest_background_peak_after_1_s_mm"]]
    total_neighbor_path = sum(float(r["path_mm"]) for r in motion)
    summary = dict(
        scenes=_outcomes(rows),
        success_metrics={name: _stats(_float(r, name) for r in successful) for name in (
            "scene_arrival_time_s", "endpoint_elapsed_s", "blocker_path_mm", "path_ratio",
            "target_end_mm", "target_peak_mm", "background_end_mean_mm", "background_peak_max_mm",
            "combined_end_mean_mm", "blocker_peak_pads", "blocker_contact_fraction", "area_gain_share_consecutive_touch",
        )},
        neighboring_objects_at_spawn=_stats(_float(r, "background_count") for r in rows),
        sustained_contact_successes=sum(r["sustained_3pads_5_frames"] == "True" for r in successful),
        neighbor_peak_over_or_equal_10_mm_successes=sum(float(r["background_peak_max_mm"]) >= 10 for r in successful),
        neighbor_motion_10_mm=dict(seen=len(motion), reached=len(motion_10_mm),
                                   fraction_of_neighbor_path=sum(float(r["path_mm"]) for r in motion_10_mm)
                                   / total_neighbor_path if total_neighbor_path > 0 else None),
        success_with_target_peak_1_mm_and_neighbor_peak_10_mm=sum(
            float(r["target_peak_mm"]) <= 1 and float(r["background_peak_max_mm"]) <= 10 for r in successful
        ),
        success_with_neighbor_peak_cap_20_mm=sum(r["background_peak_cap_20_mm"] == "True" for r in rows),
        exits=dict(Counter(r["exit_side"] for r in successful)),
        strata={side: _outcomes([r for r in rows if r["near_side"] == side]) for side in ("left", "right")},
        hold_counts={seconds: dict(Counter(r[f"hold_{seconds}_s"] for r in successful)) for seconds in ("1", "2")},
        held_1_s_blocker_peak_mm=_stats(_float(r, "held_1_s_peak_blocker_mm") for r in hold),
        held_1_s_blocker_tactile=sum((_float(r, "held_1_s_blocker_pads") or 0) > 0 for r in hold),
        paired_pre_and_post_1_s_neighbor_peak_mm={
            time: _stats(_float(r, f"largest_background_peak_{time}_mm") for r in paired)
            for time in ("at_arrival", "after_1_s")
        },
        failure_best_improvement_pct=_stats(_float(r, "best_improvement_pct") for r in failed),
        failure_at_least_90_pct=sum(float(r["best_improvement_pct"]) >= 90 for r in failed),
        failure_tactile_missed=sum(stages[_key(r)]["touched"] != "True" for r in failed),
        failure_tactile_under_half=sum(stages[_key(r)]["touched"] == "True" and
                                     stages[_key(r)]["cleared_half_after_touch"] != "True" for r in failed),
        failure_best_attempt_termination=dict(Counter(failure_details[_key(r)]["best_termination"] for r in failed)),
        large_neighbor_motion=dict(objects=len(large_motion),
                                   majority_path_in_approach=sum(float(r["approach_path_mm"]) > float(r["path_mm"]) / 2
                                                                 for r in large_motion),
                                   had_already_moved_50_mm_in_approach=sum(float(r["approach_peak_mm"]) >= 50
                                                                          for r in large_motion)),
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    args = parser.parse_args()
    folder = args.recordings / "evaluation_discussion"
    rows = _read(folder / "scene_comparisons.csv")
    stages = {_key(r): r for r in _read(folder / "stage_scene_comparisons.csv")}
    motions = _read(folder / "displacement_phase_objects.csv")
    failures = {_key(r): r for r in _read(folder / "failure_diagnostics_by_scene.csv")}
    components = {_key(r): r for r in _read(folder / "scene_metric_components.csv")}
    criteria = {
        "pooled": rows,
        "singularity_termination": [r for r in rows if r["playback_config"] == "singularity_termination"],
        "singularity_penalty": [r for r in rows if r["playback_config"] == "singularity_penalty"],
    }
    if not criteria["singularity_termination"]:
        raise ValueError("No archive entries with singularity termination.")
    result = {label: _summarize(group, stages, motions, failures, components) for label, group in criteria.items()}
    (folder / "playback_config_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
