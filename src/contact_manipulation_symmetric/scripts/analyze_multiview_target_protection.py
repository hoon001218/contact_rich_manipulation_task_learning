"""Audit Target protection in successful and failed Scenes, including terminal samples."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_multiview_conditions import _stats, _write_csv
from evaluate_multiview_archive import _open_recording


def _measure(h5, meta, scene, decision, qc):
    first, count = scene["first_frame"], scene["frame_count"]
    frames = slice(first, first + count)
    target = int(np.flatnonzero(h5["object_target"][first]).item())
    episode = h5["episode_index"][frames]
    step = h5["episode_step"][frames]
    pos = h5["object_obb_center_w"][frames, target].astype(float)
    reset = h5["object_initial_obb_center_w"][frames, target].astype(float) + h5["env_origin_w"][frames]
    shift = (pos - reset) * 1000
    xy = np.linalg.norm(shift[:, :2], axis=1)
    xyz = np.linalg.norm(shift, axis=1)
    reason = meta["telemetry"]["failure_reason_names"].index("target_displacement")
    bad = ~h5["task_target_protected"][frames] | h5["task_failure_reasons"][frames, reason]
    term = meta["telemetry"]["termination_term_names"]
    terminal = h5["termination_terms"][frames, term.index("target_displacement")] if "target_displacement" in term else None
    valid = h5["object_obb_valid"][frames, target] & np.isfinite(xyz)
    starts = np.flatnonzero(np.r_[True, np.diff(episode) != 0])
    invalid = [int(k) for k in qc["episode_issues"]]
    invalid.extend(episode[starts[step[starts] != 1]])
    valid &= ~np.isin(episode, invalid)
    indices = np.arange(count)
    for event in qc["evidence"]:
        if event["kind"] == "collider_pass_through":
            valid &= (episode != int(event["episode_index"])) | (indices < event["frame"])

    windows = {"full_scene": valid}
    if decision["status"] == "success":
        arrival = int(decision["arrival_frame"])
        pre = valid & (indices <= arrival)
        windows.update(through_arrival=pre, winning_episode=pre & (episode == episode[arrival]))
    rows = []
    for name, mask in windows.items():
        if not mask.any():
            raise ValueError(f"Missing usable Target trace in {decision['recording']}/{decision['scene']}.")
        first_bad = np.flatnonzero(mask & bad)
        rows.append(dict(recording=decision["recording"], scene=int(decision["scene"]), seed=int(decision["seed"]),
                         status=decision["status"], window=name, frames=int(mask.sum()), episodes=len(np.unique(episode[mask])),
                         observed_target_violation=bool(len(first_bad)), violation_episodes=len(np.unique(episode[mask & bad])),
                         first_violation_frame=int(first_bad[0]) if len(first_bad) else None,
                         target_termination=bool(terminal[mask].any()) if terminal is not None else None,
                         peak_xy_mm=float(xy[mask].max()), peak_3d_mm=float(xyz[mask].max())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", required=True, type=Path)
    args = parser.parse_args()
    source = args.recordings / "evaluation_metrics_qc_latest"
    output = args.recordings / "evaluation_discussion"
    audits = {(r["recording"], int(r["scene"])): r for r in json.loads((source / "quality_control.json").read_text())}
    grouped = defaultdict(dict)
    with (source / "scenes.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["status"] in ("success", "failure"):
                grouped[r["recording"]][int(r["scene"])] = r
    rows = []
    for recording, decisions in grouped.items():
        with _open_recording(args.recordings / recording) as (h5, meta, _):
            for scene in meta["cameras"]["scenes"]:
                n = int(scene["scene_generation"])
                if n in decisions:
                    rows.extend(_measure(h5, meta, scene, decisions[n], audits[recording, n]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["status"] + "_" + row["window"]].append(row)
    if sum(r["window"] == "full_scene" for r in rows) != sum(map(len, grouped.values())):
        raise ValueError("Missing Scene records.")
    summary = {k: dict(scenes=len(g), violation_scenes=sum(r["observed_target_violation"] for r in g),
                       terminal_scenes=sum(r["target_termination"] is True for r in g),
                       violation_episodes=sum(r["violation_episodes"] for r in g),
                       peak_xy_mm=_stats(r["peak_xy_mm"] for r in g), peak_3d_mm=_stats(r["peak_3d_mm"] for r in g),
                       peak_xy_ge_mm={t:sum(r["peak_xy_mm"] >= t for r in g) for t in (1, 5, 10, 20)},
                       violation_with_xyz_under_20_mm=sum(r["observed_target_violation"] and r["peak_3d_mm"] <= 20
                                                          for r in g)) for k, g in groups.items()}
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "target_protection_by_window.csv", rows)
    (output / "target_protection_by_window.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
