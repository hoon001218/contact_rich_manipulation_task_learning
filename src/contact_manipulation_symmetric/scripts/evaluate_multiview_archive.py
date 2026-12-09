"""Recompute multi-view playback evaluation and physics quality checks without Isaac Sim."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import h5py
import numpy as np

from evaluate_multiview_metrics import measure_motion, write_results
from multiview_collision_qc import load_collider_footprints, screen_scene_collisions
from multiview_offline_geometry import ArchivedLayout, DEFAULT_ASSETS, DEFAULT_LAYOUT_SOURCE, FootprintGeometry
from multiview_path import RelocationPath, shortest_relocation_path
from multiview_trace_qc import audit_trace

AREA_ZERO_M2 = 1e-10
AREA_REPORT_TOLERANCE_MM2 = .05
SAFETY_FLAGS = ("object_drop", "shelf_displacement", "target_displacement", "invalid_state")
GRID_STEP_M = .005
YAW_STEP_DEG = 10.


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _open_recording(folder):
    """Use a shared read lock or a stable copy up to the published scene boundary."""
    path = folder / "telemetry.h5"
    info = folder / "metadata.json"
    metadata_bytes = info.read_bytes()
    try:
        handle = h5py.File(path, "r", locking=True)
    except BlockingIOError:
        with tempfile.TemporaryDirectory(prefix="multiview-snapshot-") as temporary:
            snapshot = Path(temporary) / path.name
            for _ in range(5):
                metadata_bytes = info.read_bytes()
                before = _stamp(path)
                shutil.copyfile(path, snapshot)
                if before == _stamp(path) and metadata_bytes == info.read_bytes():
                    with h5py.File(snapshot, "r") as copied:
                        if len({len(dataset) for dataset in copied.values()}) == 1:
                            yield copied, json.loads(metadata_bytes), before
                            return
            raise BlockingIOError(f"Could not snapshot the published scenes in {folder}.")
    else:
        with handle:
            yield handle, json.loads(info.read_bytes()), _stamp(path)


def _write_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as pending:
        json.dump(data, pending, ensure_ascii=False, allow_nan=False)
    os.replace(pending.name, path)


def _statistics(values):
    a = np.asarray([value for value in values if value is not None], dtype=float)
    return dict(count=len(a), mean=float(a.mean()), median=float(np.median(a))) if len(a) else dict(count=0)


def _analysis_signature(args):
    digest = hashlib.blake2b(digest_size=12)
    source_dir = Path(__file__).parent
    digest.update(repr((AREA_ZERO_M2, AREA_REPORT_TOLERANCE_MM2, SAFETY_FLAGS)).encode())
    for function in (_classify, _empty_result, _path_data):
        digest.update(inspect.getsource(function).encode())
    for path in (args.layout_assets, args.legacy_layout_source,
                 source_dir / "multiview_offline_geometry.cpp", source_dir / "multiview_offline_geometry.py",
                 source_dir / "multiview_path.py", source_dir / "multiview_geometry.py",
                 source_dir / "multiview_collision_qc.py", source_dir / "multiview_trace_qc.py",
                 source_dir / "evaluate_multiview_metrics.py"):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _empty_result(recording, metadata, scene, reason):
    return dict(row=dict(recording=recording, seed=metadata["seed"], scene=int(scene["scene_generation"]),
                         status="excluded", arrival_frame=None), qc=dict(scene_issues=[reason]))


def _path_data(initial, reset, size, shelf, access, blocker):
    edge = reset[blocker, 4, :2] - reset[blocker, 0, :2]
    return dict(start=initial[blocker, :2].tolist(), yaw=math.atan2(edge[1], edge[0]),
                size=size[blocker, :2].tolist(), shelf=list(shelf), access=list(access[2:]),
                obstacles=[r[:, :2].tolist() for i, r in enumerate(reset) if i != blocker])


def _plan(data):
    path = shortest_relocation_path(data["start"], data["yaw"], data["size"], data["shelf"], data["access"],
                                    data["obstacles"], grid_step=GRID_STEP_M, yaw_step_deg=YAW_STEP_DEG, goal_margin=0.)
    status = "zero_length_reference" if path.length_m == 0. else path.status
    return dict(status=status, length_m=path.length_m, lattice_m=path.lattice_length_m,
                poses=path.poses.tolist(), segments=[segment.tolist() for segment in path.segments])


def _classify(h5, metadata, scene, recording, layout, geometry, collider_library, mesh_reviews=()):
    first = scene["first_frame"]
    count = scene["frame_count"]
    frames = slice(first, first + count)
    volume = metadata["cameras"]["top_working_volume"]

    if first + count > len(h5["frame_index"]) or not np.array_equal(h5["frame_index"][frames], np.arange(first, first + count)):
        return _empty_result(recording, metadata, scene, "frame_index_mismatch")
    if not np.array_equal(h5["scene_frame_index"][frames], np.arange(count)) or not np.all(
        h5["scene_generation"][frames] == int(scene["scene_generation"])
    ):
        return _empty_result(recording, metadata, scene, "scene_index_mismatch")

    qc = audit_trace(h5, scene, metadata)
    mesh_fault_frames = {}
    mesh_evidence = {}
    for review in mesh_reviews:
        frame = int(review["frame"])
        episode = int(review["episode_index"])
        if not 0 <= frame < count or episode != int(h5["episode_index"][first + frame]):
            raise ValueError(f"Mesh review does not match {recording} Scene {scene['scene_generation']} frame {frame}.")
        mesh_fault_frames[episode] = min(frame, mesh_fault_frames.get(episode, count))
        evidence = dict(kind="collider_pass_through", candidate_arrival_frame=None, **review)
        qc["evidence"].append(evidence)
        mesh_evidence.setdefault(episode, []).append(evidence)
    if qc["scene_issues"]:
        result = _empty_result(recording, metadata, scene, qc["scene_issues"][0])
        result["qc"] = qc
        return result

    active = h5["object_active"][frames]
    ids = np.flatnonzero(active[0])
    if not (active == active[0]).all():
        return _empty_result(recording, metadata, scene, "active_objects_changed")
    blocker_ids = np.flatnonzero(h5["object_blocker"][first, ids])
    target_ids = np.flatnonzero(h5["object_target"][first, ids])
    if len(blocker_ids) != 1 or len(target_ids) != 1 or blocker_ids[0] == target_ids[0]:
        return _empty_result(recording, metadata, scene, "invalid_target_or_blocker")
    blocker, target = int(blocker_ids[0]), int(target_ids[0])
    initial, reset, sizes, shelf, access, source = layout.scene(h5, scene, metadata, ids, target)

    corners = h5["object_obb_corners_w"][frames, ids]
    centers = h5["object_obb_center_w"][frames, ids]
    valid = h5["object_obb_valid"][frames, ids].all(axis=1) & np.isfinite(corners).all(axis=(1, 2, 3))
    poses = corners.copy()
    poses[~valid] = reset
    areas = geometry.overlap(poses[:, blocker], access)
    telemetry_area = h5["task_blocker_overlap_m2"][frames]
    discrepancies = np.flatnonzero(valid & (np.abs(areas - telemetry_area) * 1e6 > AREA_REPORT_TOLERANCE_MM2))
    qc["overlap_readout_discrepancies"] = [
        dict(frame=int(f), logged_mm2=float(telemetry_area[f]) * 1e6, geometric_mm2=float(areas[f]) * 1e6)
        for f in discrepancies if np.isfinite(telemetry_area[f])
    ]

    # The recorded contacts are useful as collision evidence in QC. They never
    # gate success or footprint retention.
    names = metadata["telemetry"]["object_names"]
    colliders = [collider_library.get(names[i]) for i in ids]
    collisions = screen_scene_collisions(
        corners, centers, h5["object_obb_rotation_w"][frames, ids], np.broadcast_to(True, (count, len(ids))),
        colliders,
    )
    qc["collision_candidates"] = [
        {**asdict(event), "first_name": names[ids[event.first_object]], "second_name": names[ids[event.second_object]]}
        for event in collisions
    ]

    departure, route, _ = geometry.measure(poses, blocker, reset).T
    lo, hi = poses[:, blocker].min(axis=1), poses[:, blocker].max(axis=1)
    inside = ((lo[:, 0] >= shelf[0]) & (hi[:, 0] <= shelf[1]) & (lo[:, 1] >= shelf[2]) & (hi[:, 1] <= shelf[3])
              & (lo[:, 2] >= volume["shelf_top"] - .005) & (hi[:, 2] <= volume["ceiling"] + .005))
    geometrically_clear = valid & inside & (areas <= AREA_ZERO_M2)
    codes = metadata["telemetry"]["failure_reason_names"]
    flags = h5["task_failure_reasons"][frames][:, [codes.index(flag) for flag in SAFETY_FLAGS]]
    invalid = (~valid | (departure <= 1e-8) | ~h5["task_target_protected"][frames] | flags.any(axis=1))
    episodes = h5["episode_index"][frames]
    steps = h5["episode_step"][frames]
    candidates = []
    admissible = np.zeros(count, dtype=bool)
    eligible_episodes = 0
    for episode in np.unique(episodes):
        members = np.flatnonzero(episodes == episode)
        episode = int(episode)
        if steps[members[0]] != 1 or episode in qc["episode_issues"]:
            continue
        usable = ~np.logical_or.accumulate(invalid[members]) & inside[members]
        fault = mesh_fault_frames.get(episode, count)
        if fault < count:
            candidate_arrivals = members[geometrically_clear[members] & usable]
            if len(candidate_arrivals):
                for evidence in mesh_evidence[episode]:
                    evidence["candidate_arrival_frame"] = int(candidate_arrivals[0])
        usable &= members < fault
        arrivals = members[geometrically_clear[members] & usable]
        if fault < count and not len(arrivals):
            qc["episode_issues"].setdefault(episode, []).append("collider_pass_through")
            continue
        eligible_episodes += 1
        admissible[members] = usable
        if len(arrivals):
            arrival = int(arrivals[0])
            candidates.append((arrival, bool((route[members[members <= arrival]] > .003).any())))

    if eligible_episodes == 0:
        mesh_censored = any("collider_pass_through" in issues for issues in qc["episode_issues"].values())
        reason = "collider_pass_through" if mesh_censored else "no_usable_episodes"
        qc["scene_issues"].append(reason)
        result = _empty_result(recording, metadata, scene, reason)
        result["qc"] = qc
        return result

    row = dict(recording=recording, seed=metadata["seed"], scene=int(scene["scene_generation"]),
               status="success" if candidates else "failure", arrival_frame=None)
    result = dict(row=row, qc=qc, route_first=False, route_any=False, route_success_episodes=0, success_episodes=len(candidates))
    if not candidates:
        area_initial = float(geometry.overlap(reset[blocker:blocker + 1], access)[0])
        best = min(area_initial, float(np.min(areas[admissible], initial=np.inf)))
        result["failure"] = dict(initial_overlap_mm2=area_initial * 1e6, best_overlap_mm2=best * 1e6,
            best_improvement_pct=(1 - best / area_initial) * 100 if area_initial > 0 else None,
            measurable_improvement=(area_initial - best) * 1e6 > AREA_REPORT_TOLERANCE_MM2)
        return result

    arrival, route_first = candidates[0]
    row.update(arrival_frame=arrival, episode_index=int(episodes[arrival]), background_count=len(ids) - 2,
               access_source=source, initial_obb_source=source)
    start = arrival - int(steps[arrival]) + 1
    reset_xy = (h5["object_initial_obb_center_w"][first + start, ids, :2] + h5["env_origin_w"][first + start, :2]).astype(float)
    movement = measure_motion(centers[start:arrival + 1, :, :2].astype(float), reset_xy)
    others = np.arange(len(ids)) != blocker
    background = others & (np.arange(len(ids)) != target)
    row["blocker_path_mm"] = float(movement["path"][blocker] * 1000)
    for measure, values in movement.items():
        row[f"background_mean_{measure}_mm"] = float(values[background].mean() * 1000) if background.any() else None
        row[f"target_{measure}_mm"] = float(values[target] * 1000)
        row[f"combined_mean_{measure}_mm"] = float(values[others].mean() * 1000)
    result.update(route_first=route_first, route_any=any(route for _, route in candidates),
                  route_success_episodes=sum(route for _, route in candidates),
                  path_geometry=_path_data(initial, reset, sizes, shelf, access, blocker))
    return result


def _read_cache(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _collect(args, cache, reviews=None):
    reviews = reviews or {}
    layout = ArchivedLayout(args.layout_assets, args.legacy_layout_source)
    kernels = FootprintGeometry(cache)
    colliders = load_collider_footprints(args.layout_assets)
    signature = _analysis_signature(args)
    results, coverage, seen = [], [], set()
    hits = 0
    for info in sorted(args.recordings.glob("*/metadata.json")):
        if not (info.parent / "telemetry.h5").exists():
            continue
        recording = info.parent.name
        try:
            with _open_recording(info.parent) as (h5, metadata, identity):
                scenes = metadata.get("cameras", {}).get("scenes", [])
                duration = int(metadata["steps_per_scene"])
                full = [s for s in scenes if s["encoding_complete"] and s["frame_count"] == duration]
                coverage.append(dict(recording=recording, seed=metadata["seed"], full_scenes=len(full),
                    omitted_scenes=[s["scene_generation"] for s in scenes if s not in full]))
                for scene in full:
                    uid = int(metadata["seed"]), int(scene["scene_generation"])
                    if uid in seen:
                        raise ValueError(f"Duplicate seed and Scene number {uid}.")
                    seen.add(uid)
                    mesh_reviews = reviews.get((recording, uid[1]), ())
                    if len(scene["views"]) != 5 or not all(
                        v["frame_count"] == duration and (info.parent / v["filename"]).is_file()
                        and (info.parent / v["filename"]).stat().st_size > 0 for v in scene["views"]
                    ):
                        results.append(_empty_result(recording, metadata, scene, "missing_camera_frames"))
                        continue
                    key_fields = (signature, recording, metadata["seed"], metadata["telemetry"]["schema_version"],
                                  identity, scene)
                    if mesh_reviews:
                        key_fields += (mesh_reviews,)
                    key_content = json.dumps(key_fields, sort_keys=True).encode()
                    key = hashlib.blake2b(key_content, digest_size=18).hexdigest()
                    path = cache / f"scene-{key}.json"
                    result = _read_cache(path)
                    if result is None:
                        result = _classify(h5, metadata, scene, recording, layout, kernels, colliders, mesh_reviews)
                        _write_json(path, result)
                    else:
                        hits += 1
                    results.append(result)
        except BlockingIOError:
            coverage.append(dict(recording=recording, pending="writing", full_scenes=0))
    if not results:
        raise ValueError("No full recorded Scenes were available.")
    missing_reviews = set(reviews) - {(r["row"]["recording"], r["row"]["scene"]) for r in results}
    if missing_reviews:
        raise ValueError(f"Mesh reviews reference unprocessed Scenes: {sorted(missing_reviews)}")
    return results, coverage, hits


def _add_reference_paths(results, cache, workers):
    paths, pending, ready = {}, {}, []
    hits = 0
    for result in results:
        row = result["row"]
        if row["status"] != "success":
            continue
        data = result["path_geometry"]
        key = hashlib.blake2b(json.dumps(data, sort_keys=True).encode(), digest_size=20)
        key.update((Path(__file__).parent / "multiview_path.py").read_bytes())
        key.update(repr((GRID_STEP_M, YAW_STEP_DEG, 0.)).encode())
        file = cache / f"path-{key.hexdigest()}.json"
        touched = _read_cache(file)
        if touched is not None:
            hits += 1
            ready.append((row, touched))
        else:
            pending.setdefault(file, (data, []))[1].append(row)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            planned = pool.map(_plan, (data for data, _ in pending.values()))
            for (file, (_, rows)), result in zip(pending.items(), planned):
                _write_json(file, result)
                ready.extend((row, result) for row in rows)
    for row, ref in ready:
        row.update(reference_status=ref["status"], reference_grid_mm=GRID_STEP_M * 1000,
                   reference_yaw_step_deg=YAW_STEP_DEG)
        if ref["length_m"] is None:
            continue
        row.update(lattice_path_mm=ref["lattice_m"] * 1000, shortest_path_mm=ref["length_m"] * 1000)
        if ref["length_m"] > 0:
            row["blocker_path_ratio"] = row["blocker_path_mm"] / row["shortest_path_mm"]
            name = f"{row['recording']}/scene_{row['scene']:04d}"
            paths[name] = RelocationPath(
                ref["length_m"], np.asarray(ref["poses"]), ref["status"], GRID_STEP_M, YAW_STEP_DEG,
                tuple(np.asarray(seg) for seg in ref["segments"]), ref["lattice_m"],
            )
    return paths, hits


def _output(output_dir, results, coverage, paths, scene_hits, path_hits, elapsed):
    rows = [r["row"] for r in results]
    successes = [r for r in results if r["row"]["status"] == "success"]
    paired = [r["row"] for r in successes if r["row"].get("blocker_path_ratio") is not None]
    failure = [r["failure"] for r in results if r["row"]["status"] == "failure"]
    partial = [r for r in failure if r["measurable_improvement"]]
    diagnostic = Counter(
        reason for r in results for reason in r["qc"].get("scene_issues", [])
    )
    exclusions = [r for r in results if r["row"]["status"] == "excluded"]
    by_run = []
    for rec in coverage:
        matching = [r for r in rows if r["recording"] == rec["recording"]]
        counts = Counter(r["status"] for r in matching)
        by_run.append({**rec, "counts": dict(counts),
                       "success_rate": counts["success"] / (counts["success"] + counts["failure"])
                       if counts["success"] + counts["failure"] else None})
    qc_data = [
        {k: r["row"][k] for k in ("recording", "seed", "scene")} | r["qc"]
        for r in results
    ]
    collision_count = sum(bool(r["qc"].get("collision_candidates")) for r in results)
    overlap_count = sum(len(r["qc"].get("overlap_readout_discrepancies", [])) for r in results)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as work:
        stage = Path(work) / "report"
        summary = write_results(stage, rows, paths, grid_step=GRID_STEP_M, yaw_step_deg=YAW_STEP_DEG, goal_margin_m=0.)
        summary["cohort_count"] = len(rows)
        summary["recordings"] = by_run
        summary["quality_control"] = dict(
            scene_issues=dict(diagnostic), collision_candidate_scene_count=collision_count,
            censored_episode_count=sum(len(row["qc"].get("episode_issues", {})) for row in results
                                       if row["row"]["status"] != "excluded"),
            geometric_overlap_readout_discrepancy_count=overlap_count,
            excluded=[{**r["row"], "issues": r["qc"].get("scene_issues", [])} for r in exclusions],
            reviewed_mesh_faults=[
                dict(recording=r["row"]["recording"], seed=r["row"]["seed"], scene=r["row"]["scene"],
                     status=r["row"]["status"], episode_index=event["episode_index"], frame=event["frame"],
                     candidate_arrival_frame=event["candidate_arrival_frame"])
                for r in results for event in r["qc"].get("evidence", [])
                if event["kind"] == "collider_pass_through"
            ],
        )
        summary["route_diagnostics"] = dict(
            first_success=sum(r["route_first"] for r in successes),
            any_success=sum(r["route_any"] for r in successes),
            successful_episodes=sum(r["success_episodes"] for r in successes),
            successful_episodes_with_signal=sum(r["route_success_episodes"] for r in successes),
        )
        summary["paired_paths"] = {
            name: _statistics(r[field] for r in paired)
            for name, field in (("ratio", "blocker_path_ratio"), ("actual_mm", "blocker_path_mm"),
                                ("reference_mm", "shortest_path_mm"))
        }
        summary["failure_clearance"] = dict(
            partial=len(partial), no_measurable_decrease=len(failure) - len(partial),
            best_improvement_pct=_statistics(r["best_improvement_pct"] for r in partial),
            ge_50_pct=sum(r["best_improvement_pct"] is not None and r["best_improvement_pct"] >= 50 for r in partial),
            ge_90_pct=sum(r["best_improvement_pct"] is not None and r["best_improvement_pct"] >= 90 for r in partial),
        )
        summary["runtime"] = dict(scene_cache_hits=scene_hits, path_cache_hits=path_hits, seconds=elapsed)
        _write_json(stage / "summary.json", summary)
        _write_json(stage / "quality_control.json", qc_data)
        details = [
            {k: r["row"][k] for k in ("recording", "seed", "scene", "status", "arrival_frame")}
            | {k: r[k] for k in ("route_first", "route_any", "success_episodes", "route_success_episodes") if k in r}
            | r.get("failure", {})
            for r in results
        ]
        _write_json(stage / "scene_diagnostics.json", details)
        _report(stage / "report.md", summary)
        output_dir.mkdir(exist_ok=True)
        for file in stage.iterdir():
            os.replace(file, output_dir / file.name)
    return summary


def _report(path, summary):
    counts = summary["counts"]
    qc = summary["quality_control"]
    metrics = summary["successful_scene_metrics"]
    paired = summary["paired_paths"]
    rate = "—" if summary["success_rate"] is None else f"{summary['success_rate']:.2%}"
    lines = [
        "# 멀티뷰 Blocker 재배치 평가",
        "",
        f"**성공률 {rate} ({counts['success']}/{summary['scene_count']})**",
        "",
        f"전체 {summary['cohort_count']}개 Scene 중 성공 {counts['success']}개, 실패 {counts['failure']}개, 평가 제외 {counts['excluded']}개다.",
        "",
        "## 데이터 검토",
        "",
        "모든 녹화에서 한 Scene의 설정된 프레임 수와 5개 시점의 기록을 확인했다. "
        "반복된 비정상 초기 낙하 및 상태가 손상된 데이터는 진단 결과에 따라 제외했다.",
        "",
        f"충돌 외곽 근사에서 검토할 신호가 나온 Scene은 {qc['collision_candidate_scene_count']}개다. "
        "보존한 후보와 제외 사유는 품질 검토 기록에서 확인할 수 있다.",
        "",
        f"Access 겹침 면적 기록과 OBB 기하 계산이 다른 프레임은 {qc['geometric_overlap_readout_discrepancy_count']}개였다. "
        "판정에는 OBB로 다시 계산한 면적을 사용했다.",
        "",
        "| Seed | Scene | 평가 제외 사유 |",
        "|---|---:|---|",
    ]
    for r in qc["excluded"]:
        lines.append(f"| {r['seed']} | {r['scene']:04d} | {', '.join(r['issues'])} |")
    if "mesh" in qc:
        mesh = qc["mesh"]
        lines.extend(["", f"충돌 메시 검사 범위는 {mesh['scenes']:,}개 Scene, {mesh['frames']:,}개 프레임이다. "
                      f"{mesh['minimum_depth_mm']:g} mm를 넘는 형상 겹침은 "
                      f"{mesh['confirmed_overlap']['scenes']:,}개 Scene에서 기록했다.",
                      "", "[메시 검사 집계](mesh_overlap_summary.json) · [연속 겹침 구간](mesh_overlap_events.csv)"])
    if qc["reviewed_mesh_faults"]:
        lines.extend(["", "## 메시 관통 검토", "",
                      "충돌 형상과 동기화 영상에서 관통이 확인된 에피소드를 검사했다. 관통보다 앞선 성공은 유지했다.",
                      "", "| Seed | Scene | 에피소드 | 관통 확인 프레임 | Access 확보 후보 | Scene 판정 |",
                      "|---|---:|---:|---:|---:|---|"])
        for r in qc["reviewed_mesh_faults"]:
            arrival = r["candidate_arrival_frame"] if r["candidate_arrival_frame"] is not None else "—"
            lines.append(f"| {r['seed']} | {r['scene']:04d} | {r['episode_index']} | {r['frame']} | {arrival} | {r['status']} |")
    lines.extend([
        "", "## 전체 이동 지표", "",
        "| 지표 | 평균 | 중앙값 | Scene 수 |",
        "|---|---:|---:|---:|",
    ])
    for label, entry, units in (
        ("Blocker 실제/참조 경로 비율", paired["ratio"], "배"),
        ("Blocker 실제 누적 XY 이동", metrics["blocker_path_mm"], " mm"),
        ("Target 도착 시 XY 변위", metrics["target_displacement_mm"], " mm"),
        ("주변 물체 도착 시 XY 변위", metrics["background_mean_displacement_mm"], " mm"),
        ("Target·주변 물체 통합 XY 변위", metrics["combined_mean_displacement_mm"], " mm"),
    ):
        avg = f"{entry['mean']:.2f}{units}" if entry["count"] else "—"
        median = f"{entry['median']:.2f}{units}" if entry["count"] else "—"
        lines.append(f"| {label} | {avg} | {median} | {entry['count']} |")
    lines.extend([
        "", "## 녹화별 판정", "",
        "| 녹화 | Seed | 성공 | 실패 | 제외 | 프레임이 부족한 Scene |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for rec in summary["recordings"]:
        c = rec["counts"]
        omitted = ", ".join(str(x) for x in rec.get("omitted_scenes", [])) or "—"
        lines.append(f"| {rec['recording']} | {rec.get('seed', '—')} | {c.get('success', 0)} | "
                     f"{c.get('failure', 0)} | {c.get('excluded', 0)} | {omitted} |")
    lines.extend(["", "[Scene별 지표](scenes.csv) · [품질 검토](quality_control.json) · [Scene별 진단](scene_diagnostics.json)"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_mesh_reviews(path):
    reviews = {}
    for review in json.loads(path.read_text(encoding="utf-8")):
        key = review["recording"], int(review["scene"])
        evidence = {k: review[k] for k in ("episode_index", "frame", "objects", "observation")}
        reviews.setdefault(key, []).append(evidence)
    return reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True, help="Directory containing the playback recordings.")
    parser.add_argument("--output-dir", type=Path, help="Report directory (default: evaluation_metrics_qc_latest).")
    parser.add_argument("--cache-dir", type=Path, help="Persistent cache for scene processing and reference paths.")
    parser.add_argument("--layout-assets", type=Path, default=DEFAULT_ASSETS,
                        help="Archived spawn geometry and per-asset collision footprints.")
    parser.add_argument("--legacy-layout-source", type=Path, default=DEFAULT_LAYOUT_SOURCE,
                        help="Sequential spawn source used to recover old recordings' reset geometry.")
    parser.add_argument("--workers", type=int, default=2, help="CPU workers used for uncached reference paths.")
    parser.add_argument("--mesh-colliders", type=Path, help="Also audit every saved frame against exported USD colliders.")
    parser.add_argument("--mesh-reviews", type=Path, help="JSON list of video-confirmed pass-through episodes.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    for source in (args.layout_assets, args.legacy_layout_source):
        if not source.is_file():
            parser.error(f"Missing input {source}.")
    cache = args.cache_dir or args.recordings / ".multiview_assessment_cache"
    cache.mkdir(parents=True, exist_ok=True)
    output = args.output_dir or args.recordings / "evaluation_metrics_qc_latest"
    started = time.perf_counter()
    reviews_path = args.mesh_reviews or args.recordings / "mesh_reviews.json"
    if args.mesh_reviews is not None and not reviews_path.is_file():
        parser.error(f"Missing mesh reviews file {reviews_path}.")
    collider_path = args.mesh_colliders or args.recordings / "collider_meshes.npz"
    if args.mesh_colliders is not None and not collider_path.is_file():
        parser.error(f"Missing collider archive {collider_path}.")
    reviews = _load_mesh_reviews(reviews_path) if reviews_path.is_file() else {}
    results, coverage, hits = _collect(args, cache, reviews)
    print(f"Evaluated {len(results)} full scenes, {hits} scene cache hits.", flush=True)
    paths, path_hits = _add_reference_paths(results, cache, args.workers)
    summary = _output(output, results, coverage, paths, hits, path_hits, time.perf_counter() - started)
    if collider_path.is_file():
        from audit_multiview_meshes import run as audit_meshes

        mesh_result = audit_meshes(args.recordings, collider_path, output, cache, output / "scenes.csv", .1)
        summary["quality_control"]["mesh"] = mesh_result
        _write_json(output / "summary.json", summary)
        _report(output / "report.md", summary)
        print(f"Audited {mesh_result['frames']} frame poses, {mesh_result['scene_cache_hits']} mesh cache hits.")
    print(json.dumps({k: summary[k] for k in ("counts", "success_rate", "runtime")}, indent=2))
    print(output / "report.md")


if __name__ == "__main__":
    main()
