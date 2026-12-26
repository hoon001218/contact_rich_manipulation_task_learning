"""Score v1 test scenes from saved 50 Hz rollouts, without starting Isaac Sim.

The scene clock runs through automatic resets. The terminal frame belongs to the
old attempt. Each round lasts 400 steps. A single directory of batch_*.npz
evaluates 8 s. A root with round1, round2, ... evaluates --rounds windows with
fresh starts only for layouts that have not exited yet.
Motion metrics start at the reset pose of the successful attempt only.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


BENCHMARK = Path(__file__).resolve().parents[1] / "ablation_scene_plan_20261224" / "v1"
STEPS, DT = 400, 0.02
TERMS = ("hand_velocity", "time_out", "object_drop", "shelf_displacement", "target_displacement")
GROUPS = ("difficulty", "available_exits", "blocker", "object_count", "near_side")
SIDES = ("left", "right", "front", "rear", "corner")
COUNTS = ("center_reentries", "terminations_outside", "outside_frames", "hand_velocity_events",
          "target_displacement_events", "object_drop_events", "shelf_displacement_events")
FIRST_CROSS = ("first_cross_outcome", "first_return_delay_s", "first_return_gate_continuous")


def benchmark():
    with (BENCHMARK / "manifest.csv").open(newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["split"] == "test"]
    manifest = {r["scene_id"]: r for r in rows}
    if len(rows) != 3240 or len(manifest) != len(rows):
        raise ValueError("Expected 3240 unique test layouts.")
    assets = json.loads((BENCHMARK / "catalog.json").read_text())["assets"]
    area = {a["asset_name"]: np.prod(np.subtract(a["upper"][:2], a["lower"][:2])) for a in assets}
    for row in rows:
        # The manifest uses the upright OBB area as denominator, not the collision hull.
        row["initial_overlap_m2"] = area[row["blocker"]] * float(row["obb_overlap_pct"]) / 100
    return manifest


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def side(bounds, region):
    x0, x1, y0, y1 = bounds
    xmin, xmax, ymin, ymax = region
    if y1 <= ymin:
        return "left"
    if y0 >= ymax:
        return "right"
    if x0 >= xmax:
        return "front"
    if x1 <= xmin:
        return "rear"
    return "corner"


def displacements(initial, centers):
    xy = np.concatenate((initial[None, :, :2], centers[:, :, :2])).astype(np.float64)
    path = np.linalg.norm(np.diff(xy, axis=0), axis=2).sum(axis=0) * 1000
    displacement = np.linalg.norm(xy - xy[0], axis=2) * 1000
    end, peak = displacement[-1], displacement.max(axis=0)
    metrics = {}
    for k, i in (("blocker", 1), ("target", 0)):
        metrics[k + "_path_mm"] = path[i]
        metrics[k + "_net_mm"] = end[i]
        metrics[k + "_peak_mm"] = peak[i]
    metrics.update(neighbor_mean_path_mm=path[2:].mean(), neighbor_mean_net_mm=end[2:].mean(),
                   neighbor_mean_peak_mm=peak[2:].mean(), neighbor_max_peak_mm=peak[2:].max(),
                   neighbors_ge50mm=int((peak[2:] >= 50).sum()))
    return metrics


# Most windows in a long run end without an exit. Keep the CSV columns
# for those windows without evaluating a dummy trajectory for each one.
EMPTY_MOTION = dict.fromkeys(displacements(np.zeros((3, 3)), np.empty((0, 3, 3))))


def scene(row, data, i, terms):
    scene_id = row["scene_id"]
    mask = data["active"][i].astype(bool)
    if not mask[:2].all() or mask.sum() != int(row["object_count"]):
        raise ValueError(f"{scene_id} invalid target, blocker or object count")
    region = data["region"][i]
    initial = data["initial"][i, mask]
    area0 = float(data["initial_overlap"][i] if "initial_overlap" in data else row["initial_overlap_m2"])
    area = data["overlap"][:, i]
    hit = first(area == 0)
    success = hit is not None
    stop = hit + 1 if success else STEPS
    area = area[:stop]
    ctr = data["centers"][:stop, i][:, mask]
    if (not np.isfinite(area0) or area0 <= 0 or not np.isfinite(area).all() or (area < 0).any()
            or not np.isfinite(ctr).all() or not np.isfinite(initial).all()
            or not np.isfinite(region).all() or not np.isfinite(data["bounds"][:stop, i]).all()):
        raise ValueError(f"{scene_id} invalid geometry before cutoff")
    xy = ctr[:, 1, :2]
    outside = ((xy <= region[::2]) | (xy >= region[1::2])).any(axis=1)
    cross = first(outside)
    done = data["done"][:stop, i].astype(bool)
    # A reset restores the blocker to its initial pose. Never score that jump as a reversal.
    returns = outside[:-1] & ~outside[1:] & ~done[:-1]
    if success and not outside[hit]:
        raise ValueError(f"{scene_id} exit with interior center")
    early_end = done & outside
    if success:
        early_end[-1] = False
    # If done and exit coincide, that frame counts and no new attempt starts.
    resets = np.flatnonzero(done[:-1])
    start = int(resets[-1] + 1) if len(resets) else 0
    reason = "|".join(terms[data["term"][stop - 1, i].astype(bool)]) if done[-1] else ""
    route = side(data["bounds"][hit, i], region) if success else ""
    gates = data["gate"][:stop, i].astype(bool)
    pads = data["pads"][:stop, i]
    # Follow the first center crossing until re-entry, exit, termination or the 8 s boundary.
    outcome, delay, gate_continuous = "", None, None
    if cross is not None:
        end = first(early_end[cross:])
        back = first(~outside[cross:])
        if end is not None and (back is None or end < back):
            outcome = "termination"
        elif back is not None:
            outcome = "returned"
            delay = round(back * DT, 2)
            gate_continuous = int(gates[cross:cross + back + 1].all())
        else:
            outcome = "full_exit" if success else "window_end"
    result = {k: row[k] for k in ("scene_id", *GROUPS, "target", "near_status", "far_status")}
    result.update(
        success=int(success), exit_side=route, cutoff_step=stop, cutoff_s=round(stop * DT, 2),
        first_exit_s=round(stop * DT, 2) if success else None,
        first_center_exit_s=round((cross + 1) * DT, 2) if cross is not None else None,
        center_exited=int(cross is not None), resets_before_cutoff=len(resets),
        terminal_at_cutoff=int(done[-1]), termination_at_cutoff=reason,
        initial_overlap_mm2=area0 * 1e6, min_overlap_mm2=float(area.min()) * 1e6,
        best_clearance_pct=100 * max(0.0, 1.0 - float(area.min()) / area0),
        touch_seen=int((pads > 0).any()), gate_seen=int(gates.any()),
        native_success_seen=int(data["goal"][:stop, i].any()),
        center_reentries=int(returns.sum()), terminations_outside=int(early_end.sum()),
        outside_frames=int(outside.sum()),
        first_cross_outcome=outcome, first_return_delay_s=delay, first_return_gate_continuous=gate_continuous,
        **{f"{key}_events": int(col.sum()) for key, col in zip(terms, data["term"][:stop, i].T)
           if key != "time_out"},
    )
    # Count velocity *terminations*, not velocity measurements, when this term is off.
    result.setdefault("hand_velocity_events", 0)
    result.update(
        winning_start_step=start + 1 if success else None,
        winning_attempt_s=round((stop - start) * DT, 2) if success else None,
        native_success_at_exit=int(data["goal"][hit, i]) if success else None,
        height_at_exit_mm=float(data["height"][hit, i]) * 1000 if success else None,
        gate_at_exit=int(gates[hit]) if success else None,
        pads_at_exit=int(pads[hit]) if success else None,
        thumb_pads_at_exit=int(data["thumb"][hit, i]) if success else None,
        enclosure_at_exit=float(data["enclosure"][hit, i]) if success else None,
        peak_pads=int(pads[start:].max()) if success else None,
        gate_s=round(int(gates[start:].sum()) * DT, 2) if success else None,
    )
    result.update(displacements(initial, ctr[start:]) if success else EMPTY_MOTION)
    return result


def batches(raw, manifest, allow_partial):
    rows = {}
    files = sorted(raw.glob("batch_*.npz"))
    if not files:
        raise ValueError(f"No batch_*.npz found in {raw}")
    for path in files:
        with np.load(path, allow_pickle=False) as src:
            data = {key: src[key] for key in (
                "scene_id", "term_names", "region", "active", "initial", "centers", "bounds", "term",
                "overlap", "pads", "thumb", "gate", "enclosure", "done", "height", "goal")}
            if "initial_overlap" in src.files:
                data["initial_overlap"] = src["initial_overlap"]
        ids = data["scene_id"].astype(str)
        terms = data["term_names"].astype(str)
        if tuple(terms) not in (TERMS, TERMS[1:]):
            raise ValueError(f"{path} unexpected termination terms {terms}")
        n = len(ids)
        expected = dict(scene_id=(n,), region=(n, 4), active=(n, 15), initial=(n, 15, 3),
                        centers=(STEPS, n, 15, 3), bounds=(STEPS, n, 4),
                        term=(STEPS, n, len(terms)), term_names=(len(terms),))
        if "initial_overlap" in data:
            expected["initial_overlap"] = (n,)
        for key in ("overlap", "pads", "thumb", "gate", "enclosure", "done", "height", "goal"):
            expected[key] = (STEPS, n)
        for key, shape in expected.items():
            if data[key].shape != shape:
                raise ValueError(f"{path} {key} shape {data[key].shape}, expected {shape}")
        for i, scene_id in enumerate(ids):
            if scene_id in rows or scene_id not in manifest:
                raise ValueError(f"{path} duplicate, unknown or no longer eligible ID {scene_id}")
            rows[scene_id] = scene(manifest[scene_id], data, i, terms)
    if not rows or (not allow_partial and len(rows) != len(manifest)):
        raise ValueError(f"{raw} found {len(rows)}/{len(manifest)} eligible test IDs")
    return [rows[k] for k in sorted(rows)]


def advance(previous, last):
    """Add a window without mutating the previous snapshot or the raw observation."""
    result = dict(last)
    hit = bool(last["success"])
    number = previous["rounds_observed"] + 1 if previous else 1
    elapsed = (number - 1) * STEPS
    result.update(
        rounds_observed=number, hit_round=number if hit else None,
        first_exit_in_round_s=last["first_exit_s"],
        first_exit_s=round((elapsed + last["cutoff_step"]) * DT, 2) if hit else None,
        cutoff_step=elapsed + last["cutoff_step"], cutoff_s=round((elapsed + last["cutoff_step"]) * DT, 2),
        winning_start_step=elapsed + last["winning_start_step"] if hit else None,
    )
    if previous is None:
        return result
    result["resets_before_cutoff"] += previous["resets_before_cutoff"] + 1
    result["min_overlap_mm2"] = min(previous["min_overlap_mm2"], last["min_overlap_mm2"])
    result["best_clearance_pct"] = max(previous["best_clearance_pct"], last["best_clearance_pct"])
    for field in ("touch_seen", "gate_seen", "native_success_seen"):
        result[field] = max(previous[field], last[field])
    for field in COUNTS:
        result[field] += previous[field]
    if previous["center_exited"]:
        for field in ("center_exited", "first_center_exit_s", *FIRST_CROSS):
            result[field] = previous[field]
    elif last["center_exited"]:
        result["first_center_exit_s"] = round(elapsed * DT + last["first_center_exit_s"], 2)
    return result


def cumulative(history, round_no):
    """Rows in history are in chronological order and stop on first success."""
    result = None
    for row in history:
        result = advance(result, row)
    if not result["success"] and len(history) < round_no:
        result["success"] = None  # Pending batch in a partial evaluation.
    return result


def iter_rounds(raw, manifest, allow_partial, rounds):
    """Retain one cumulative state per scene, freezing successes at their first exit."""
    nested = (raw / "round1").is_dir()
    totals, previous_groups = {}, {}
    eligible = manifest
    for number in range(1, rounds + 1 if nested else 2):
        folder = raw / f"round{number}" if nested else raw
        if number > 1 and allow_partial and eligible and not any(folder.glob("batch_*.npz")):
            break
        if not eligible and any(folder.glob("batch_*.npz")):
            raise ValueError(f"{folder} contains extra attempts after all scenes succeeded")
        current = batches(folder, eligible, allow_partial) if eligible else []
        for row in current:
            key = row["scene_id"]
            totals[key] = advance(totals.get(key), row)
        if allow_partial and number > 1 and len(current) < len(eligible):
            for key in eligible:
                if totals[key]["rounds_observed"] < number:
                    totals[key] = dict(totals[key], success=None)
        eligible = {r["scene_id"]: manifest[r["scene_id"]] for r in current if not r["success"]}
        rows = [totals[k] for k in sorted(totals)]
        summary = list(grouped(rows, previous_groups))
        previous_groups = {(s["group"], s["value"]): s for s in summary}
        yield number, current, rows, summary
        if len(current) and any(row["success"] is None for row in rows):
            break  # Missing outcomes cannot become eligible for the following round.
        if not eligible:
            if nested and any(any((raw / f"round{i}").glob("batch_*.npz")) for i in range(number+1, rounds+1)):
                raise ValueError("Unexpected future attempts after all scenes succeeded")
            break


def evaluate(raw, manifest, allow_partial, rounds=3):
    """In-memory API for scripts that explicitly request every window."""
    per_round, by_round = [], []
    for number, current, rows, summary in iter_rounds(raw, manifest, allow_partial, rounds):
        per_round.extend(dict(round=number, **r) for r in current)
        by_round.extend(dict(round=number, budget_s=round(number * STEPS * DT, 2), **r) for r in summary)
    return rows, summary, per_round, by_round


def summarize(group, value, rows, previous=None):
    ok = [r for r in rows if r["success"]]
    miss = [r["best_clearance_pct"] for r in rows if r["success"] == 0]
    n = len(rows)
    pending = n - len(ok) - len(miss)
    centers = sum(r["center_exited"] for r in rows)
    # Successful scenes leave the retry pool permanently. With no additions
    # the successful cohort is identical, including every motion statistic.
    unchanged = previous is not None and previous["successes"] == len(ok)
    result = previous.copy() if unchanged else {}
    result.update(group=group, value=value, scenes=n, successes=len(ok), failures=len(miss), pending=pending,
                  success_rate_pct=None if pending else 100 * len(ok) / n, center_exits=centers,
                  center_exit_rate_pct=None if pending else 100 * centers / n,
                  touch_scenes=sum(r["touch_seen"] for r in rows), gate_scenes=sum(r["gate_seen"] for r in rows))
    if not unchanged:
        result.update(native_success_at_exit=sum(r["native_success_at_exit"] for r in ok),
                      lifted_at_exit_gt10mm=sum(r["height_at_exit_mm"] > 10 for r in ok),
                      gate_at_exit=sum(r["gate_at_exit"] for r in ok),
                      successes_with_ge50mm_neighbor=sum(r["neighbors_ge50mm"] > 0 for r in ok))
        exits = Counter(r["exit_side"] for r in ok)
        for direction in SIDES:
            result[direction + "_exits"] = exits[direction]
        result.update(success_after_return=sum(r["center_reentries"] > 0 for r in ok),
                      coincident_terminal=sum(r["terminal_at_cutoff"] for r in ok))
    result.update(center_only_returned=sum(r["success"] == 0 and r["center_reentries"] > 0 for r in rows),
                  center_only_ended_outside=sum(r["success"] == 0 and r["terminations_outside"] > 0 for r in rows),
                  center_only_multiple_returns=sum(r["success"] == 0 and r["center_reentries"] >= 2 for r in rows))
    first_returns = [r for r in rows if r["success"] == 0 and r["first_cross_outcome"] == "returned"]
    result.update(center_only_first_return=len(first_returns),
                  center_only_first_return_le200ms=sum(r["first_return_delay_s"] <= .2 for r in first_returns),
                  center_only_first_return_gate_continuous=sum(r["first_return_gate_continuous"] for r in first_returns),
                  center_only_first_return_le200ms_gate_continuous=sum(
                      r["first_return_delay_s"] <= .2 and r["first_return_gate_continuous"] for r in first_returns))
    for threshold in (50, 90):
        result[f"failures_ge{threshold}pct_clearance"] = sum(v >= threshold for v in miss)
    result["failure_best_clearance_pct_mean"] = np.mean(miss) if miss else None
    result["failure_best_clearance_pct_median"] = np.median(miss) if miss else None
    if unchanged:
        return result
    for metric in ("first_exit_s", "winning_attempt_s", "height_at_exit_mm", "pads_at_exit", "gate_s",
                   "blocker_path_mm", "blocker_net_mm", "target_path_mm", "target_net_mm", "target_peak_mm",
                   "neighbor_mean_path_mm", "neighbor_mean_net_mm", "neighbor_max_peak_mm"):
        values = np.asarray([r[metric] for r in ok])
        result[metric + "_mean"] = values.mean() if ok else None
        result[metric + "_median"] = np.median(values) if ok else None
        result[metric + "_sample_variance"] = values.var(ddof=1) if len(ok) > 1 else None
    return result


def grouped(rows, previous=None):
    previous = previous or {}
    yield summarize("overall", "all", rows, previous.get(("overall", "all")))
    for group in (*GROUPS, "difficulty+available_exits", "available_exits+near_side"):
        groups = defaultdict(list)
        fields = group.split("+")
        for row in rows:
            value = row[group] if len(fields) == 1 else row[fields[0]] + "+" + row[fields[1]]
            groups[value].append(row)
        for value in sorted(groups, key=int if group == "object_count" else str):
            yield summarize(group, value, groups[value], previous.get((group, value)))


def recovery(rows, per_round, rounds, baseline=1):
    """Classify misses using only data available at the chosen baseline."""
    snapshot = {}
    for r in per_round:
        if r["round"] <= baseline:
            key = r["scene_id"]
            snapshot[key] = advance(snapshot.get(key), r)
    yield from recovery_from_snapshot(rows, snapshot, rounds, baseline)


def recovery_from_snapshot(rows, snapshot, rounds, baseline):
    baseline_s = int(STEPS * DT * baseline)
    groups = defaultdict(list)
    for final in rows:
        r = snapshot[final["scene_id"]]
        if r["success"]:
            continue
        if r["center_reentries"]:
            state = "center_returned"
        elif r["center_exited"]:
            state = "center_out_no_return"
        else:
            state = "center_never_out"
        pct = r["best_clearance_pct"]
        for key, label in (("all", f"missed_at_{baseline_s}s"), ("center", state),
                           ("best_clearance", "ge90" if pct >= 90 else "50to90" if pct >= 50 else "lt50"),
                           ("touch", "gate" if r["gate_seen"] else "pads_only" if r["touch_seen"] else "no_touch")):
            groups[key, label].append(final)
        if baseline > 1:
            for field in GROUPS:
                groups[field, r[field]].append(final)
            if pct >= 90:
                groups["within_ge90", "ge99" if pct >= 99 else "90to99"].append(final)
    for (key, label), cohort in groups.items():
        n = len(cohort)
        hits = Counter(r["hit_round"] for r in cohort)
        counts = {f"new_at_{int(k*STEPS*DT)}s": hits[k]
                  for k in range(baseline+1, rounds+1)}
        recovered = sum(counts.values())
        yield {f"first_{baseline_s}s_group": key, "value": label, "scenes": n, **counts,
               "recovered": recovered, "recovery_pct": 100*recovered/n, "remaining": n-recovered}


def retry_blocks(rounds, baseline, block_size=5, min_pp=0.5):
    """Mirror the evaluator's stopping check on complete nonoverlapping blocks."""
    streak = 0
    for start in range(baseline, len(rounds) - block_size + 1, block_size):
        block = rounds[start:start + block_size]
        last = block[-1]
        eligible = block[0]["rounds_evaluated"]
        gained = sum(row["new_successes"] for row in block)
        if eligible - gained != last["remaining_failures"]:
            raise ValueError(f"Inconsistent retry cohort ending in round {last['round']}")
        streak = streak + 1 if gained * 100 < min_pp * last["scenes"] else 0
        yield dict(first_round=start + 1, last_round=last["round"], max_seconds=int(last["budget_s"]),
                   eligible=eligible, windows=sum(row["rounds_evaluated"] for row in block),
                   gained=gained, gain_pp=gained * 100 / last["scenes"], converted_pct=100 * gained / eligible,
                   cumulative=last["cumulative_successes"], cumulative_pct=last["cumulative_success_rate_pct"],
                   remaining=last["remaining_failures"], consecutive_low_gain_blocks=streak)


def write_csv(path, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stream_rounds(args, folder):
    """Stream large tables to temporary files. Keep only two recovery snapshots."""
    snapshots, rounds = {}, []
    with (folder / "per_round_scene.csv").open("w", newline="", encoding="utf-8") as observations, \
         (folder / "cumulative_by_round.csv").open("w", newline="", encoding="utf-8") as groups:
        for number, current, rows, summary in iter_rounds(args.raw, benchmark(), args.allow_partial, args.rounds):
            if number == 1:
                scene_writer = csv.DictWriter(observations, ["round", *current[0]], lineterminator="\n")
                group_writer = csv.DictWriter(groups, ["round", "budget_s", *summary[0]], lineterminator="\n")
                scene_writer.writeheader()
                group_writer.writeheader()
            if number in (1, args.baseline_rounds):
                snapshots[number] = {r["scene_id"]: r for r in rows}
            budget = round(number * STEPS * DT, 2)
            scene_writer.writerows(dict(round=number, **r) for r in current)
            group_writer.writerows(dict(round=number, budget_s=budget, **g) for g in summary)
            group = summary[0]  # overall
            hits = sum(r["success"] for r in current)
            rounds.append(dict(
                round=number, budget_s=budget, scenes=group["scenes"],
                rounds_evaluated=len(current), new_successes=hits,
                conditional_success_rate_pct=100 * hits / len(current) if current else None,
                cumulative_successes=group["successes"], cumulative_success_rate_pct=group["success_rate_pct"],
                remaining_failures=group["failures"], pending=group["pending"],
                cumulative_center_exits=group["center_exits"], cumulative_center_exit_rate_pct=group["center_exit_rate_pct"],
            ))
            print(f"Round {number}: {hits}/{len(current)} new exits, "
                  f"{group['successes']}/{group['scenes']} cumulative, {group['pending']} pending")
    return rows, summary, rounds, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3, help="Total number of 8 s windows to score")
    parser.add_argument("--baseline-rounds", type=int, help="Also analyze failures remaining after these windows")
    parser.add_argument("--monitor-block-size", type=int, default=5)
    parser.add_argument("--monitor-min-pp", type=float, default=0.5)
    parser.add_argument("--allow-partial", action="store_true", help="Allow completed batches from a subset of test IDs.")
    args = parser.parse_args()
    if args.rounds < 1 or (args.baseline_rounds is not None and not 1 <= args.baseline_rounds < args.rounds):
        parser.error("Use positive --rounds and a smaller positive --baseline-rounds")
    if args.monitor_block_size < 1 or not 0 < args.monitor_min_pp <= 100:
        parser.error("Use a positive block size and a threshold in (0,100]")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp:
        rows, summary, rounds, snapshots = stream_rounds(args, Path(temp))
        for name in ("cumulative_by_round.csv", "per_round_scene.csv"):
            (Path(temp) / name).replace(args.output / name)
    write_csv(args.output / "per_scene.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "round_summary.csv", rounds)
    if len(rounds) > 1 and not rounds[-1]["pending"]:
        write_csv(args.output / "recovery.csv", list(recovery_from_snapshot(rows, snapshots[1], len(rounds), 1)))
        baseline = args.baseline_rounds
        if baseline and len(rounds) > baseline:
            seconds = int(baseline * STEPS * DT)
            if len(rounds) >= baseline + args.monitor_block_size:
                write_csv(args.output / "block_summary.csv",
                          list(retry_blocks(rounds, baseline, args.monitor_block_size, args.monitor_min_pp)))
            write_csv(args.output / f"recovery_after_{seconds}s.csv",
                      list(recovery_from_snapshot(rows, snapshots[baseline], len(rounds), baseline)))
            new_hits = [r for r in rows if r["success"] and r["hit_round"] > baseline]
            write_csv(args.output / f"new_successes_after_{seconds}s.csv", new_hits)


if __name__ == "__main__":
    main()
