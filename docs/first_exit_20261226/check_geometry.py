"""CPU-only independent checks of the recorded v1 first exits, starts and 200 ms QC.

Run with --raw outputs/first_exit_20261226 and optionally --output <directory>.
Use --rounds N to check N windows (default 3) and --allow-partial while
evaluate.py is still writing complete batch files. Every recorded start,
including automatic retries, must differ from all starts in earlier windows
for the same scene by more than 1e-6 rad in at least one joint.
--audit-repeated-starts writes each repeated start and its closest earlier
match to repeated_starts.csv instead of aborting. Seed validation stays strict.
Signed SAT margins are positive for separation, zero for touching, negative
for penetration. They measure projection gaps, not Euclidean closest distance.
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


LAYOUTS = Path(__file__).resolve().parents[1] / "ablation_scene_plan_20261224/v1/layouts.h5"
STEPS = 400
JOINT_ATOL = 1e-6


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def first(mask):
    """One-based first frame, or 0 for no exit."""
    return np.where(mask.any(axis=0), mask.argmax(axis=0) + 1, 0)


def sat(corners, region, recorded):
    """Compare the convex projection of all 8 corners with the access rectangle."""
    xy = corners[..., :2].astype(np.float64)
    lo, hi = region[:, ::2].astype(np.float64), region[:, 1::2].astype(np.float64)
    gap = np.maximum(lo - xy.max(axis=2), xy.min(axis=2) - hi).max(axis=2)
    # Cardinal separation suffices for exit. A strictly interior centroid
    # proves overlap. Check all remaining frames and measure each logged exit.
    center = xy.mean(axis=2)
    test = (gap < 0) & ((center <= lo) | (center >= hi)).any(axis=2)
    hit = np.flatnonzero(recorded)
    test[recorded[hit] - 1, hit] = True
    t, r = np.where(test)
    i, j = np.triu_indices(8, 1)  # includes every possible projected hull edge
    for k in range(0, len(t), 2048):
        f, s = t[k:k + 2048], r[k:k + 2048]
        points = xy[f, s] - ((lo[s] + hi[s]) / 2)[:, None]
        half = (hi[s] - lo[s]) / 2
        dx, dy = (points[:, i] - points[:, j]).transpose(2, 0, 1)
        proj = points[:, :, 0, None] * dy[:, None] - points[:, :, 1, None] * dx[:, None]
        radius = half[:, :1] * abs(dy) + half[:, 1:] * abs(dx)
        margin = np.maximum(proj.min(axis=1), -proj.max(axis=1)) - radius
        norm = np.hypot(dx, dy)
        unit = np.divide(margin, norm, where=norm > 0, out=np.full_like(margin, -np.inf))
        gap[f, s] = np.maximum(gap[f, s], unit.max(axis=1))
    return first(gap >= 0), gap * 1000


class StartHistory:
    """Exact maximum-joint-distance queries over disjoint blocks of earlier starts."""

    def __init__(self, scene_ids, repeats=None):
        self.scene_ids = scene_ids
        self.repeats = repeats
        self.counts = np.zeros(len(scene_ids), dtype=np.int64)
        self.blocks = []
        self.spacing = 0.

    def add(self, poses, starts, rows, period):
        # Separate layouts by more than the largest possible joint difference.
        # Reindex if a later batch expands that bound. No limits on joint poses
        # are assumed, and row IDs refer to the manifest, not the local batch.
        layout = rows[starts[:, 0]]
        bound = float(np.abs(poses).max())
        if self.spacing <= 4 * bound:
            spacing = 8 * bound + 1.
            for i, (size, tree, refs) in enumerate(self.blocks):
                points = tree.data.copy()
                points[:, 0] = np.rint(points[:, 0] / self.spacing) * spacing
                self.blocks[i] = size, cKDTree(points), refs
            self.spacing = spacing
        points = np.column_stack((layout * self.spacing, poses))
        refs = np.column_stack((np.full(len(layout), period), starts[:, 1:]))
        pairs = self.counts[layout].sum()
        if period > 1:
            require((self.counts[rows] > 0).all(), "Missing earlier starts")
        best = np.full(len(layout), np.inf)
        previous = np.empty_like(refs)
        for _, tree, old_refs in self.blocks:
            distance, idx = tree.query(points, p=np.inf, distance_upper_bound=self.spacing / 2)
            closer = distance < best
            best[closer] = distance[closer]
            previous[closer] = old_refs[idx[closer]]
        # Match the precision of the original maximum absolute difference.
        best = best.astype(poses.dtype)
        if period > 1:
            require(np.isfinite(best).all(), "Missing same-scene reference in start index")
        for i in np.flatnonzero(best <= JOINT_ATOL):
            require(self.repeats is not None, f"Repeated joint pose at layout row {layout[i]}, "
                    f"window {period}, max joint difference {best[i]} rad")
            self.repeats.append(dict(scene_id=self.scene_ids[layout[i]], round=period,
                                     step=refs[i, 1], seed=refs[i, 2], prior_round=previous[i, 0],
                                     prior_step=previous[i, 1], prior_seed=previous[i, 2],
                                     max_joint_diff_rad=float(best[i])))

        # Each layout occurs in one batch per window. Insert only after querying,
        # so within-window resets never count as cross-window comparisons.
        np.add.at(self.counts, layout, 1)
        size = 1
        while self.blocks and self.blocks[-1][0] == size:
            _, old, old_refs = self.blocks.pop()
            points = np.vstack((old.data, points))
            refs = np.vstack((old_refs, refs))
            size *= 2
        self.blocks.append((size, cKDTree(points), refs))
        return int(pairs), float(best.min())


def check_starts(z, rows, period, done, seed, history):
    """Start step 0 precedes action 1. No next action follows a final-frame done."""
    starts = z["start_row_step_seed"]
    poses = z["start_positions"]
    require(poses.shape == (len(starts), z["joints"].shape[1]) and np.isfinite(poses).all(),
            "Invalid start positions")
    step, row = np.where(np.vstack((np.ones(len(rows), dtype=bool), done[:-1])))
    order = np.lexsort((starts[:, 0], starts[:, 1]))
    np.testing.assert_array_equal(starts[order, :2], np.column_stack((row, step)),
                                  err_msg="Initial or post-termination start missing, duplicate or mistimed")
    np.testing.assert_allclose(poses[order[:len(rows)]], z["joints"], atol=JOINT_ATOL, rtol=0)
    counter = np.full(len(rows), STEPS * (period - 1))
    for idx, actual in zip(row, starts[order, 2]):
        expected = random.Random(f"{seed}:{rows[idx]}:{counter[idx]}").randrange(2**63 - 1)
        require(actual == expected, f"Wrong IK seed for layout row {rows[idx]}, reset {counter[idx]}")
        counter[idx] += 1
    pairs, minimum = history.add(poses, starts, rows, period)
    return len(starts), pairs, minimum


def check_batch(z, layouts, rows, period, meta, differences, qc, history, steps=STEPS):
    ids = z["scene_id"].astype(str)
    np.testing.assert_array_equal(ids, layouts["scene_id"][rows].astype(str))
    np.testing.assert_array_equal(z["ids"], layouts["pool_ids"][rows])
    np.testing.assert_array_equal(z["active"], z["ids"] >= 0)
    region = z["region"]
    np.testing.assert_allclose(region, layouts["access_region"][rows], rtol=0, atol=2e-6)
    require(float(z["dt"]) == .02 and z["valid"].all(), "Invalid dt or state")
    np.testing.assert_array_equal(z["term_names"], meta["terms"])
    done, area, corners = z["done"], z["overlap"], z["corners"]
    require(done.shape == area.shape == (steps, len(rows)) and corners.shape == (*done.shape, 8, 3),
            "Unexpected frames, scenes or corners")
    require(np.isfinite(corners).all() and np.isfinite(area).all() and (area >= 0).all()
            and (z["initial_overlap"] > 0).all(), "Invalid geometry")
    np.testing.assert_array_equal(done, z["term"].any(axis=2))
    starts, pairs, minimum = check_starts(z, rows, period, done, meta["seed"], history)
    if period == 1:
        for name, dist, end, pads, delta in zip(ids, z["qc_displacement"], z["qc_done"],
                                                z["qc_pads"], z["qc_same_start"], strict=True):
            require(np.isfinite(dist) and np.isfinite(delta), f"Invalid QC at {name}")
            qc.append(dict(scene_id=name, max_3d_mm=float(dist) * 1000, done=int(end),
                           peak_blocker_pads=int(pads), max_start_diff_rad=float(delta)))
    logged = first(area == 0)
    geom, gap = sat(corners, region, logged)
    hit = np.flatnonzero(logged)
    margins = gap[logged[hit] - 1, hit]
    different = np.flatnonzero(logged != geom)
    for i in different:
        # Earliest disagreement always occurs on one of the two first exits.
        frame = min(v for v in (logged[i], geom[i]) if v)
        differences.append(dict(round=period, scene_id=ids[i], logged_step=logged[i], sat_step=geom[i],
                                first_difference_step=frame, sat_margin_mm=gap[frame - 1, i],
                                logged_area_mm2=float(area[frame - 1, i]) * 1e6))
    cutoff = np.where(logged, logged, steps)
    retry = (done & (np.arange(1, steps + 1)[:, None] < cutoff)).sum()
    return rows[logged == 0], dict(scenes=len(rows), logged_exits=len(hit), sat_exits=int((geom > 0).sum()),
        first_step_differences=len(different), sat_only=int(((geom > 0) & (logged == 0)).sum()),
        logged_only=int(((logged > 0) & (geom == 0)).sum()), starts=starts, terminals=int(done.sum()),
        last_step_terminals=int(done[-1].sum()), retries_before_cutoff=int(retry),
        cross_round_start_pairs=pairs), margins, minimum


def check(raw, rounds, partial, repeats=None):
    require(rounds > 0, "At least one window is required")
    meta = json.loads((raw / "run.json").read_text())
    require(meta["layouts_sha256"] == hashlib.sha256(LAYOUTS.read_bytes()).hexdigest(), "Layout hash mismatch")
    with h5py.File(LAYOUTS) as f:
        layouts = {k: f[k][:3240] for k in ("scene_id", "pool_ids", "access_region")}
    candidates = np.arange(3240)
    results, differences, qc = [], [], []
    history = StartHistory(layouts["scene_id"].astype(str), repeats)
    for period in range(1, rounds + 1):
        folder = raw / f"round{period}"
        files = set(folder.glob("batch_*.npz"))
        size = meta["num_envs"]
        expected = {folder / f"batch_{j:04d}.npz": candidates[j:j + size]
                    for j in range(0, len(candidates), size)}
        require(not files - expected.keys(), f"Extra or ineligible batches in {folder}")
        pending = sum(len(rows) for path, rows in expected.items() if path not in files)
        later = any(p for r in range(period + 1, rounds + 1) for p in (raw / f"round{r}").glob("batch_*.npz"))
        require(not pending or (partial and not later), f"Round {period} missing {pending} eligible scenes")
        require(len(candidates) or not later, "Found retries after every scene had already exited")
        if not files:
            break
        misses, stats, margins, min_joint_diff = [], [], [], np.inf
        for path in sorted(files):
            with np.load(path, allow_pickle=False) as z:
                try:
                    failed, counts, gaps, minimum = check_batch(
                        z, layouts, expected[path], period, meta, differences, qc, history)
                except (KeyError, ValueError, AssertionError) as error:
                    raise ValueError(f"{path}: {error}") from error
            misses.extend(failed)
            stats.append(counts)
            margins.extend(gaps)
            min_joint_diff = min(min_joint_diff, minimum)
        totals = {k: sum(row[k] for row in stats) for k in stats[0]}
        discrepancies = [abs(r["sat_margin_mm"]) for r in differences if r["round"] == period]
        results.append(dict(round=period, eligible=len(candidates), pending=pending, **totals,
                            min_cross_round_max_joint_diff_rad=min_joint_diff if np.isfinite(min_joint_diff) else None,
                            min_logged_sat_margin_mm=min(margins, default=None),
                            min_abs_difference_margin_mm=min(discrepancies, default=None),
                            max_abs_difference_margin_mm=max(discrepancies, default=None)))
        if pending:
            break
        candidates = np.asarray(misses, dtype=int)
    return results, differences, qc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Root containing run.json and round directories")
    parser.add_argument("--output", type=Path, help="Optional output directory for validation CSVs")
    parser.add_argument("--rounds", type=int, default=3, help="Number of successive 8 s windows (default 3)")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--audit-repeated-starts", action="store_true",
                        help="Log repeated joint poses to a separate CSV and continue checking")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.audit_repeated_starts and not args.output:
        parser.error("--audit-repeated-starts requires --output")
    repeats = [] if args.audit_repeated_starts else None
    results, differences, qc = check(args.raw, args.rounds, args.allow_partial, repeats)
    if not results:
        print("No completed batches yet.")
        return
    mm = [r["max_3d_mm"] for r in qc]
    qc_stats = dict(scenes=len(qc), done=sum(r["done"] for r in qc),
                    blocker_touch=sum(r["peak_blocker_pads"] > 0 for r in qc),
                    max_start_diff_rad=max(r["max_start_diff_rad"] for r in qc),
                    median_mm=np.median(mm), p95_mm=np.percentile(mm, 95), max_mm=max(mm))
    for row in results:
        print(row)
    print("Zero command, 200 ms", qc_stats)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        if repeats is not None:
            print("Repeated starts", len(repeats))
            with (args.output / "repeated_starts.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=("scene_id", "round", "step", "seed", "prior_round",
                                                      "prior_step", "prior_seed", "max_joint_diff_rad"),
                                        lineterminator="\n")
                writer.writeheader()
                writer.writerows(repeats)
        for name, records in (("geometry_check", results), ("sat_differences", differences),
                              ("qc_200ms", qc), ("qc_200ms_summary", [qc_stats])):
            columns = records[0].keys() if records else (
                "round", "scene_id", "logged_step", "sat_step", "first_difference_step", "sat_margin_mm", "logged_area_mm2")
            with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
