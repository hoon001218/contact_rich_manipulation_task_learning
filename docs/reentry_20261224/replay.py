"""Rescore the first episodes of the recorded Base 17,600 policy on CPU."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRACE = (ROOT / "test_logs/base_computer/contact_manipulation_symmetric/2026-12-23_03-23-51"
         / "videos/model_17600_directions/_work/directions")
sys.path.insert(0, str(HERE.parent / "ablation_scene_plan_20261224"))
from build_scenes import LayoutGeometryCache, catalog, m


def reconstruct():
    """Rebuild the exact initial reserved patches and check them against the recorded layouts."""
    geometries, rules = catalog()
    cache = LayoutGeometryCache()
    for seed in range(2886, 2890):
        trace = dict(np.load(TRACE / f"trace_{seed}.npz"))
        layouts = json.loads((TRACE / f"layouts_{seed}.json").read_text())
        np.testing.assert_allclose(trace["step_dt"], .02)
        assert len(layouts) == trace["frames"].shape[1]
        for i, row in enumerate(layouts):
            layout = (row["layout_near_side"], row["layout_near_status"], row["layout_far_status"])
            sample = m.sample_sequential_scene(geometries, rules, seed=int(trace["episode_seed"][i]),
                                               layout=layout, geometry_cache=cache)
            np.testing.assert_array_equal(sample.active_ids, trace["object_ids"][i, trace["active"][i]])
            assert sample.blocker_id == trace["role_ids"][i, 1]
            paths = sample.parameter_certificate["layout_paths"]
            assert paths.keys() == row["layout_paths"].keys()
            for side in paths:
                np.testing.assert_allclose(paths[side], row["layout_paths"][side], atol=1e-6, rtol=0)
            end = np.flatnonzero(trace["frames"][:, i, 6])[0] + 1
            frames = trace["frames"][:end, i]
            xy = np.vstack((trace["start"][i, :2], frames[:, 9:11]))
            rectangles = np.asarray(m._sequential_patches(sample, rules, True), dtype=np.float32)
            delta = xy[:, None] - xy[:, None].clip(rectangles[:, ::2], rectangles[:, 1::2])
            distance = np.linalg.norm(delta, axis=-1).min(1)
            yield seed, i, frames, distance, trace["start"][i], trace["region"][i]


def score(seed, i, frames, distance, start, bounds):
    # Units are integrated reward, meters and seconds. Include the terminal step.
    q = np.r_[0., frames[:, 2]].astype(float)
    xy = np.vstack((start[:2], frames[:, 9:11]))
    d = distance.astype(float)
    n = frames[:, 3] * frames[:, 4]
    depth = np.minimum(xy - bounds[::2], bounds[1::2] - xy).min(1).clip(min=0.).astype(float)
    assert depth[0] > 0
    outside = depth == 0
    armed = np.maximum.accumulate(outside)[1:]
    inward = np.where(armed, np.maximum(np.diff(depth), 0.), 0.)
    last_wrap = np.maximum.accumulate(np.where((inward == 0) & (n > 0), np.arange(1, len(n)+1), 0))
    pads = np.r_[1., n][last_wrap]
    step = np.minimum(inward / .08, 1.)
    loss = np.minimum(np.clip(-np.diff(q), 0., 1.), 3 * step)
    geometry = .6 * loss + .84 * step
    cost = pads * geometry  # Former pad-weighted policy for offline comparison.
    clearance = .60 * n * np.maximum(np.diff(q), 0.)
    relocation = .84 * n * np.clip(-np.diff(d) / .08, 0., 1.)
    # These two running records are only for offline diagnostics.
    recovered_c = clearance - .60 * n * np.diff(np.maximum.accumulate(q))
    recovered_r = relocation - .84 * n * np.clip(-np.diff(np.minimum.accumulate(d)) / .08, 0., 1.)
    after_exit = np.maximum.accumulate(outside)[:-1]
    after_return = np.maximum.accumulate(inward > 0)
    complete = np.maximum.accumulate(frames[:, 16] == 0)
    returns = outside[:-1] & ~outside[1:]
    # Discount only from each entry to the next entry or episode end.
    # Never reset this local analysis clock on a direction change inside.
    clock = np.arange(len(n))
    discount = after_return * .95 ** (clock - np.maximum.accumulate(np.where(returns, clock, 0)))
    count = int(returns.sum())
    return dict(seed=seed, env_id=i, steps=len(frames), center_exited=int(armed.any()), reentries=count,
                reentry_steps=int((inward > 0).sum()), max_depth_mm=1000 * (depth[1:] * armed).max(),
                cumulative_inward_mm=1000 * inward.sum(), clearance=clearance.sum(), relocation=relocation.sum(),
                recovered_clearance=recovered_c.sum(), recovered_relocation=recovered_r.sum(),
                recovered_clearance_after_full_exit=recovered_c[np.r_[False, complete[:-1]]].sum(),
                recovered_clearance_after_center_exit=recovered_c[after_exit].sum(),
                recovered_relocation_after_center_exit=recovered_r[after_exit].sum(),
                recovered_after_return=(recovered_c + recovered_r)[after_return].sum(),
                discounted_recovery=np.dot(discount, recovered_c + recovered_r),
                discounted_unit_cost=np.dot(discount, cost),
                unit_cost=cost.sum(), max_unit_step_cost=cost.max(),
                cost_at_minus_1_3=1.3*cost.sum(), success_ever=int(frames[:, 0].any()),
                geometry_cost=geometry.sum(), discounted_geometry_cost=np.dot(discount, geometry),
                cost_at_minus_7_5=7.5 * geometry.sum())


def save(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = [score(*record) for record in reconstruct()]
    assert len(rows) == 1280
    save("per_scene.csv", rows)
    for name in ("steps", "center_exited", "reentries", "reentry_steps", "clearance", "relocation",
                 "recovered_clearance", "recovered_relocation", "recovered_clearance_after_full_exit",
                 "recovered_clearance_after_center_exit", "recovered_relocation_after_center_exit",
                 "recovered_after_return", "unit_cost"):
        print(name, sum(row[name] for row in rows))
    table, comparison = [], []
    matched = 1.3 * sum(r["unit_cost"] for r in rows) / sum(r["geometry_cost"] for r in rows)
    for group, subset in [
        ("any_return", [row for row in rows if row["reentries"]]),
        ("single_return", [row for row in rows if row["reentries"] == 1]),
        ("multiple_returns", [row for row in rows if row["reentries"] >= 2]),
        ("no_recovered_pay", [row for row in rows if row["reentries"] and row["recovered_after_return"] < 1e-6]),
    ]:
        recovered = np.array([row["recovered_after_return"] for row in subset])
        discounted = np.array([row["discounted_recovery"] for row in subset])
        unit_discounted = np.array([row["discounted_unit_cost"] for row in subset])
        has_recovery = recovered > 1e-6
        unit = np.array([row["unit_cost"] for row in subset])
        geometry = np.array([row["geometry_cost"] for row in subset])
        geometry_discounted = np.array([row["discounted_geometry_cost"] for row in subset])
        for mode, scale in ([("last_wrap", w) for w in (0., 1., 1.2, 1.3, 1.4, 1.5)]
                            + [("fixed", w) for w in (1.3, 7., matched, 7.5, 8.)]):
            cost = (unit if mode == "last_wrap" else geometry) * scale
            discounted_cost = (unit_discounted if mode == "last_wrap" else geometry_discounted) * scale
            net = recovered - cost
            result = dict(group=group, scenes=len(subset), weight=-scale, recovered=recovered.sum(),
                              cost=cost.sum(), cost_over_recovery=cost.sum()/recovered.sum() if has_recovery.any() else "",
                              median_cost=np.median(cost), p95_cost=np.percentile(cost, 95),
                              median_net=np.median(net), scenes_with_recovery=int(has_recovery.sum()),
                              nonpositive_net_with_recovery=int(np.sum((net <= 0.) & has_recovery)),
                              nonpositive_discounted_with_recovery=int(np.sum(
                                  (discounted <= discounted_cost) & has_recovery)))
            if mode == "last_wrap":
                table.append(result)
            if mode == "fixed" or scale == 1.3:
                comparison.append(dict(multiplier=mode, mean_abs_net=np.abs(net).mean(), **result))
        print(group, table[-3])
    save("weight_comparison.csv", table)
    save("pad_comparison.csv", comparison)


if __name__ == "__main__":
    main()
