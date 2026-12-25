"""CPU-only rescore of saved first episodes. Does not import Isaac Sim or train a policy."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reentry_20261224"))
import replay as ref

EARLY = ref.TRACE.parents[2] / "best_20261224" / "directions"


def episodes():
    geometries, rules = ref.catalog()
    cache = ref.LayoutGeometryCache()
    for seed in range(2886, 2890):
        late = dict(np.load(ref.TRACE / f"trace_{seed}.npz"))
        np.testing.assert_allclose(late["step_dt"], .02)
        traces = {17600: late}
        if seed <= 2887:
            early = dict(np.load(EARLY / f"trace_{seed}.npz"))
            np.testing.assert_array_equal(early["blocker"], late["blocker"])
            for key in ("initial", "region", "start"):
                np.testing.assert_allclose(early[key], late[key], atol=1e-6, rtol=0)
            traces[3950] = early
        layouts = json.loads((ref.TRACE / f"layouts_{seed}.json").read_text())
        assert len(layouts) == late["frames"].shape[1]
        for i, row in enumerate(layouts):
            layout = tuple(row[f"layout_{k}"] for k in ("near_side", "near_status", "far_status"))
            sample = ref.m.sample_sequential_scene(geometries, rules, seed=int(late["episode_seed"][i]),
                                                   layout=layout, geometry_cache=cache)
            np.testing.assert_array_equal(sample.active_ids, late["object_ids"][i, late["active"][i]])
            assert sample.blocker_id == late["role_ids"][i, 1]
            paths = sample.parameter_certificate["layout_paths"]
            assert paths.keys() == row["layout_paths"].keys()
            for side in paths:
                np.testing.assert_allclose(paths[side], row["layout_paths"][side], atol=1e-6, rtol=0)
            rect = np.asarray(ref.m._sequential_patches(sample, rules, True), dtype=np.float32)
            for model, trace in traces.items():
                frames = trace["frames"][:, i]
                frames = frames[:np.flatnonzero(frames[:, 6])[0] + 1]
                start, bounds = trace["start"][i], trace["region"][i]
                xy = np.vstack((start[:2], frames[:, 9:11]))
                delta = xy[:, None] - xy[:, None].clip(rect[:, ::2], rect[:, 1::2])
                d = np.linalg.norm(delta, axis=-1).min(1).astype(float)
                yield model, seed, i, frames, start, bounds, xy, d


def progress(q, d, n):
    """Include reset in q and d. n is zero on ineligible transitions."""
    def pay(prev_q, prev_d):
        c = .6 * n * np.maximum(q[1:] - prev_q, 0.)
        r = .84 * n * np.clip((prev_d - d[1:]) / .08, 0., 1.)
        return c + r

    base = pay(q[:-1], d[:-1])
    record = pay(np.maximum.accumulate(q)[:-1], np.minimum.accumulate(d)[:-1])
    # A second variant tracks endpoints of eligible steps, still capped by this step's gain.
    eligible = np.r_[True, n > 0]
    hi = np.maximum.accumulate(np.where(eligible, q, -np.inf))[:-1]
    lo = np.minimum.accumulate(np.where(eligible, d, np.inf))[:-1]
    gated = pay(np.maximum(hi, q[:-1]), np.minimum(lo, d[:-1]))
    assert np.all((0 <= record) & (record <= gated + 1e-9) & (gated <= base + 1e-9))
    return base, record, gated


def check():
    q = np.array([0., .5, .25, .5, .75])
    base, record, gated = progress(q, np.zeros_like(q), np.ones(4))
    np.testing.assert_allclose(base, [.30, 0., .15, .15])
    np.testing.assert_allclose(record, [.30, 0., 0., .15])
    np.testing.assert_allclose(gated, record)
    q = np.array([0., .6, .45, .5, .5, .7])
    _, record, gated = progress(q, np.zeros_like(q), np.array([0., 0., 1., 1., 1.]))
    np.testing.assert_allclose(record, [0., 0., 0., 0., .06])
    np.testing.assert_allclose(gated, [0., 0., .03, 0., .12])
    _, record, _ = progress(np.zeros(5), np.array([.16, .05, .1, .05, 0.]), np.ones(4))
    np.testing.assert_allclose(record, [.84, 0., 0., .525])


def measure(model, seed, i, f, start, bounds, xy, d):
    prior = ref.score(seed, i, f, d, start, bounds)
    q = np.r_[0., f[:, 2]].astype(float)
    n = (f[:, 3] * f[:, 4]).astype(float)
    base, record, gated = progress(q, d, n)
    depth = np.minimum(xy - bounds[::2], bounds[1::2] - xy).min(1)
    returned = np.maximum.accumulate((depth[:-1] <= 0.) & (depth[1:] > 0.))
    after_only = np.where(returned, record, base)
    cost = prior["cost_at_minus_7_5"]
    np.testing.assert_allclose(base.sum(), prior["clearance"] + prior["relocation"], atol=1e-7)
    np.testing.assert_allclose((base - record).sum(),
                               prior["recovered_clearance"] + prior["recovered_relocation"], atol=1e-7)
    np.testing.assert_allclose((base - after_only).sum(), prior["recovered_after_return"], atol=1e-7)
    if (model, seed, i) == (17600, 2887, 50):
        assert depth.min() > 0 and cost == 0
        # 3.54 s to 3.90 s, with a 20 ms step. Compare the same 18 transitions.
        window = slice(177, 195)
        assert np.all(n[window] > 0) and np.max(np.abs(np.diff(d)[window])) < .08
        signed = .60 * np.diff(q) + .84 * np.clip(-np.diff(d) / .08, -1., 1.)
        variants = {"base": base, "signed_variable_pads": n * signed,
                    "signed_fixed_10_pads": 10 * signed, "record": record}
        save("sugar_box_cycle_rewards.csv", [
            dict(rule=name, steps=len(values[window]), total=values[window].sum(),
                 discounted_from_3_54s=np.dot(.95 ** np.arange(len(values[window])), values[window]))
            for name, values in variants.items()
        ])
        save("sugar_box.csv", [
            dict(t_s=j * .02, x_mm=float(x) * 1000, y_mm=float(y) * 1000,
                 depth_mm=float(z) * 1000, base=c, record=h)
            for j, ((x, y), z, c, h) in enumerate(zip(
                xy, depth, np.r_[0., base.cumsum()], np.r_[0., record.cumsum()]))
        ])
    return dict(model=model, seed=seed, env_id=i, success_ever=prior["success_ever"],
                center_exited=prior["center_exited"], path_xy_mm=1000 * np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(),
                displacement_xy_mm=1000 * np.linalg.norm(xy[-1]-xy[0]),
                reentries=prior["reentries"], base=base.sum(), cost=cost, net_fixed=base.sum()-cost,
                record=record.sum(), gated=gated.sum(), after_only=after_only.sum(),
                pre_base=base[~returned].sum(), pre_record=record[~returned].sum(),
                pre_gated=gated[~returned].sum(), post_base=base[returned].sum(),
                post_record=record[returned].sum(), post_gated=gated[returned].sum())


def aggregate(label, rows):
    def total(k):
        return sum(r[k] for r in rows)

    def count(k):
        return sum(r[k] > 1e-6 for r in rows)

    return dict(group=label, scenes=len(rows), returned=count("reentries"), success_ever=count("success_ever"),
                negative_fixed=sum(r["net_fixed"] < -1e-6 for r in rows),
                cost_without_progress=sum(r["cost"] > 1e-6 and r["base"] <= 1e-6 for r in rows),
                **{k: total(k) for k in ("base", "cost", "net_fixed", "record", "gated", "after_only",
                                        "pre_base", "pre_record", "pre_gated", "post_base", "post_record", "post_gated")},
                **{f"positive_{k}": count(k) for k in ("base", "record", "gated", "after_only")})


def save(name, rows):
    with (HERE / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    check()
    data = [measure(*ep) for ep in episodes()]
    assert len(data) == len({(r["model"], r["seed"], r["env_id"]) for r in data}) == 1536
    groups = []
    for model, paired in ((3950, True), (17600, True), (17600, False)):
        rows = [r for r in data if r["model"] == model and (not paired or r["seed"] <= 2887)]
        assert len(rows) == (256 if paired else 1280)
        label = f"{model}_{'paired' if paired else 'all'}"
        groups.append(aggregate(label, rows))
        groups.append(aggregate(label + "_success", [r for r in rows if r["success_ever"]]))
        groups.append(aggregate(label + "_never_exited", [r for r in rows if not r["center_exited"]]))
    save("per_episode.csv", data)
    save("summary.csv", groups)
