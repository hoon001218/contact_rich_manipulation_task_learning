"""Rescore archived model_88700 progress for a range of contact histories. No simulator required."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview"
BETA = 0.5
METHODS = ("same20", "same60", "same100", "ramp100", "count20", "groups20")


def contact_extras(pads):
    """Extra pad equivalents before beta. k intervals span k + 1 measurements."""
    active = pads.copy()
    n = pads.sum(1)
    extras = []
    for k in range(1, 6):
        active[k:] &= pads[:-k]
        active[:k] = False
        if k == 1:
            groups = np.stack([part.any(1) for part in np.split(active, [1, 5, 8, 11, 14], axis=1)], 1)
            group_extra = np.maximum(groups.sum(1) - 1, 0)
        extras.append(np.maximum(active.sum(1) - 1, 0))
    count_extra = np.maximum(np.minimum(n, np.r_[0, n[:-1]]) - 1, 0)
    return dict(same20=extras[0], same60=extras[2], same100=extras[4], ramp100=np.mean(extras, axis=0),
                count20=count_extra, groups20=group_extra)


def score(s, scope, pads, force, rewards, quality):
    n = pads.sum(1)
    assert n[0] > 0
    h = np.r_[0, (pads[1:] & pads[:-1]).sum(1)]
    c, r, hold = rewards.T
    assert np.allclose(hold, .02 * 3 * .5 * (n + h), atol=1e-6)
    assert (c >= 0).all() and (r >= 0).all() and not (c[n == 0].any() or r[n == 0].any())
    # Legacy recordings used 30 for both terms. Only rescale the recorded relocation term.
    progress = c + (75 / 30) * r
    extra = contact_extras(pads)
    assert np.array_equal(extra["same20"], np.maximum(h - 1, 0))
    assert (extra["same20"] <= extra["count20"]).all()
    assert (extra["same100"] <= extra["ramp100"]).all()
    assert (extra["ramp100"] <= extra["same20"]).all()
    unit = force / np.maximum(np.linalg.norm(force, axis=2, keepdims=True), 1.e-8)
    pair = pads[:, :, None] & pads[:, None, :]
    diverge = np.any(pair & (unit @ unit.transpose(0, 2, 1) <= -.5), axis=(1, 2))
    discount = .95 ** np.arange(len(n))
    # Include progress made before first touch and during contact interruptions.
    high = np.maximum.accumulate(np.maximum(quality, 0))
    fresh = np.diff(high)[-len(n):]
    raw_c = np.maximum(np.diff(quality)[-len(n):], 0)
    assert np.allclose(c, .02 * 30 * n * raw_c, atol=1e-5)
    retained = np.divide(fresh, raw_c, out=np.zeros_like(fresh), where=raw_c > 0)
    row = dict(recording=s["recording"], seed=s["seed"], scene=s["scene"], scope=scope,
               reserved_side="", exit_side="", distance_change_mm="", initial_ratio="",
               scene_success=int(s["success"]=="True"), first_window=s["first_touch_window"],
               samples=len(n), peak=int(n.max()), all_contact=int((n > 0).all()), held_peak=int(h.max()),
               only_tips=int(not pads[:, [0,1,2,3,5,6,8,9,11,12,14,15]].any()),
               divergent_any=int(diverge.any()), progress=progress.sum(), clearance=c.sum(),
               relocation=(75/30)*r.sum(), hold=hold.sum(), discounted=progress @ discount,
               first100=progress[:5].sum(), divergent=progress[diverge].sum())
    for name, k in extra.items():
        scale = BETA * k / np.maximum(n, 1)
        bonus = progress * scale
        row.update({name: bonus.sum(), name+"_discounted": bonus @ discount,
                    name+"_divergent": bonus[diverge].sum(), name+"_clearance": (c*scale).sum(),
                    name+"_relocation": (r*2.5*scale).sum(),
                    name+"_fresh_clearance": (c*scale*retained).sum()})
    return row


def collect():
    direction = ARCHIVE / "evaluation_discussion/reward_direction_2026-12-12"
    with (direction / "successful_episodes.csv").open() as f:
        placements = {(r["recording"], r["scene"]): r for r in csv.DictReader(f)}
    with (ARCHIVE / "evaluation_discussion/stage_scene_comparisons.csv").open() as f:
        scenes = list(csv.DictReader(f))
    assert len(scenes) == 324
    for rec in sorted({s["recording"] for s in scenes}):
        meta = json.loads((ARCHIVE / rec / "metadata.json").read_text())
        dt = meta["step_dt_s"]
        assert dt == .02
        terms = meta["telemetry"]["reward_term_names"]
        ids = [terms.index(x) for x in ("clearance", "blocker_relocation", "blocker_contact_hold")]
        with h5py.File(ARCHIVE / rec / "telemetry.h5", "r") as f:
            episodes = f["episode_index"][:]
            scene_ids = f["scene_generation"][:]
            for s in scenes:
                if s["recording"] != rec or (s["seed"],s["scene"]) == ("1273","10"):
                    continue
                first = (int(s["scene"]) - int(scene_ids[0])) * meta["steps_per_scene"]
                windows = {}
                if s["first_touch_window"] == "eligible":
                    start = first + round(float(s["first_contact_s"])/dt) - 1
                    windows["first200"] = (start,start+10)
                if s["success"] == "True":
                    stop = first + int(s["arrival_frame"]) + 1
                    begin = stop - int(f["episode_step"][stop-1])
                    assert begin >= first and f["episode_step"][begin] == 1
                    start = begin + np.flatnonzero(f["tactile_blocker_contact"][begin:stop].any(1))[0]
                    windows["to_arrival"] = (start,stop)
                for scope,(start,stop) in windows.items():
                    sl = slice(start,stop)
                    assert (scene_ids[sl] == int(s["scene"])).all() and (episodes[sl] == episodes[start]).all()
                    assert (episodes[start-1] != episodes[start] or not f["tactile_blocker_contact"][start-1].any())
                    assert f["tactile_blocker_valid"][sl].all()
                    pads = f["tactile_blocker_contact"][sl]
                    blocker = int(np.flatnonzero(f["object_blocker"][start])[0])
                    assert (f["tactile_blocker_collection_index"][sl][pads] == blocker).all()
                    if scope == "first200":
                        assert pads.sum(1).max() == int(s["first_touch_max_pads"])
                    assert f["episode_step"][start] > 1
                    first_step = start + 1 - int(f["episode_step"][start])
                    assert first_step >= first and f["episode_step"][first_step] == 1
                    q = f["task_clearance_quality"][first_step:stop].astype(float)
                    row = score(s,scope,pads,f["tactile_blocker_force_w"][sl].astype(float),
                                f["reward_contributions"][sl][:,ids].astype(float),q)
                    if scope == "to_arrival":
                        detail = placements[rec,s["scene"]]
                        assert np.isclose(row["clearance"], float(detail["clearance_sum"]))
                        assert np.isclose(row["relocation"], 2.5*float(detail["relocation_sum"]))
                        ratio = float(detail["inferred_denominator_scene_step_1_mm2"]) / float(detail["initial_obb_overlap_mm2"])
                        row.update(reserved_side=detail["reserved_side"], exit_side=detail["exit_side"],
                                   distance_change_mm=float(detail["distance_change_mm"]), initial_ratio=ratio)
                    yield row


def summarize(group, rows):
    def total(key):
        return sum(r[key] for r in rows)
    for method in METHODS:
        valid = [r for r in rows if r["progress"] > 0]
        bonus = total(method)
        relocation = method + "_relocation"
        yield dict(group=group, method=method, n=len(rows), paid=sum(r[method] > 0 for r in rows),
                   baseline_relocation_paid=sum(r["relocation"] > 0 for r in rows),
                   baseline_relocation_pct=100*total("relocation")/total("progress"),
                   r_only_paid=sum(r[relocation] > 0 for r in rows),
                   r_only_total_pct=100*total(relocation)/total("progress"),
                   r_only_median_pct=100*np.median([r[relocation]/r["progress"] for r in valid]),
                   positive_base=len(valid), median_pct=100*np.median([r[method]/r["progress"] for r in valid]),
                   total_pct=100*bonus/total("progress"),
                   discounted_pct=100*total(method+"_discounted")/total("discounted"),
                   bonus_divergent_pct=100*total(method+"_divergent")/bonus if bonus else None,
                   base_divergent_pct=100*total("divergent")/total("progress"),
                   fresh_clearance_pct=(100*total(method+"_fresh_clearance")/total(method+"_clearance")
                                        if total(method+"_clearance") else None),
                   first100_pct=100*total("first100")/total("progress"))


def write(filename, rows):
    with (OUT / filename).open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    data = list(collect())
    early = [r for r in data if r["scope"] == "first200"]
    arrived = [r for r in data if r["scope"] == "to_arrival"]
    assert (len(early),len(arrived)) == (186,209)
    selections = dict(first200=early, to_arrival=arrived,
                      fast_arrival=[r for r in arrived if r["first_window"]=="completed_before_landmark"])
    for side in ("left", "right", "both"):
        group = [r for r in arrived if r["reserved_side"] == side]
        selections["reserved_"+side] = group
        selections["checked_"+side] = [r for r in group if .9 <= r["initial_ratio"] <= 1.1]
    for group, rows in [("continuous200",[r for r in early if r["all_contact"]]), ("arrival",arrived)]:
        for tag, lo, hi in [("1_2",1,2),("3_4",3,4),("5plus",5,17)]:
            selections[group+"_"+tag] = [r for r in rows if lo <= r["peak"] <= hi]
    write("multi_contact_scenes.csv",data)
    write("multi_contact_summary.csv",[x for name,group in selections.items() for x in summarize(name,group)])
