"""Offline analysis with model_88700 telemetry. No simulator or trainer imports."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview"


def read(path):
    with path.open() as file:
        return {(r["recording"], r["scene"]): r for r in csv.DictReader(file)}


def save(name, rows):
    with (HERE / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    scenes = read(HERE.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    scales = read(HERE.parent / "training_comparison_20261216/progress_scale_first200.csv")
    for rec in sorted({k[0] for k in scenes}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        names = info["tactile_pad_names"]
        parts = np.array([n.split("_")[1] for n in names])
        tips = np.array([n.endswith("_4" if "thumb" in n else "_3") for n in names])
        assert tips.sum() == 5 and len(set(parts)) == 6
        ii, jj = np.where(np.triu((parts[:, None] != parts[None, :]) &
                                   ~(tips[:, None] & tips[None, :]), k=1))
        no_thumb = (parts[ii] != "thumb") & (parts[jj] != "thumb")
        cols = [info["reward_term_names"].index(t) for t in ("clearance", "blocker_relocation")]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            for k, r in scenes.items():
                if k[0] != rec:
                    continue
                i = (int(k[1]) - first) * meta["steps_per_scene"] + round(float(stages[k]["first_contact_s"])/.02) - 1
                start = i - int(r["pre_samples"])
                sl = slice(i, i+10)
                assert (f["episode_index"][start:i+10] == f["episode_index"][i]).all()
                assert f["tactile_blocker_valid"][sl].all() and f["episode_step"][start] == 1
                pads = f["tactile_blocker_contact"][sl].astype(bool)
                n = pads.sum(axis=1)
                assert n.max() == int(r["peak"]) and n[0] >= 1
                forces = f["tactile_blocker_force_w"][sl].astype(float)
                unit = forces / np.maximum(1e-9, np.linalg.norm(forces, axis=-1, keepdims=True))
                sep = np.clip(-(unit[:, ii] * unit[:, jj]).sum(axis=-1), 0, 1)
                sep *= pads[:, ii] & pads[:, jj]
                # The same eligible pair must have opposed normals now and one step ago.
                held = np.minimum(sep, np.vstack((np.zeros_like(sep[:1]), sep[:-1])))
                q = held.max(axis=1)
                ids = np.flatnonzero(f["object_active"][start].astype(bool) &
                                     ~f["object_blocker"][start].astype(bool) &
                                     ~f["object_target"][start].astype(bool))
                assert len(ids) == int(r["neighbors"])
                init = f["object_initial_obb_center_w"][start, ids, :2].astype(float) + f["env_origin_w"][start, :2]
                delta = f["object_obb_center_w"][start:i+10][:, ids, :2].astype(float) - init
                peak = np.maximum.accumulate(np.linalg.norm(delta, axis=2).max(axis=1)*1000)[-10:]
                assert np.isclose(peak[-1], float(r["early_neighbor_mm"]))
                c, rel = f["reward_contributions"][sl][:, cols].astype(float).T
                eligible = k in scales and .9 <= float(scales[k]["initial_ratio"]) <= 1.1
                if eligible:
                    np.testing.assert_allclose([c.sum(), rel.sum()], [float(scales[k]["C"]), .4*float(scales[k]["R"])], atol=1e-6)
                progress = c + rel
                assert not np.any((n == 0) & (progress != 0))
                one = progress / np.maximum(1, n)
                narrow = (n == 3) | (n == 4)
                only_tips = narrow & ~pads[:, ~tips].any(axis=1)
                row = dict(recording=rec, scene=k[1], eligible=int(eligible), group=r["group"],
                           arrived=int(r["arrival_same_attempt"]), early_mm=peak[-1],
                           arrival_mm=r["arrival_neighbor_mm"], frames34=narrow.sum(),
                           tips34=only_tips.sum(), opposed34=(narrow & (q>=.5)).sum(),
                           q_max=q.max(), q_no_thumb_max=held[:, no_thumb].max(),
                           progress=progress.sum() if eligible else "", extra_pad=one.sum() if eligible else "",
                           opposed=(one*q).sum() if eligible else "")
                for half in (5, 10, 20):
                    scale = np.exp2(-peak / half)
                    row[f"preserve{half}"] = (one*scale).sum() if eligible else ""
                    row[f"both{half}"] = (one*q*scale).sum() if eligible else ""
                yield row


def summarize(rows):
    # Fractions of the candidate increment, not success rates of trained policies.
    for metric in ("progress", "extra_pad", "opposed", "preserve5", "both5",
                   "preserve10", "both10", "preserve20", "both20"):
        extra = np.array([r[metric] for r in rows])
        early = np.array([r["early_mm"] < 10 for r in rows])
        later = np.array([r["arrived"] and float(r["arrival_mm"]) < 10 for r in rows], dtype=bool)
        assert not np.any(later & ~early)
        arrived = np.array([bool(r["arrived"]) for r in rows])
        multi = np.array([r["group"] == "multi_opposed" for r in rows])
        base = np.array([r["progress"] for r in rows])
        total = base if metric == "progress" else base+extra
        yield dict(metric=metric, samples=len(rows), paid=(extra>0).sum(), sum=extra.sum(),
                   multi_pct=100*extra[multi].sum()/extra.sum(), arrival_pct=100*extra[arrived].sum()/extra.sum(),
                   preserved_arrivals=later.sum(), preserved_pct=100*extra[later].sum()/extra.sum(),
                   multi_preserved_arrivals=(multi & later).sum(),
                   multi_preserved_pct=100*extra[multi & later].sum()/extra.sum(),
                   preserved_among_early_pct=100*extra[later].sum()/extra[early].sum(),
                   combined_preserved_pct=100*total[later].sum()/total.sum())


if __name__ == "__main__":
    rows = list(collect())
    valid = [r for r in rows if r["eligible"]]
    assert (len(rows), len(valid)) == (187, 180)
    save("wrap_scenes.csv", rows)
    save("wrap_scores.csv", list(summarize(valid)))
