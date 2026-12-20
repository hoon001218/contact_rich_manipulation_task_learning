"""Rescore the same 180 archived windows with no preferred contact posture."""
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save


def windows():
    source = read(HERE / "wrap_scenes.csv")
    info = read(HERE.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    for rec in sorted({k[0] for k in source}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        terms = meta["telemetry"]["reward_term_names"]
        cols = [terms.index(t) for t in ("clearance", "blocker_relocation", "object_collision")]
        assert meta["step_dt_s"] == .02 and meta["iteration"] == 88700
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            for k, prev in source.items():
                if k[0] != rec or not int(prev["eligible"]):
                    continue
                i = (int(k[1])-first)*meta["steps_per_scene"] + round(float(stages[k]["first_contact_s"])/.02)-1
                a = i - int(info[k]["pre_samples"])
                full = slice(a, i+10)
                assert f["episode_step"][a] == 1 and (f["episode_index"][full] == f["episode_index"][i]).all()
                pads = f["tactile_blocker_contact"][full].astype(bool)
                assert not pads[:-10].any() and pads[-10].any()
                assert f["tactile_blocker_valid"][full].all()
                n = pads[-10:].sum(1)
                held = (pads[-10:] & pads[-11:-1]).sum(1)
                active = f["object_active"][a].astype(bool)
                ids = np.flatnonzero(active & ~f["object_blocker"][a].astype(bool) & ~f["object_target"][a].astype(bool))
                start = f["object_initial_obb_center_w"][a, ids, :2].astype(float) + f["env_origin_w"][a, :2]
                delta = f["object_obb_center_w"][full][:, ids, :2].astype(float) - start
                peak = np.maximum.accumulate(np.linalg.norm(delta, axis=2).max(axis=1)*1000)[-10:]
                c, r, cost = f["reward_contributions"][full][:, cols].astype(float).T
                assert np.all(cost<=0) and np.isclose(peak[-1], float(prev["early_mm"]))
                # Archived weights are 30, 30, -0.5. D's object cost is half of that.
                p = (c+r)[-10:]
                assert np.isclose(p.sum(),float(prev["progress"]))
                g = np.exp2(-peak/10)
                scale = .8 + .4*g
                persist = held/np.maximum(n,1)
                result = dict(recording=rec, scene=k[1], peak_pads=n.max(), early_mm=peak[-1],
                              arrived=prev["arrived"], arrival_mm=prev["arrival_mm"],
                              multi_opposed=int(prev["group"]=="multi_opposed"),
                              cost_pre_D=cost[:-10].sum()/2, cost_touch_D=cost[-10:].sum()/2,
                              original=p.sum(), preserve=p@scale,
                              preserve_held=p@(.8+.4*g*persist))
                for half in (5,20):
                    result[f"preserve_{half}"] = p@(.8+.4*np.exp2(-peak/half))
                yield result


def summarize(rows):
    clean = np.array([float(r["arrival_mm"] or "inf") < 10 for r in rows])
    early = np.array([r["early_mm"] < 10 for r in rows])
    multi = np.array([bool(r["multi_opposed"]) for r in rows])
    assert clean.sum() == 33 and (multi & clean).sum() == 19
    old = np.array([r["original"] for r in rows])
    for method in ("original","preserve","preserve_held","preserve_5","preserve_20"):
        score = np.array([r[method] for r in rows])
        yield dict(method=method, scenes=len(rows), total=score.sum(), change_pct=100*(score.sum()/old.sum()-1),
                   clean_share_pct=100*score[clean].sum()/score.sum(), multi_share_pct=100*score[multi].sum()/score.sum(),
                   clean_multi_share_pct=100*score[clean & multi].sum()/score.sum(),
                   clean_within_early_pct=100*score[clean].sum()/score[early].sum(),
                   abs_delta_sum=abs(score-old).sum())


if __name__ == "__main__":
    rows = list(windows())
    assert len(rows) == 180
    save("reward_only_scenes.csv", rows)
    save("reward_only_summary.csv", list(summarize(rows)))
