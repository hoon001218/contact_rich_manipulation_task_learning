"""Compare two-sample tactile evidence with Blocker-only telemetry, on CPU."""
import csv
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save


def persist(pads, episode):
    # Same inner pad at consecutive samples. Exclude fingertip caps and palm.
    inner = pads[:, [1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]]
    return (inner & np.vstack([np.zeros_like(inner[:1]), inner[:-1]])
            & np.r_[False, episode[1:] == episode[:-1]][:, None])


def all_scenes(f, first, meta, stages, rec):
    """Include retries before arrival, or the complete window on failures."""
    out = []
    for key, row in stages.items():
        if key[0] != rec:
            continue
        scene = int(key[1])
        base = (scene - first) * meta["steps_per_scene"]
        end = int(row["arrival_frame"]) + 1 if row["success"] == "True" else meta["steps_per_scene"]
        sl = slice(base, base + end)
        assert (f["scene_generation"][sl] == scene).all()
        assert f["tactile_valid"][sl].all() and f["tactile_blocker_valid"][sl].all()
        episodes = f["episode_index"][sl]
        obs = f["tactile_contact"][sl].astype(bool)
        block = f["tactile_blocker_contact"][sl].astype(bool)
        p, b = persist(obs, episodes), persist(block, episodes)
        hit = np.flatnonzero(block.any(1))
        extra = p.any(1) & ~(p & b).any(1)
        # Start from the first signal available to the actor without knowing its source.
        first_obs = np.flatnonzero(obs.any(1))
        k = first_obs[0] if len(first_obs) else end
        window = np.arange(k, min(k+10, end))
        if window.size:
            window = window[episodes[window] == episodes[k]]
        out.append(dict(recording=rec, scene=scene, seed=row["seed"], success=row["success"],
                        samples=len(obs), any_touch=int(obs.any(1).sum()), block_touch=int(block.any(1).sum()),
                        mismatch=int((obs != block).any(1).sum()), held_obs=int(p.any(1).sum()),
                        held_block=int(b.any(1).sum()), same=int((p & b).any(1).sum()),
                        mismatch_held=int((p != b).any(1).sum()), unconfirmed=int(extra.sum()),
                        obs_first_block=int(k < end and block[k].any()),
                        obs_first_exact=int(k < end and np.array_equal(obs[k], block[k])),
                        obs_10_held=int(p[window].any(1).sum()),
                        obs_10_same=int((p & b)[window].any(1).sum()),
                        first_exact=int(bool(hit.size) and np.array_equal(obs[hit[0]], block[hit[0]])),
                        prior_touch=int(bool(hit.size) and obs[:hit[0]].any())))
    return out


def compare():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    early = read(HERE.parent / "training_comparison_20261218/grasp_avoidance.csv")
    wins = read(ROOT / "evaluation_discussion/displacement_phase_scenes.csv")
    with (HERE / "partial_wrap_contact.csv").open() as source:
        diagnostic = {(r["recording"], int(r["scene"]), int(r["step"])): r
                      for r in csv.DictReader(source)}
    rows, full = [], []
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        assert np.isclose(info["tactile_threshold_N"], .01)
        assert [i for i, name in enumerate(info["tactile_pad_names"])
                if name.endswith("_4" if "thumb" in name else "_3")] == [4, 7, 10, 13, 16]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            full.extend(all_scenes(f, first, meta, stages, rec))
            for scope, table in [("first200", early), ("successful_reset", wins)]:
                for key, row in table.items():
                    if key[0] != rec:
                        continue
                    scene = int(key[1])
                    base = (scene - first) * meta["steps_per_scene"]
                    if scope == "first200":
                        a = base + round(float(stages[key]["first_contact_s"]) / .02) - 1
                        start, stop = a - int(row["pre_samples"]), a + 10
                    else:
                        start = base + int(row["episode_start_frame"])
                        stop = base + int(row["arrival_frame"]) + 1
                        a = start + int(row["contact_step"])
                    sl = slice(start, stop)
                    assert f["episode_step"][start] == 1 and (f["scene_generation"][sl] == scene).all()
                    assert (f["episode_index"][sl] == f["episode_index"][start]).all()
                    assert f["tactile_valid"][sl].all() and f["tactile_blocker_valid"][sl].all()
                    obs = f["tactile_contact"][sl].astype(bool)
                    block = f["tactile_blocker_contact"][sl].astype(bool)
                    assert np.flatnonzero(block.any(1))[0] == a - start
                    ep = f["episode_index"][sl]
                    p, b = persist(obs, ep), persist(block, ep)
                    t = np.arange(start, stop)
                    pre = t < a
                    active = block.any(1)
                    on = p.any(1)
                    same = (p & b).any(1)
                    r = dict(scope=scope, recording=rec, scene=scene, seed=stages[key]["seed"],
                             total=len(t), pre_any_obs=int(obs[pre].any()), pre_held=int(on[pre].any()),
                             after_held=int(on[~pre].any()), after_same=int(same[~pre].any()),
                             onset_is_blocker=int(same[on][0]) if on.any() else "",
                             samples_held=int(on.sum()), samples_same=int(same.sum()),
                             samples_block_held=int(b.any(1).sum()), contact=int(active.sum()),
                             contact_exact=int((active & (obs == block).all(1)).sum()),
                             contact_extra=int((active & (obs & ~block).any(1)).sum()),
                             contact_missing=int((active & (block & ~obs).any(1)).sum()))
                    if scope == "successful_reset":
                        ix = np.flatnonzero(active)
                        diag = [diagnostic.pop((rec, scene, int(k))) for k in ix]
                        assert all(int(d["n"]) == block[k].sum() for k, d in zip(ix, diag))
                        pair = np.array([int(d["pair"]) for d in diag], bool)
                        closer = np.array([float(d["closer"]) > 0 for d in diag])
                        r.update(positive_v=int(closer.sum()), positive_v_held=int(on[ix][closer].sum()),
                                 pair=int(pair.sum()), pair_held=int(on[ix][pair].sum()))
                    rows.append(r)
    assert not diagnostic and len(rows) == 397
    # Align columns across both cohorts. Leave unavailable diagnostics empty.
    for r in rows:
        for k in ["positive_v", "positive_v_held", "pair", "pair_held"]:
            r.setdefault(k, "")
    save("observable_wrap.csv", rows)
    assert len(full) == 324
    save("observable_wrap_all.csv", full)
    for status in ("True", "False"):
        part = [r for r in full if r["success"] == status]
        print("Success", status, len(part))
        print({k: (sum(r[k] for r in part), sum(r[k] > 0 for r in part)) for k in list(full[0])[4:]})
    for scope in ("first200", "successful_reset"):
        cohort = [r for r in rows if r["scope"] == scope]
        print(scope, len(cohort))
        print({k: sum(r[k] for r in cohort if r[k] != "") for k in list(rows[0])[4:]})
        print("any held", sum(r["samples_held"] > 0 for r in cohort))
        print("any contact mismatch", sum(r["contact_exact"] < r["contact"] for r in cohort))


if __name__ == "__main__":
    compare()
