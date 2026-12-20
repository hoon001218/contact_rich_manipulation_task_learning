"""Compare palm contact before and after first clearance using archived CPU data."""
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save
from inner_digit_bonus import inner_count
from wrap_enclosure import pad_offsets, rotate


def collect():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    wins = read(ROOT / "evaluation_discussion/displacement_phase_scenes.csv")
    rows, gaps = [], []
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["step_dt_s"] == .02 and meta["steps_per_scene"] == 400 and meta["iteration"] == 88700
        names = tuple(meta["telemetry"]["tactile_pad_names"])
        assert names[0] == "right_plam_force_sensor" and np.isclose(meta["telemetry"]["tactile_threshold_N"], .01)
        offset = pad_offsets(names)[0]
        terms = meta["telemetry"]["reward_term_names"]
        cols = [terms.index(t) for t in ("clearance", "blocker_relocation")]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            for key, r in stages.items():
                if key[0] != rec:
                    continue
                a = (int(key[1]) - first) * 400
                sl = slice(a, a + 400)
                assert (f["scene_generation"][sl] == int(key[1])).all()
                assert f["tactile_blocker_valid"][sl].all() and f["tactile_valid"][sl].all()
                ep = f["episode_index"][sl]
                pads = f["tactile_blocker_contact"][sl].astype(bool)
                obs = f["tactile_contact"][sl, 0].astype(bool)
                palm = pads[:, 0]
                previous = np.vstack([np.zeros_like(pads[:1]), pads[:-1]])
                previous[np.r_[True, ep[1:] != ep[:-1]]] = False
                held = palm & previous[:, 0]
                fingers = inner_count(previous, pads)
                progress = f["reward_contributions"][sl][:, cols].sum(1) > 0
                t = np.arange(400)
                common = dict(recording=rec, scene=key[1], seed=r["seed"], asset=r["object"])
                if r["success"] == "True":
                    k = int(r["arrival_frame"])
                    cuts = {"success": t <= k, "after": (t > k) & (ep == ep[k]), "later": (t > k) & (ep != ep[k])}
                    start = int(wins[key]["episode_start_frame"])
                    assert (ep[start:k+1] == ep[k]).all() and f["episode_step"][a+start] == 1
                    b, = np.flatnonzero(f["object_blocker"][a+k])
                    win = slice(a+start, a+k+1)
                    assert f["object_obb_valid"][win, b].all()
                    pose = f["tactile_pad_pose_w"][win, 0].astype(float)
                    point = pose[:, :3] + rotate(pose[:, 3:], offset)
                    center = f["object_obb_center_w"][win, b].astype(float)
                    inv = f["object_obb_rotation_w"][win, b].astype(float)*[1., -1., -1., -1.]
                    corners = f["object_obb_corners_w"][win, b].astype(float)
                    half = abs(rotate(inv[:, None], corners-center[:, None])).max(1)
                    gap = np.linalg.norm(np.maximum(abs(rotate(inv, point-center))-half, 0), axis=1)*1000
                    for i in np.flatnonzero(pads[start:k+1].any(1)):
                        j = start + i
                        gaps.append(dict(**common, step=i, n=pads[j].sum(), palm=int(palm[j]),
                                         tips_only=int(pads[j,[4,7,10,13,16]].sum() == pads[j].sum()),
                                         held_inner=fingers[j], palm_gap_mm=gap[i]))
                else:
                    cuts = {"failure": t >= 0}
                for scope, m in cuts.items():
                    if not m.any():
                        continue
                    rows.append(dict(**common, scope=scope, samples=m.sum(), contact=(m & pads.any(1)).sum(),
                                     palm_obs=(m & obs).sum(), palm=(m & palm).sum(),
                                     palm_alone=(m & palm & (pads.sum(1)==1)).sum(),
                                     held=(m & held).sum(), held_inner=(m & held & (fingers>0)).sum(),
                                     held_multi=(m & held & (fingers>=2)).sum(),
                                     held_inner_progress=(m & held & (fingers>0) & progress).sum()))
    assert len(gaps) == 3848 and sum(r["samples"] for r in rows) == 324*400
    assert not any(r["palm"] for r in gaps)
    save("palm_support_scenes.csv", rows)
    save("palm_support_gap.csv", gaps)
    for scope in ("success", "failure", "after", "later"):
        group = [r for r in rows if r["scope"] == scope]
        print(scope, len(group), {k: (int(sum(r[k] for r in group)), int(sum(r[k]>0 for r in group)))
                                  for k in list(group[0])[5:]})
    for tips in (1, 0):
        g = [r for r in gaps if r["n"] in (3,4) and r["tips_only"] == tips]
        print("tips_only", tips, len(g), np.percentile([r["palm_gap_mm"] for r in g], [25, 50, 75]))


if __name__ == "__main__":
    collect()
