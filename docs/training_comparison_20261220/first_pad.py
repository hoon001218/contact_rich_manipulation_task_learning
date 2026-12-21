"""Which pad arrives first? Reuse the archived 10-sample windows and winning attempts."""
from collections import Counter
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save
from wrap_enclosure import pad_offsets, rotate


def collect():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    wins = read(ROOT / "evaluation_discussion/displacement_phase_scenes.csv")
    fixed = read(HERE.parent / "training_comparison_20261218/contact_pairs.csv")
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        names = tuple(info["tactile_pad_names"])
        tips = np.array([n.endswith("_4" if "thumb" in n else "_3") for n in names])
        assert list(np.flatnonzero(tips)) == [4, 7, 10, 13, 16]
        assert names[0] == "right_plam_force_sensor"
        inner = ~tips
        inner[0] = False  # measure palm separately
        offsets = pad_offsets(names)
        joints = [info["robot_joint_names"].index(f"right_{digit}_1_joint")
                  for digit in ("index", "middle", "ring", "little")]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for scope, table in (("first200", fixed), ("winning", wins)):
                for key, src in table.items():
                    if rec != key[0]:
                        continue
                    base = (int(key[1]) - origin) * meta["steps_per_scene"]
                    r = stages[key]
                    if scope == "first200":
                        t = base + round(float(r["first_contact_s"]) / .02) - 1
                        stop = t + 10
                        cmd = f["accepted_action"][t-5, 8:12]
                        assert f["episode_index"][t-5] == f["episode_index"][t]
                        assert np.isclose(cmd.mean(), float(src["pre100_action"]))
                        action = "flex" if (cmd == 2).all() else "extend" if (cmd == -2).all() else "mixed"
                    else:
                        start = base + int(src["episode_start_frame"])
                        t = start + int(src["contact_step"])
                        stop = base + int(src["arrival_frame"]) + 1
                        assert not f["tactile_blocker_contact"][start:t].any()
                        action = ""
                    history = slice(t - 1, stop)
                    assert (f["scene_generation"][history] == int(key[1])).all()
                    assert f["tactile_blocker_valid"][history].all()
                    assert (f["episode_index"][history] == f["episode_index"][t]).all()
                    p = f["tactile_blocker_contact"][t:stop].astype(bool)
                    assert not f["tactile_blocker_contact"][t-1].any() and p[0].any()
                    if scope == "first200":
                        assert p.sum(1).max() == int(src["peak"]) and p[0].sum() == int(src["start"])
                    assert not p[:, 0].any()
                    assert np.array_equal(f["tactile_blocker_collection_index"][t:stop],
                                          np.where(p, np.flatnonzero(f["object_blocker"][t])[0], -1))
                    first = "mixed" if p[0, inner].any() and p[0, tips].any() else (
                            "tip" if p[0, tips].any() else "inner")
                    idx = np.flatnonzero(p[:, inner].any(1))
                    held = (p[1:, inner] & p[:-1, inner]).any(1)
                    b, = np.flatnonzero(f["object_blocker"][t-1])
                    assert f["object_obb_valid"][t-1, b] and f["tactile_valid"][t-1].all()
                    pose = f["tactile_pad_pose_w"][t-1].astype(float)
                    center = f["object_obb_center_w"][t-1, b].astype(float)
                    inv = f["object_obb_rotation_w"][t-1, b].astype(float) * [1., -1., -1., -1.]
                    corners = f["object_obb_corners_w"][t-1, b].astype(float)
                    half = abs(rotate(inv, corners-center)).max(0)
                    point = pose[:, :3] + rotate(pose[:, 3:], offsets)
                    gap = np.linalg.norm(np.maximum(abs(rotate(inv, point-center))-half, 0), axis=1)*1000
                    assert np.isfinite(gap).all()
                    yield dict(recording=rec, scene=key[1], seed=r["seed"], scope=scope, asset=r["object"],
                               first=first, first_n=p[0].sum(), pre100_command=action,
                               finger_angle_rad=f["robot_joint_position"][t][joints].mean(),
                               inner_seen=int(idx.size > 0), inner_held=int(held.any()),
                               before_break=int(idx.size > 0 and p[:idx[0]+1].any(1).all()),
                               first_inner_ms=idx[0]*20 if idx.size else "",
                               palm_pre20_mm=gap[0], inner_mean_pre20_mm=gap[inner].mean(),
                               peak=p.sum(1).max(), thumb_first=int(p[0, 1:5].any()),
                               contact_samples=p.any(1).sum())


if __name__ == "__main__":
    rows = list(collect())
    assert Counter(r["scope"] for r in rows) == {"first200": 187, "winning": 210}
    save("first_pad.csv", rows)
    for scope in ("first200", "winning"):
        g = [r for r in rows if r["scope"] == scope]
        print(scope, Counter(r["first"] for r in g))
        tips = [r for r in g if r["first"] == "tip"]
        for flag in (1, 0):
            group = [r for r in tips if r["inner_seen"] == flag]
            print("inner", flag, len(group), "held", sum(r["inner_held"] for r in group),
                  "no gap", sum(r["before_break"] for r in group),
                  "median", {k: np.median([r[k] for r in group]) for k in
                             ("palm_pre20_mm", "inner_mean_pre20_mm", "contact_samples")},
                  "command", Counter(r["pre100_command"] for r in group))

    for action in ("flex", "extend", "mixed"):
        group = [r for r in rows if r["scope"] == "first200" and r["pre100_command"] == action]
        tips = [r for r in group if r["first"] == "tip"]
        print(action, "all", len(group), "tips first", len(tips),
              "inner later", sum(r["inner_seen"] for r in tips),
              "before break", sum(r["before_break"] for r in tips),
              "initial thumb", sum(r["thumb_first"] for r in tips),
              "median angle", np.median([r["finger_angle_rad"] for r in tips]))
