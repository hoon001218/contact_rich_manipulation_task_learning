"""Replay within-finger contact scores on saved trajectories. No simulation."""
import json
import sys

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save

sys.path.insert(0, str(HERE.parent/"training_comparison_20261216"))
from probe_pretouch import rotate


def measure(pads, gap, decay=20.0):
    # Tuple entries follow one digit from proximal to distal. Fingertip caps
    # are omitted from the pairs. Two thumb pairs compete for a single slot.
    i = np.array([1, 2, 5, 8, 11, 14])
    j = i+1
    anchor = pads[:, i] | pads[:, j]
    soft = anchor * np.exp(-np.maximum(gap[:, i],gap[:, j])/decay)
    digit = np.column_stack((soft[:,:2].max(1), soft[:,2:]))
    sustained = np.minimum(digit, np.vstack((np.zeros_like(digit[:1]), digit[:-1])))
    return digit, sustained, (pads[:,i] & pads[:,j]).any(1)


def collect(*, with_geometry=False):
    stages = read(ROOT/"evaluation_discussion/stage_scene_comparisons.csv")
    pairs = read(HERE.parent/"training_comparison_20261218/contact_pairs.csv")
    status = read(HERE.parent/"training_comparison_20261218/grasp_avoidance.csv")
    wins = read(ROOT/"evaluation_discussion/displacement_phase_scenes.csv")
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((ROOT/rec/"metadata.json").read_text())
        assert meta["step_dt_s"] == .02 and meta["iteration"] == 88700
        info = meta["telemetry"]
        tips = np.array([p.endswith("_4" if "thumb" in p else "_3") for p in info["tactile_pad_names"]])
        assert list(np.flatnonzero(tips)) == [4,7,10,13,16]
        joints = [info["robot_joint_names"].index(f"right_{d}_{k}_joint")
                  for d in ("index","middle","ring","little") for k in (1,2)]
        with h5py.File(ROOT/rec/"telemetry.h5","r") as f:
            origin = int(f["scene_generation"][0])
            for scope, table in (("first200",pairs),("success",wins)):
                for key,r in table.items():
                    if key[0] != rec:
                        continue
                    s = stages[key]
                    first = (int(key[1])-origin)*meta["steps_per_scene"]
                    if scope=="first200":
                        a = first + round(float(s["first_contact_s"])/.02)-1
                        reset = a - int(status[key]["pre_samples"])
                        stop = a+10
                        action = float(r["pre100_action"])
                        group = "close" if action==2 else "open" if action==-2 else "mixed"
                    else:
                        a = first + int(r["episode_start_frame"])
                        reset = a
                        stop = first + int(r["arrival_frame"])+1
                        group = "success"
                    sl = slice(a, stop)
                    b, = np.flatnonzero(f["object_blocker"][a])
                    assert f["object_obb_valid"][sl,b].all() and f["tactile_blocker_valid"][sl].all()
                    assert (f["episode_index"][sl] == f["episode_index"][a]).all()
                    assert (f["scene_generation"][sl] == int(key[1])).all()
                    pose = f["tactile_pad_pose_w"][sl].astype(float)
                    center = f["object_obb_center_w"][sl,b].astype(float)[:,None]
                    inv = f["object_obb_rotation_w"][sl,b].astype(float)[:,None]*[1.,-1.,-1.,-1.]
                    half = abs(rotate(inv, f["object_obb_corners_w"][sl,b].astype(float)-center)).max(1,keepdims=True)
                    gap = np.linalg.norm(np.maximum(0,abs(rotate(inv,pose[:,:,:3]-center))-half),axis=-1)*1000
                    pads = f["tactile_blocker_contact"][sl].astype(bool)
                    n = pads.sum(axis=1)
                    assert n.any() and np.isfinite(gap).all()
                    if scope == "first200":
                        assert n[0] and not f["tactile_blocker_contact"][a-1].any()
                        assert n.max()==int(r["peak"])
                    else:
                        assert f["episode_step"][a]==1 and np.flatnonzero(n)[0]==int(r["contact_step"])
                    q = f["robot_joint_position"][sl].astype(float)[:,joints].reshape(-1,4,2)
                    curl = q.sum(2).mean(1)
                    raw, held, strict = measure(pads, gap)
                    w = held.mean(axis=1)
                    assert (w>=0).all() and (w<=1).all()
                    assert f["episode_step"][reset] == 1 and f["episode_index"][reset] == f["episode_index"][a]
                    others = np.flatnonzero(f["object_active"][reset].astype(bool)
                                            & ~f["object_blocker"][reset].astype(bool)
                                            & ~f["object_target"][reset].astype(bool))
                    init = f["object_initial_obb_center_w"][reset,others,:2].astype(float)+f["env_origin_w"][reset,:2]
                    xy = f["object_obb_center_w"][reset:stop][:,others,:2].astype(float)
                    displacement = np.maximum.accumulate(np.linalg.norm(xy-init,axis=2).max(1)*1000)[a-reset:]
                    if scope=="first200":
                        assert np.isclose(displacement[-1],float(status[key]["early_neighbor_mm"]))
                    increments = np.diff(np.maximum.accumulate(w),prepend=0)
                    assert np.isclose(increments.sum(), w.max())
                    protected = .30 * (increments @ np.exp2(-displacement/10))
                    samples = ((n==3)|(n==4))
                    tips_only = ~pads[:,~tips].any(1)
                    row = dict(scope=scope, recording=rec, scene=key[1], seed=s["seed"], asset=s["object"], group=group,
                               contact_samples=int((n>0).sum()), palm=int(pads[:,0].sum()),
                               peak_pads=int(n.max()), strict=int(strict.any()), raw_peak=raw.mean(1).max(),
                               held_peak=w.max(), peak_without_thumb=held[:,1:].mean(1).max(),
                               held_peak10=measure(pads,gap,10)[1].mean(1).max(),
                               held_peak30=measure(pads,gap,30)[1].mean(1).max(),
                               bonus=.30*w.max(), bonus_protected=protected, neighbor_peak_mm=displacement[-1],
                               first_positive_ms=int((np.flatnonzero(w>0)[0]-np.flatnonzero(n)[0])*20) if w.any() else "",
                               arrived=int(status[key]["arrival_same_attempt"]) if scope=="first200" else 1)
                    samples_data = [dict(recording=rec, scene=key[1], step=int(t), n=int(n[t]),
                                         tips_only=int(tips_only[t]), thumb=int(pads[t,1:5].any()),
                                         palm_distance_mm=gap[t,0], mean_curl=curl[t], score=w[t])
                                    for t in np.flatnonzero(samples)]
                    if with_geometry:
                        links = ["right_thumb_3", "right_thumb_4",
                                 "right_index_2", "right_middle_2", "right_ring_2", "right_little_2"]
                        axes = f["robot_body_pose_w"][sl].astype(float)[:, [info["robot_body_names"].index(x) for x in links]]
                        angles = f["robot_joint_position"][sl].astype(float)[:, [info["robot_joint_names"].index(x+"_joint") for x in links]]
                        yield row, (pose, center, inv, half, pads, curl, displacement, info["tactile_pad_names"], axes, angles)
                    else:
                        yield row, samples_data


if __name__=="__main__":
    scenes, samples = [], []
    for row, data in collect():
        scenes.append(row)
        if row["scope"]=="success":
            samples.extend(data)
    assert len(scenes)==397 and len(samples)==558
    save("finger_wrap_scenes.csv",scenes)
    save("finger_wrap_34.csv",samples)
