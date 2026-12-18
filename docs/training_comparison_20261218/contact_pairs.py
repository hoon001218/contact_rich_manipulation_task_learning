"""Inspect only the archived first-touch windows. No simulation or policy inference."""
import csv
import json
from pathlib import Path
import h5py
import numpy as np

here = Path(__file__).resolve().parent
old = here.parent / "training_comparison_20261216"
source = here.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview"
def read(path):
    with path.open() as f:
        return {(r["recording"], r["scene"]): r for r in csv.DictReader(f)}

pre = read(old / "archived_first_contact_200ms.csv")
stage = read(source / "evaluation_discussion/stage_scene_comparisons.csv")
groups = np.repeat(np.arange(6), [1, 4, 3, 3, 3, 3])
diff = groups[:,None] != groups[None,:]
thu = (groups[:,None] == 1) | (groups[None,:] == 1)
rows = []
for rec in sorted(set(k[0] for k in pre)):
    meta = json.loads((source / rec / "metadata.json").read_text())
    assert meta["step_dt_s"] == .02
    with h5py.File(source / rec / "telemetry.h5", "r") as f:
        scene0 = int(f["scene_generation"][0])
        for key,r in pre.items():
            if key[0] != rec:
                continue
            s = stage[key]
            i = (int(key[1]) - scene0) * meta["steps_per_scene"] + round(float(s["first_contact_s"]) / .02) - 1
            sl = slice(i, i+10)
            assert (f["episode_index"][sl] == f["episode_index"][i]).all()
            assert (f["scene_generation"][sl] == int(key[1])).all()
            assert f["tactile_blocker_valid"][sl].all()
            pads = f["tactile_blocker_contact"][sl].astype(bool)
            n = pads.sum(-1)
            assert n[0] >= 1 and n.max() == int(r["max_pads"])
            force = f["tactile_blocker_force_w"][sl].astype(float)
            u = force / np.maximum(1e-9,np.linalg.norm(force,axis=-1,keepdims=True))
            sep = -(u @ u.transpose(0,2,1))
            pair = (pads[:,:,None] & pads[:,None,:]) & diff
            held = pads & np.vstack([np.zeros_like(pads[:1]),pads[:-1]])
            held_pair = held[:,:,None] & held[:,None,:] & diff
            score = np.where(held_pair, np.maximum(0,sep), 0).max(axis=(1,2))
            angles = (sep >= .5) & pair
            flags = angles.any(axis=(1,2))
            same = (angles & np.concatenate([np.zeros_like(angles[:1]),angles[:-1]])).any(axis=(1,2))
            x = float(r["fingers_action_pre5"])
            rows.append(dict(recording=rec, scene=key[1],asset=s["object"], continuous=int(n.min()>0),
                start=n[0],peak=n.max(),pre100_action=x,first5_ms=int(np.argmax(n>=5)*20) if n.max()>=5 else "",
                thumb_first=int(pads[0,1:5].any()),thumb_any=int(pads[:,1:5].any()),
                opp120=flags.sum(),opp120_thumb=(angles&thu).any(axis=(1,2)).sum(),
                opp120_other=(angles&~thu).any(axis=(1,2)).sum(),same120=same.sum(),
                first120_ms=int(20*np.argmax(flags)) if flags.any() else "",
                hold=float(r["hold_reward"]),bonus_equivalent_one_pad=round(float(.06*score.sum()),6)))
assert len(rows)==187
with (here / "contact_pairs.csv").open("w") as f:
    w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

