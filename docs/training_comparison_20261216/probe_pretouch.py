"""Offline diagnostic on archived first contacts. No training code or GPU imports."""
from pathlib import Path
import csv
import json
import math
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview"
PAD = [0,1,2,3,5,6,8,9,11,12,14,15]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rotate(q, v):
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def score(f, sl, blocker):
    # Historical recordings retain body origins, not mesh-surface centroids.
    pose = f['tactile_pad_pose_w'][sl].astype(float)
    center = f['object_obb_center_w'][sl, blocker].astype(float)[:,None]
    rot = f['object_obb_rotation_w'][sl, blocker].astype(float)[:,None]
    corner = f['object_obb_corners_w'][sl, blocker].astype(float)
    inv = rot * [1.,-1.,-1.,-1.]
    extent = np.abs(rotate(inv, corner-center)).max(axis=1,keepdims=True)
    rel = center - pose[..., :3]
    dist = np.linalg.norm(np.maximum(np.abs(rotate(inv, rel)) - extent,0.),axis=-1)
    proximity = np.exp(-10*dist)
    normal = rotate(pose[:,PAD,3:], [0.,0.,1.])
    toward = rel[:,PAD] / np.maximum(1e-8,np.linalg.norm(rel[:,PAD],axis=-1,keepdims=True))
    alignment = np.exp(-math.log(2)/(1-math.cos(math.pi/4)) * (1-(normal*toward).sum(-1).clip(-1,1)))
    w = proximity[:,PAD]*alignment
    # Near and facing the blocker from multiple directions. No force input.
    spread = w.mean(1) - np.linalg.norm((w[...,None]*toward).mean(1),axis=-1)
    return dict(D_proxy=proximity.mean(1), A_proxy=alignment.mean(1), spread=spread)


def collect():
    meta_rows = rows(ARCHIVE/'evaluation_discussion/stage_scene_comparisons.csv')
    original = {(r['recording'],r['scene']):r for r in rows(HERE/'archived_alignment_contact.csv')}
    extra = {(r['recording'],r['scene']):r for r in rows(HERE/'archived_first_contact_200ms.csv')}
    out = []
    for rec in sorted(set(k[0] for k in original)):
        meta = json.loads((ARCHIVE/rec/'metadata.json').read_text())
        assert meta['step_dt_s']==.02
        with h5py.File(ARCHIVE/rec/'telemetry.h5','r') as f:
            for s in meta_rows:
                key = (s['recording'],s['scene'])
                if s['recording']!=rec or key not in original:
                    continue
                a = original[key]
                onset = (int(s['scene'])-int(f['scene_generation'][0]))*meta['steps_per_scene']+round(float(s['first_contact_s'])/.02)-1
                assert onset>=10
                sl = slice(onset-10,onset+10)
                ep = f['episode_index'][sl]
                assert (ep==ep[0]).all() and len(ep)==20
                pads = f['tactile_blocker_contact'][sl]
                assert not pads[:10].any() and pads[10].any() and pads.sum(axis=1).max()==int(a['peak_pads'])
                bid, = np.flatnonzero(f['object_blocker'][onset])
                assert f['object_obb_valid'][sl,bid].all()
                scores = score(f,sl,bid)
                terms = meta["telemetry"]["reward_term_names"]
                rewards = f['reward_contributions'][sl].astype(float)
                scores['D'] = rewards[:,terms.index('blocker_distance')]/.10
                scores['A'] = rewards[:,terms.index('blocker_normal_alignment')]/.02
                np.testing.assert_allclose(scores['D'][5:10].mean(),float(a['distance_pre100_avg']),atol=1e-5)
                np.testing.assert_allclose(scores['A'][5:10].mean(),float(a['align_pre100_avg']),atol=1e-5)
                row=dict(recording=rec,scene=s['scene'],asset=s['object'],near=s['near_side'],
                         peak=int(a['peak_pads']),continuous=int(a['all_10_samples_contact']),
                         opposed=int(extra[key]['frames_angle120'])>0)
                for name,v in scores.items():
                    assert np.isfinite(v).all()
                    row[name+'_pre']=v[5:10].mean()
                    row[name+'_post']=v[10:].mean()
                    row[name+'_early']=v[:5].mean()
                    for mark in (55,65,75):
                        # First upward crossing measured within the final 200 ms.
                        x = scores['D'][:10] - mark/100
                        idx = np.flatnonzero((x[:-1]<0) & (x[1:]>=0))
                        val=None
                        if idx.size:
                            j=idx[0]
                            val=v[j]-x[j]*(v[j+1]-v[j])/(x[j+1]-x[j])
                        row[name+f'_D{mark}']=val
                out.append(row)
    assert len(out)==len(original)
    return out


if __name__=="__main__":
    samples=collect()
    with (HERE/'pretouch.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
