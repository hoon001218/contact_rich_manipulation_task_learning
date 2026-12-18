"""Retrospective geometry test for model_88700. No simulator or policy inference.

Use only the first frame's full OBBs to calculate distances. This is an
optimistic proxy for geometry from partial vision, not policy observation.
Pad origins are points. Linear extrapolation uses 0, 40, 80 and 120 ms,
not true future hand kinematics. Future motion is used only for scoring.
"""
import csv
import json

import h5py
import numpy as np

from grasp_costs import HERE, ROOT, read


def distances(pad, box):
    center = box.mean(axis=1)
    edges = box[:, [4, 2, 1]] - box[:, 0:1]
    lengths = np.linalg.norm(edges, axis=-1)
    axes = edges / lengths[..., None]
    assert np.allclose(axes @ axes.transpose(0, 2, 1), np.eye(3), atol=1e-4)
    pts = pad[:, :, None, :] - center[None, None, :, :]
    local = np.einsum('tpij,ikj->tpik', pts, axes)
    return np.linalg.norm(np.maximum(abs(local)-0.5*lengths, 0), axis=-1)*1000.


def collect():
    a = read(HERE / 'grasp_avoidance.csv')
    stages = read(ROOT / 'evaluation_discussion/stage_scene_comparisons.csv')
    for rec in sorted({k[0] for k in a}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta['step_dt_s'] == .02 and meta['iteration'] == 88700
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            scene0 = int(f['scene_generation'][0])
            for key, p in a.items():
                if key[0] != rec:
                    continue
                first = (int(key[1])-scene0)*meta['steps_per_scene']
                i = first+round(float(stages[key]['first_contact_s'])/.02)-1
                start = i-int(p['pre_samples'])
                sl = slice(start, i+10)
                ids = np.flatnonzero(f['object_active'][start])
                b = np.flatnonzero(f['object_blocker'][start, ids]).item()
                t = np.flatnonzero(f['object_target'][start, ids]).item()
                ng = np.array([j for j in range(len(ids)) if j not in (b, t)])
                corners = f['object_obb_corners_w'][start, ids].astype(float)
                init = f['object_initial_obb_center_w'][start, ids, :2].astype(float) + f['env_origin_w'][start, :2]
                xy = f['object_obb_center_w'][sl][:, ids, :2].astype(float)
                d = np.linalg.norm(xy-init, axis=2)*1000.
                positions = f['tactile_pad_pose_w'][start:i, :, :3].astype(float)
                gap = distances(positions, corners)
                dn = d[:, ng]
                assert np.isclose(dn.max(), float(p['early_neighbor_mm']))
                hits = np.argwhere(dn >= 10)
                for dist in (30, 50, 70, 90):
                    inds = np.flatnonzero(gap[:, :, b].min(axis=1) <= dist)
                    if not len(inds):
                        continue
                    j = inds[0]
                    if j < 3 or dn[:j+1].max() >= 2:
                        continue
                    v = (positions[j]-positions[j-3])/3
                    sweep = positions[j][None]+v[None]*np.arange(0, 7, 2)[:, None, None]
                    swept = distances(sweep, corners)[:, :, ng]
                    result = dict(recording=rec, scene=key[1], landmark_mm=dist,
                                  ms_to_blocker=(i-start-j)*20, neighbor_peak_mm=dn.max(),
                                  ms_to_10=(hits[0, 0]-j)*20 if len(hits) else '',
                                  neighbors_over_10=int((dn.max(axis=0) >= 10).sum()))
                    scores = dict(center=np.linalg.norm(init[ng]-init[b], axis=1)*1000,
                                  current=swept[0].min(axis=0), projected=swept.min(axis=(0, 1)))
                    for method, values in scores.items():
                        # Resolve ties by stable object slot order.
                        k = values.argmin()
                        result[method+'_ties'] = int((values == values[k]).sum())
                        result[method+'_slot'] = ids[ng[k]]
                        result[method+'_gap_mm'] = values[k]
                        result[method+'_peak_mm'] = dn[:, k].max()
                        result[method+'_first10'] = int(dn[hits[0, 0], k] >= 10) if len(hits) else ''
                    yield result


if __name__ == '__main__':
    data = list(collect())
    with (HERE / 'grasp_approach.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for dist in (30, 50, 70, 90):
        part = [r for r in data if r['landmark_mm'] == dist]
        moved = [r for r in part if r['neighbors_over_10']]
        print(dist, len(part), len(moved), np.median([r['ms_to_blocker'] for r in part]),
              np.median([r['ms_to_10'] for r in moved]))
        for method in ('center', 'current', 'projected'):
            print(method, sum(r[method+'_peak_mm'] >= 10 for r in moved),
                  sum(r[method+'_first10'] for r in moved), sum(r[method+'_ties'] > 1 for r in moved))
