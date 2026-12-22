"""Compare thumb preparation scores at -100 ms with only virtual changes to the thumb.
No dynamics, collision or path feasibility is inferred. No training code is imported.
"""
import csv
import json
from itertools import groupby

import h5py
import numpy as np

from thumb_sweep import move, thumb_spec, rotate, pad_offsets
from wrap_gate import ROOT, OUT, write


def scores(p, normal, center, inv, half):
    local = rotate(inv, p - center)
    gap = np.linalg.norm(np.maximum(abs(local) - half, 0), axis=-1)
    d = p[:, None, 5:] - p[:, 1:5, None]
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.e-8)
    a = (d * normal[:, 1:5, None]).sum(-1)
    b = -(d * normal[:, None, 5:]).sum(-1)
    face = np.minimum(a, b).clip(0, 1)
    access = np.exp(-10 * (gap[:, 1:5, None] + gap[:, None, 5:]))
    # The approach multiplier only sees non-thumb fingers, so bending
    # the thumb cannot score via a smaller thumb-to-OBB gap alone.
    approach = np.exp(-10 * gap[:, 5:]).mean(1)
    return {'face':face.max((1,2)), 'prepare': (face * access).max((1,2)),
            'approach_face': approach * face.max((1,2)),
            'thumb_distance': np.exp(-10*gap[:, 1:5]).mean(1),
            'inside':(np.abs(local[:, 1:5]) < half).all(2).any(1).astype(int)}


def process():
    axes, limits, bend = thumb_spec()
    with (ROOT / 'evaluation_discussion/displacement_phase_scenes.csv').open() as file:
        wins = list(csv.DictReader(file))
    for rec, group in groupby(sorted(wins, key=lambda r: (r['recording'],int(r['scene']))),
                              key=lambda r: r['recording']):
        meta = json.loads((ROOT/rec/'metadata.json').read_text())
        info = meta['telemetry']
        rows = list(group)
        links = [f'right_thumb_{j}' for j in range(1,5)]
        bi = [info['robot_body_names'].index(name) for name in links]
        ji = [info['robot_joint_names'].index(name+'_joint') for name in links]
        with h5py.File(ROOT / rec / 'telemetry.h5') as f:
            gen = int(f['scene_generation'][0])
            assert meta['step_dt_s'] == .02 and min(int(r['contact_step']) for r in rows)>=5
            t = np.array([(int(r['scene'])-gen)*meta['steps_per_scene']+int(r['episode_start_frame'])
                          +int(r['contact_step'])-5 for r in rows])
            assert not f['tactile_blocker_contact'][t].any() and f['tactile_blocker_contact'][t+5].any(1).all()
            batch = np.arange(len(t))
            b = f['object_blocker'][t].argmax(1)
            center = f['object_obb_center_w'][t][batch, b].astype(float)[:,None]
            inv = f['object_obb_rotation_w'][t][batch, b].astype(float)[:,None] * [1.,-1.,-1.,-1.]
            corners = f['object_obb_corners_w'][t][batch,b].astype(float)
            half = abs(rotate(inv,corners-center)).max(1,keepdims=True)
            pose = f['tactile_pad_pose_w'][t].astype(float)
            p = pose[:,:,:3] + rotate(pose[:,:,3:],pad_offsets(tuple(info['tactile_pad_names'])))
            n = rotate(pose[:,:,3:],np.array([0.,0.,1.]))
            link = f['robot_body_pose_w'][t][:,bi].astype(float)
            q = f['robot_joint_position'][t][:,ji].astype(float)
            values = {}
            for label, target in [('open',0.),('middle',limits[0,1]/2),('turned',limits[0,1]),
                                  ('flex_030',limits[0,1]),('flex_060',limits[0,1])]:
                delta = -q.copy()
                delta[:,0] += target
                if label.startswith('flex_'):
                    delta += bend[None,:] * (-3.0 if label == 'flex_030' else -6.0)
                points, normals = move(p,n,link,axes,delta)
                for key, val in scores(points,normals,center,inv,half).items():
                    values[label+'_'+key] = val
            for i,r in enumerate(rows):
                yield dict(recording=rec,scene=r['scene'],asset=info['object_names'][b[i]].split('_copy_')[0],
                           **{key:val[i] for key,val in values.items()})


if __name__=='__main__':
    scenes = list(process())
    write("thumb_preparation_scenes.csv", scenes)
    for label in ('flex_030','flex_060'):
        for score in ('face','prepare','approach_face','inside','thumb_distance'):
            diff = np.asarray([r[label+'_'+score] - r['turned_'+score] for r in scenes])
            print(label,score,'increase',sum(diff>1.e-6),'median gap',np.median(diff))
    for score in ['thumb_distance','face','prepare','approach_face','inside']:
        values = np.array([[row[x+'_'+score] for x in ('open','middle','turned')] for row in scenes])
        print(score,'median',np.median(values,axis=0),'mean',np.mean(values,axis=0),
              'turned > open',np.sum(values[:,2] > values[:,0]+1.e-6),
              'middle > open',np.sum(values[:,1] > values[:,0]+1.e-6))
