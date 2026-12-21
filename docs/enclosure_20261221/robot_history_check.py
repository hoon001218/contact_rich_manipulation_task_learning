"""Offline 101D vs 202D robot-state comparison on the same 187 archived scenes.
The held-out target is the next wrist-relative fingertip displacement. No policy training.
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "easy_spawn_20261221"))
from tip_history import DIGITS, ROOT, TIP, act, pad_offsets, predict, read, rot


def samples():
    subset = read(OUT.parent / 'training_comparison_20261218/grasp_avoidance.csv')
    stages = read(ROOT / 'evaluation_discussion/stage_scene_comparisons.csv')
    for rec in sorted({key[0] for key in subset}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta['iteration'] == 88700 and meta['step_dt_s'] == .02
        info = meta['telemetry']
        offsets = pad_offsets(tuple(info['tactile_pad_names']))[TIP]
        names = info['robot_joint_names']
        joints = list(range(6)) + [names.index(f'right_{d}_{j}_joint')
                                   for d,j in zip(['thumb', *DIGITS], [1,2,1,1,1,1])]
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            origin = int(f['scene_generation'][0])
            for key, row in subset.items():
                if key[0] != rec:
                    continue
                base = (int(key[1]) - origin) * meta['steps_per_scene']
                touch = base + round(float(stages[key]['first_contact_s']) / .02) - 1
                sl = slice(touch-6, touch+10)
                assert (f['scene_generation'][sl] == int(key[1])).all()
                assert (f['episode_index'][sl] == f['episode_index'][touch]).all()
                assert f['tactile_blocker_valid'][sl].all() and f['tactile_valid'][sl].all()
                contact = f['tactile_blocker_contact'][sl].astype(bool)
                assert not contact[:6].any() and contact[6].any()
                tips = f['tactile_pad_pose_w'][sl][:, TIP].astype(float)
                axes = np.stack([rot(tips[:, i]) for i in range(5)], axis=1)
                tip_w = tips[:,:,:3] + act(axes, offsets)
                root = f['robot_root_pose_w'][sl].astype(float)
                inv = rot(root).transpose(0,2,1)[:, None]
                xyz = act(inv, tip_w - root[:,None,:3])
                q = Rotation.from_matrix((inv @ axes).reshape(-1,3,3)).as_quat().reshape(16,5,4)
                q[q[:,:,3] < 0] *= -1
                ee = f['eef_pose_w'][sl].astype(float)
                wrist = act(rot(ee).transpose(0,2,1)[:,None], tip_w - ee[:,None,:3])
                state = np.column_stack([f['robot_joint_position'][sl][:,joints],
                        f['robot_joint_velocity'][sl][:,joints], f['eef_pose_b'][sl],
                        f['ft_compensated_observation_sensor'][sl], f['tactile_contact'][sl],
                        f['accepted_action'][sl], np.concatenate((xyz,q),axis=2).reshape(16,35)])
                assert state.shape == (16,101) and np.isfinite(state).all()
                yield int(row['seed']), state, np.diff(wrist,axis=0)[1:]*1000, contact[1:-1][:,TIP]


def main():
    data = list(samples())
    assert len(data) == 187
    seeds = np.repeat([r[0] for r in data],14)
    phase = np.tile(np.arange(-5,9),len(data))
    state = np.stack([r[1] for r in data])
    now, old = [part.reshape(-1,101) for part in (state[:,1:-1], state[:,:-2])]
    y = np.concatenate([r[2] for r in data])
    hits = np.concatenate([r[3] for r in data])
    rows = []
    per_seed = []
    for variant, x in [('one',now),('one_plus_prev_tactile_ft',np.c_[now,old[:,31:54]]),
                       ('one_plus_prev_without_tips',np.c_[now,old[:,:66]]),('two',np.c_[now,old])]:
        for strength in (1., .01, 10.):
            pred = predict(x, y.reshape(len(x),-1), seeds, 'by_seed', strength)
            err = np.linalg.norm(pred.reshape(y.shape)-y,axis=2)
            if strength == 1. and variant in ('one', 'two'):
                for seed in np.unique(seeds):
                    select = (seeds == seed) & (phase >= 0)
                    values = err[select][hits[select]]
                    per_seed.append(dict(variant=variant, seed=seed, scenes=int(select.sum()//9),
                                         contact_tip_steps=len(values), contact_mean_error_mm=values.mean()))
            for label, mask in [('before',phase<0), ('first_0_160ms',phase>=0)]:
                row = dict(variant=variant, dimensions=x.shape[1], ridge=strength, phase=label,
                           scenes=len(data), seeds=len(np.unique(seeds)), tip_steps=int(mask.sum()*5),
                           mean_error_mm=err[mask].mean(), contact_tip_steps=hits[mask].sum(),
                           contact_mean_error_mm=err[mask][hits[mask]].mean() if hits[mask].any() else '')
                rows.append(row)
                print(variant,strength,label,row['mean_error_mm'],row['contact_mean_error_mm'])
    for name, table in [('robot_history_check', rows), ('robot_history_seeds', per_seed)]:
        with (OUT / (name + '.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)


if __name__ == '__main__':
    main()
