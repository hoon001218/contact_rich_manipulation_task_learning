"""Approach at fixed pad-to-OBB gaps, first touch, and early contact.

Offline kinematic comparison for the archived model_88700 records. The logged
alignment and distance scores are authoritative. STL pad points approximate
the points on the collision meshes used to score the simulation.
"""
import json

import h5py
import numpy as np

from preshape_replay import FINGERS, HERE, OLDER, PAD, ROOT, flex, read, rotate, write

MESH = HERE.parents[1] / 'assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF/RH56E2_R_2025_9_11/meshes'
GAPS = (80, 50, 30, 20, 10, 5)
TIMES = (-200, -100, -60, -40, -20, 0, 60, 100, 180)


def offset(name):
    # Same exposed-side centroid selection as _tactile_pad_geometry_binding.
    mesh = MESH / (name + '.STL')
    dtype = [('normal', '<3f4'), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')]
    faces = np.fromfile(mesh, dtype=dtype, offset=84)['vertices'].astype(float)
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    area = np.linalg.norm(cross, axis=1)
    front = cross[:, 2] > 0.5 * area
    points = faces[front].mean(1)
    center = np.average(points, weights=area[front], axis=0)
    return points[np.linalg.norm(points - center, axis=1).argmin()]


def metrics(x, n, c, q, h):
    rel = c - x
    gap = np.linalg.norm(np.maximum(np.abs(rotate(q, rel)) - h, 0), axis=-1)
    u = rel[:, PAD] / np.maximum(1e-10, np.linalg.norm(rel[:, PAD], axis=-1, keepdims=True))
    dot = np.sum(u * n[:, PAD], axis=-1).clip(-1, 1)
    a = np.exp(-np.log(2) / (1 - np.cos(np.pi / 4)) * (1 - dot))
    return a, gap * 1000, np.exp(-10*gap).mean(1)


def collect():
    stages = read(ROOT / 'evaluation_discussion/stage_scene_comparisons.csv')
    prev = read(OLDER / 'archived_alignment_contact.csv')
    pairs = read(HERE / 'contact_pairs.csv')
    names = [f'right_{finger}_{link}' for finger in FINGERS for link in (1, 2)]
    for rec in sorted({k[0] for k in pairs}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta['iteration'] == 88700 and meta['step_dt_s'] == .02
        info = meta['telemetry']
        offsets = np.stack([offset(name) for name in info['tactile_pad_names']])
        bi = [info['robot_body_names'].index(k) for k in names]
        ji = [info['robot_joint_names'].index(k + '_joint') for k in names]
        di, ai = [info['reward_term_names'].index(k) for k in ('blocker_distance', 'blocker_normal_alignment')]
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            gen = int(f['scene_generation'][0])
            for key, r in pairs.items():
                if key[0] != rec:
                    continue
                first = (int(key[1]) - gen) * meta['steps_per_scene']
                onset = first + round(float(stages[key]['first_contact_s']) / .02) - 1
                t = int(prev[key]['pre_steps'])
                sl = slice(onset - t, onset + 10)
                assert sl.start >= first and (f['episode_index'][sl] == f['episode_index'][onset]).all()
                count = f['tactile_blocker_contact'][sl].sum(1)
                assert not count[:t].any() and count[t] and max(count) == int(r['peak'])
                bid, = np.flatnonzero(f['object_blocker'][onset])
                assert f['object_obb_valid'][sl, bid].all()
                pos = f['tactile_pad_pose_w'][sl].astype(float)
                x = pos[:, :, :3] + rotate(pos[:, :, 3:], offsets)
                n = rotate(pos[:, :, 3:], np.array([0., 0., 1.]))
                c = f['object_obb_center_w'][sl, bid].astype(float)[:, None]
                q = f['object_obb_rotation_w'][sl, bid].astype(float)[:, None] * [1., -1., -1., -1.]
                h = np.abs(rotate(q, f['object_obb_corners_w'][sl, bid].astype(float) - c)).max(1, keepdims=True)
                rewards = f['reward_contributions'][sl].astype(float)
                D, A = rewards[:, di] / .1, rewards[:, ai] / .02
                assert np.isclose(A[t], float(prev[key]['align_touch']))
                j = f['robot_joint_position'][sl].astype(float)[:, ji].reshape(-1, 4, 2)
                frames = f['robot_body_pose_w'][sl].astype(float)[:, bi].reshape(-1, 4, 2, 7)
                opened = np.minimum(.1, np.minimum(j[:, :, 0], j[:, :, 1]/1.0843)).clip(min=0)
                a, gap, d = metrics(x, n, c, q, h)
                y, m = flex(x, n, frames, -opened[..., None] * [1, 1.0843])
                alt, _, d_alt = metrics(y, m, c, q, h)
                idx = {f't{ms}': t + ms // 20 for ms in TIMES}
                for mm in GAPS:
                    ix = np.flatnonzero(gap[:t].min(1) <= mm)
                    if ix.size:
                        idx[f'gap{mm}'] = ix[0]
                if max(count) >= 5:
                    idx['first5'] = np.flatnonzero(count >= 5)[0]
                for label, i in idx.items():
                    yield dict(recording=rec, scene=key[1], asset=r['asset'], peak=int(r['peak']),
                               point=label, ms=(i-t)*20, contacts=count[i], pad_min_mm=gap[i].min(),
                               palm_mm=gap[i,0], pad_mean_mm=gap[i].mean(), D=D[i], A=A[i],
                               palm_A=a[i,0], thumb_A=a[i,1:4].mean(), other_A=a[i,4:].mean(),
                               four_joint_rad=j[i,:,0].mean(), err_A=abs(A[i]-a[i].mean()), err_D=abs(D[i]-d[i]),
                               full_change=opened[i].min()>=.1-1.e-7,
                               change_A=(alt[i]-a[i]).mean(), change_5D=5*(d_alt[i]-d[i]))


def summarize(rows):
    for lo, hi in ((1, 2), (3, 4), (5, 17)):
        cases = [r for r in rows if lo <= r['peak'] <= hi]
        touch = {(r['recording'], r['scene']): r['A'] for r in cases if r['point']=='t0'}
        for point in [f'gap{mm}' for mm in GAPS] + [f't{ms}' for ms in TIMES] + ['first5']:
            group = [r for r in cases if r['point']==point]
            if not group:
                continue
            valid = [r for r in group if r['full_change']]
            out = dict(peak=f'{lo}-{hi}', point=point, n=len(group))
            for field in ['ms','contacts','pad_min_mm','palm_mm','pad_mean_mm','D','A',
                          'palm_A','thumb_A','other_A','four_joint_rad','err_A','err_D']:
                out[field] = np.mean([r[field] for r in group])
            out['n_open'] = len(valid)
            out['A_below_touch'] = sum(r['A'] < touch[r['recording'], r['scene']] for r in group)
            out['A_above_touch'] = sum(r['A'] > touch[r['recording'], r['scene']] for r in group)
            out['open_increases_A'] = sum(r['change_A']>0 for r in valid)
            out['open_increases_5D_A'] = sum(r['change_A']+r['change_5D']>0 for r in valid)
            for field in ['change_A','change_5D']:
                out[field] = np.mean([r[field] for r in valid]) if valid else ''
            yield out


if __name__ == '__main__':
    rows = list(collect())
    summary = list(summarize(rows))
    write('alignment_near.csv', summary)
    for row in summary:
        if row['peak']=='5-17':
            print(*[round(float(v), 4) if isinstance(v, float) else v for v in row.values()])
    for g in ('A','D'):
        print(g, 'MAE', np.mean([r['err_'+g] for r in rows]))
