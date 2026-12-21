"""Counterfactual thumb extension using archived model_88700 contact poses.

CPU only. Keep the wrist, thumb joint 1, fingers, and scene fixed. Change
thumb joints 2–4 by URDF-linked increments, preserving any measured offset
from the ideal mimic chain. Only pad reference points are checked against
active object OBBs at the endpoints. No mesh, self-collision, shelf, path or
dynamics checks. The combined scores use a hypothetical unit enclosure
weight and omit dt and all terms other than distance and alignment.
"""
import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict

import h5py
import numpy as np

from compare import OUT, overlap, pad_offsets, rotate
from wrap_enclosure import ROOT
from assess_wrap import read
from alignment_near import PAD

THUMB = slice(1, 5)
LABELS = ('hand_cm3', 'intersection_cm3', 'A', 'B', 'alignment', 'distance',
          'base', 'base_plus_A', 'base_plus_B', 'nearest_thumb_mm')


def thumb_spec():
    path = (OUT.parents[1] / 'assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF'
            / 'RH56E2_R_2025_9_11/urdf/RH56E2_R_2025_9_11.urdf')
    robot = ET.parse(path)
    joints = [robot.find(f"joint[@name='right_thumb_{i}_joint']") for i in range(1, 5)]
    axes = np.array([np.fromstring(j.find('axis').get('xyz'), sep=' ') for j in joints])
    limits = np.array([[float(j.find('limit').get(k)) for k in ['lower', 'upper']] for j in joints])
    change = [0., -.1]
    for i in (2, 3):
        mimic = joints[i].find('mimic')
        assert mimic.get('joint') == joints[i-1].get('name')
        change.append(change[-1]*float(mimic.get('multiplier')))
    for pad, parent in enumerate((2, 3, 4, 4), 1):
        mount = robot.find(f"joint[@name='right_thumb_force_sensor_{pad}_joint']")
        assert mount.find('parent').get('link') == f'right_thumb_{parent}'
    return axes/np.linalg.norm(axes, axis=1, keepdims=True), limits, np.array(change)


def move(points, normals, links, axes, delta):
    x, n = points.copy(), normals.copy()
    for i in (3, 2, 1, 0):
        axis = rotate(links[:, i, 3:], axes[i])
        angle = delta[:, i:i+1]/2
        dq = np.concatenate((np.cos(angle), np.sin(angle)*axis), axis=1)
        ids = slice(max(i, 1), 5)
        origin = links[:, i:i+1, :3]
        x[:, ids] = origin + rotate(dq[:, None], x[:, ids]-origin)
        n[:, ids] = rotate(dq[:, None], n[:, ids])
    return x, n


def scores(points, normals, inv, center, half, ref):
    d = center-points
    u = d[:, PAD]/np.linalg.norm(d[:, PAD], axis=2, keepdims=True)
    v = normals[:, PAD]/np.linalg.norm(normals[:, PAD], axis=2, keepdims=True)
    cosine = np.sum(u*v, axis=-1).clip(-1, 1)
    alignment = np.exp(-np.log(2)/(1-np.cos(np.pi/4))*(1-cosine)).mean(1)
    local = rotate(inv, -d)
    gap = np.linalg.norm((np.abs(local)-half).clip(0, None), axis=-1)
    distance = np.exp(-10*gap).mean(1)
    hand, shared = np.array([overlap(a*1000, b[0]*1000) for a, b in zip(local, half)]).T
    A = shared/hand
    B = (shared/np.minimum(ref, 8*np.prod(half[:, 0], axis=1)*1e6)).clip(max=1.)
    base = 5*distance + alignment
    return np.column_stack([hand, shared, A, B, alignment, distance, base, base+A, base+B,
                            gap[:, THUMB].min(1)*1000]), gap[:, THUMB]*1000


def clearance(points, inv, center, half, active):
    local = rotate(inv[:, :, None], points[:, None, THUMB]-center[:, :, None])
    gap = np.linalg.norm((np.abs(local)-half[:, :, None]).clip(0, None), axis=-1)
    return np.where(active[:, :, None], gap, np.inf).min(axis=(1, 2))*1000


def collect():
    axes, limits, delta = thumb_spec()
    print('Thumb increments (rad)', delta)
    wins = read(ROOT/'evaluation_discussion/displacement_phase_scenes.csv')
    with (OUT/'contact.csv').open() as f:
        contacts = list(csv.DictReader(f))
    assert len(contacts) == 3848
    ref = np.quantile([float(r['hand_cm3']) for r in contacts], .95)
    by_rec = defaultdict(list)
    for row in contacts:
        by_rec[row['recording']].append(row)
    errors, results = [], []
    for rec, rows in by_rec.items():
        meta = json.loads((ROOT/rec/'metadata.json').read_text())
        info = meta['telemetry']
        names = [f'right_thumb_{i}' for i in (1, 2, 3, 4)]
        bi = [info['robot_body_names'].index(name) for name in names]
        ji = [info['robot_joint_names'].index(name+'_joint') for name in names]
        palm = info['robot_body_names'].index('right_plam_force_sensor')
        with h5py.File(ROOT/rec/'telemetry.h5', 'r') as f:
            gen = int(f['scene_generation'][0])
            t = np.array([(int(r['scene'])-gen)*meta['steps_per_scene']
                          + int(wins[rec,r['scene']]['episode_start_frame'])+int(r['step']) for r in rows])
            b = f['object_blocker'][t].argmax(1)
            contact = f['tactile_blocker_contact'][t]
            assert np.array_equal(contact.sum(1), [int(x['n']) for x in rows])
            free = (~f['tactile_contact'][t][:, THUMB].astype(bool).any(1)
                    & ~contact[:, THUMB].astype(bool).any(1)
                    & f['tactile_valid'][t][:, THUMB].astype(bool).all(1))
            pose = f['tactile_pad_pose_w'][t].astype(float)
            points = pose[:, :, :3]+rotate(pose[:, :, 3:], pad_offsets(tuple(info['tactile_pad_names'])))
            normals = rotate(pose[:, :, 3:], np.array([0., 0., 1.]))
            body = f['robot_body_pose_w'][t].astype(float)
            links = body[:, bi]
            joints = f['robot_joint_position'][t].astype(float)[:, ji]
            # Reconstruct the next recorded thumb pose in palm coordinates.
            origin = body[:, palm:palm+1, :3]
            iq = body[:, palm:palm+1, 3:]*[1., -1., -1., -1.]
            pred, _ = move(points[:-1], normals[:-1], links[:-1], axes, np.diff(joints, axis=0))
            err = rotate(iq[:-1], pred-origin[:-1])-rotate(iq[1:], points[1:]-origin[1:])
            errors.append(np.linalg.norm(err[:, THUMB], axis=-1).max())
            center = f['object_obb_center_w'][t].astype(float)
            inv = f['object_obb_rotation_w'][t].astype(float)*[1., -1., -1., -1.]
            corners = f['object_obb_corners_w'][t].astype(float)
            half = np.abs(rotate(inv[:, :, None], corners-center[:, :, None])).max(2)
            active = f['object_active'][t].astype(bool)
            assert np.all(f['object_obb_valid'][t][active])
            p, n = move(points, normals, links, axes, np.broadcast_to(delta, joints.shape))
            assert np.array_equal(p[:, 5:], points[:, 5:])
            g0 = clearance(points, inv, center, half, active)
            g1 = clearance(p, inv, center, half, active)
            q = joints+delta
            valid = ((q[:, 1:] >= limits[1:, 0]) & (q[:, 1:] <= limits[1:, 1])).all(1)
            ids = np.flatnonzero(free & valid & (g0 > 1.) & (g1 > 1.))
            if not ids.size:
                continue
            geometry = (inv[ids,b[ids],None], center[ids,b[ids],None], half[ids,b[ids],None], ref)
            old, before = scores(points[ids], normals[ids], *geometry)
            new, after = scores(p[ids], n[ids], *geometry)
            for j, i in enumerate(ids):
                r = rows[i]
                assert np.allclose(old[j,2:4], [float(r['hand_fill']), float(r['fixed_fill'])])
                out = {name:r[name] for name in ('recording','scene','seed','asset','step','n','tips_only')}
                out.update(min_active_gap_mm=g0[i], new_min_active_gap_mm=g1[i],
                           all_four_farther_mm1=int(np.min(after[j]-before[j]) > 1.))
                for pad, diff in enumerate(after[j]-before[j], 1):
                    out[f'pad{pad}_delta_mm'] = diff
                for label, x, y in zip(LABELS, old[j], new[j]):
                    out[label] = x
                    out['new_'+label] = y
                    out['delta_'+label] = y-x
                results.append(out)
    print('Max thumb FK error (mm)', max(errors)*1000)
    assert max(errors) < 1e-5
    return results


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['recording'], row['scene']].append([row['delta_'+k] for k in LABELS])
    points = np.array([v for scene in groups.values() for v in scene])
    scenes = np.array([np.mean(v, axis=0) for v in groups.values()])
    print('Samples', len(points), 'scenes', len(scenes))
    print('Change', 'samples up', 'scenes up', 'median scene-mean change')
    for j, name in enumerate(LABELS):
        print(name, (points[:,j]>1e-6).sum(), (scenes[:,j]>1e-6).sum(), np.median(scenes[:,j]))
    base = scenes[:, LABELS.index('base')]
    for term in ('A', 'B'):
        delta = scenes[:, LABELS.index(term)]
        for weight in (.25, .5, 1., 1.5):
            flips = (base < 0) & (base + weight*delta > 0)
            print(term, weight, 'negative to positive:', flips.sum(), '/', (base < 0).sum())


if __name__ == '__main__':
    data = collect()
    with (OUT/'thumb_changes.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    report(data)
    report([r for r in data if r['delta_nearest_thumb_mm']>1e-6])
    report([r for r in data if r['all_four_farther_mm1']])
