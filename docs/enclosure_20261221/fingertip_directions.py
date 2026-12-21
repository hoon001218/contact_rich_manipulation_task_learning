"""All QC frames with two or more fingertips and no other pad on the Blocker.

Only actual normal reactions are available, not achievable wrenches or friction.
No centre inclusion, inner pad, movement, hold or success criterion.
"""
import json
from itertools import groupby

import h5py
import numpy as np

from compare import overlap, pad_offsets, rotate
from single_wrap import ROOT, SECOND, REVIEW, TIP, read, write


def spread(xy, cutoff):
    forces = xy[np.linalg.norm(xy, axis=1) >= cutoff]
    if len(forces) < 2:
        return ''
    directions = forces / np.linalg.norm(forces, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((directions @ directions.T).min(), -1., 1.)))


def scan(root, report):
    scenes = read(report / 'evaluation_discussion/stage_scene_comparisons.csv')
    for recording, keys in groupby(sorted(scenes), key=lambda k: k[0]):
        source = root / recording
        meta = json.loads((source / 'metadata.json').read_text())
        info = meta['telemetry']
        names = info['tactile_pad_names']
        assert [i for i, n in enumerate(names) if n.endswith('_4' if 'thumb' in n else '_3')] == TIP
        assert (meta['step_dt_s'], meta['steps_per_scene'], info['tactile_threshold_N']) == (.02, 400, .01)
        with h5py.File(source / 'telemetry.h5') as f:
            base = int(f['scene_generation'][0])
            for key in keys:
                scene = int(key[1])
                start = (scene - base) * 400
                sl = slice(start, start + 400)
                assert (f['scene_generation'][sl] == scene).all()
                assert (f['scene_frame_index'][sl] == np.arange(400)).all()
                b, = np.flatnonzero(f['object_blocker'][start])
                assert f['object_blocker'][sl, b].all() and f['object_obb_valid'][sl, b].all()
                assert f['tactile_blocker_valid'][sl].all()
                pads = f['tactile_blocker_contact'][sl].astype(bool)
                n = pads.sum(1)
                keep = np.flatnonzero((n >= 2) & (pads[:, TIP].sum(1) == n))
                if not len(keep):
                    continue
                force = f['tactile_blocker_force_w'][sl].astype(float)
                assert np.isfinite(force).all()
                assert (f['tactile_blocker_collection_index'][sl][pads] == b).all()
                episode = f['episode_index'][sl]
                pose = f['tactile_pad_pose_w'][sl][keep].astype(float)
                points = pose[:, :, :3] + rotate(pose[:, :, 3:], pad_offsets(tuple(names)))
                center = f['object_obb_center_w'][sl, b, :][keep].astype(float)[:, None]
                inv = f['object_obb_rotation_w'][sl, b, :][keep].astype(float)[:, None] * [1., -1., -1., -1.]
                corners = f['object_obb_corners_w'][sl, b][keep].astype(float)
                half = 1000 * abs(rotate(inv, corners - center)).max(1)
                local = 1000 * rotate(inv, points - center)
                for i, t in enumerate(keep):
                    hull, intersection = overlap(local[i], half[i])
                    xy = force[t, :, :2][pads[t]]
                    row = dict(model=meta['iteration'], recording=recording, seed=scenes[key]['seed'],
                               scene=scene, asset=scenes[key]['object'], episode=episode[t], frame=t,
                               n=n[t], enclosure=intersection / hull,
                               angle_001=spread(xy, .01), angle_010=spread(xy, .1), angle_050=spread(xy, .5))
                    for j in TIP:
                        digit = names[j].split('_')[1]
                        row[digit+'_xy_N'] = np.linalg.norm(force[t, j, :2])
                    yield row


if __name__ == '__main__':
    frames = [*scan(ROOT, ROOT), *scan(SECOND, REVIEW)]
    write('fingertip_directions.csv', frames)
    def scenes(rows):
        return len({(r['recording'], r['scene']) for r in rows})

    summary = []
    for model in (88700, 86650, 'both'):
        for label, low, high in (('[0.20,0.50)', .2, .5), ('[0.50,1]', .5, np.inf)):
            selected = [r for r in frames if (model == 'both' or r['model'] == model)
                        and low <= r['enclosure'] < high]
            for col, cutoff in (('angle_001', .01), ('angle_010', .1), ('angle_050', .5)):
                valid = [r for r in selected if r[col] != '']
                opposed = [r for r in valid if r[col] >= 120]
                summary.append(dict(model=model, enclosure=label, xy_threshold_N=cutoff,
                                    frames=len(selected), scenes=scenes(selected), measurable=len(valid),
                                    under_60=sum(r[col] < 60 for r in valid), at_least_120=len(opposed),
                                    scenes_at_least_120=scenes(opposed)))
    write('fingertip_directions_summary.csv', summary)
