"""Compare neighbor displacement and first Blocker contact in the model_88700 archive.

Use the same QC first-touch episodes as contact_pairs.py. Pre excludes the
first tactile sample, early ends at +180 ms (10 samples beginning at 0).
Arrival is defined only when the *same attempt* reached the success criteria.
All displacement measures use XY OBB centers relative to that attempt's reset.
The front-right quadrant is in the shelf convention +X forward and +Y right.
"""
import csv
import json
from collections import defaultdict

import h5py
import numpy as np

from grasp_costs import HERE, ROOT, read


def collect():
    src = ROOT / 'evaluation_discussion'
    stages = read(src / 'stage_scene_comparisons.csv')
    successes = read(src / 'displacement_phase_scenes.csv')
    pairs = read(HERE / 'contact_pairs.csv')
    assert len(pairs) == 187
    peaks = defaultdict(list)
    with (src / 'displacement_phase_objects.csv').open() as file:
        for r in csv.DictReader(file):
            if r['role'] == 'neighbor':
                peaks[r['recording'],r['scene']].append(
                    (float(r['pre_tactile_peak_mm']), float(r['peak_to_arrival_mm'])))
    for rec in sorted({k[0] for k in pairs}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta['step_dt_s'] == .02 and meta['iteration'] == 88700
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            scene0 = int(f['scene_generation'][0])
            for key, p in pairs.items():
                if key[0] != rec:
                    continue
                s = stages[key]
                first = (int(key[1]) - scene0) * meta['steps_per_scene']
                touch = first + round(float(s['first_contact_s'])/.02) - 1
                start = touch - int(f['episode_step'][touch]) + 1
                win = successes.get(key)
                matched = bool(win and win['contact_step'] and
                               int(win['episode_start_frame']) == start-first and
                               int(win['contact_step']) == touch-start)
                stop = first+int(win['arrival_frame'])+1 if matched else touch+10
                sl = slice(start,stop)
                pre, early = touch-start, touch+10-start
                assert first <= start < touch and stop >= touch+10
                assert (f['scene_generation'][sl] == int(key[1])).all()
                assert (f['episode_index'][sl] == f['episode_index'][touch]).all()
                assert f['episode_step'][start] == 1
                n = f['tactile_blocker_contact'][sl].sum(axis=1)
                assert not n[:pre].any() and n[pre] == int(p['start'])
                assert n[pre:early].max() == int(p['peak'])
                active = f['object_active'][start]
                ids = np.flatnonzero(active)
                assert (f['object_active'][sl] == active).all()
                assert f['object_obb_valid'][sl][:,ids].all()
                b = np.flatnonzero(f['object_blocker'][start,ids]).item()
                t = np.flatnonzero(f['object_target'][start,ids]).item()
                neighbors = np.array([j for j in range(len(ids)) if j not in (b,t)])
                assert len(neighbors) == int(s['background_count'])
                init = f['object_initial_obb_center_w'][start,ids,:2].astype(float) + f['env_origin_w'][start,:2]
                xy = f['object_obb_center_w'][sl][:,ids,:2].astype(float)
                d = np.linalg.norm(xy-init,axis=2)*1000.
                assert np.isfinite(d).all()
                dx,dy = (init[neighbors]-init[b]).T*1000.
                radius = np.hypot(dx,dy)
                front_right = (dx>0) & (dy>=0)
                close = front_right & (radius < 150.)
                dist = d[:,neighbors]
                peak = int(p['peak'])
                group = ('multi_opposed' if peak>=5 and int(p['same120'])>0
                         else 'one_two' if peak<=2 else 'other')
                row = dict(recording=rec, scene=key[1], seed=s['seed'], asset=s['object'],
                           near_side=s['near_side'], neighbors=len(neighbors),
                           front_right_150=int(close.any()), min_front_right_mm=radius[front_right].min() if front_right.any() else '',
                           group=group, peak=peak, same120=p['same120'], pre100_action=p['pre100_action'],
                           arrival_same_attempt=int(matched), pre_samples=pre)
                for label,span in [('pre',pre), ('early',early), ('arrival',len(d) if matched else None)]:
                    row[label+'_neighbor_mm'] = dist[:span].max() if span else ''
                    row[label+'_target_mm'] = d[:span,t].max() if span else ''
                    row[label+'_front_right_150_mm'] = dist[:span,close].max() if span and close.any() else ''
                if matched:
                    assert np.allclose(np.max(peaks[key],axis=0), [row['pre_neighbor_mm'],row['arrival_neighbor_mm']])
                # Follow the first object crossing 10 mm, not any object that may have moved earlier.
                times, which = np.where(dist>=10)
                row['first10_ms'] = (times[0]-pre)*20 if len(times) else ''
                row['first10_object_first2_ms'] = (np.flatnonzero(dist[:,which[0]]>=2)[0]-pre)*20 if len(times) else ''
                yield row


def report(rows):
    for subset in ('eligible','arrival'):
        for group in ('multi_opposed','one_two','other'):
            for local in (None,1,0):
                part = [r for r in rows if (subset=='eligible' or r['arrival_same_attempt']) and
                        r['group']==group and (local is None or r['front_right_150']==local)]
                periods = ['pre', 'early']
                for limit in (5,10,20,50):
                    result = dict(subset=subset, group=group, front_right_150='all' if local is None else local,
                                  limit_mm=limit, n=len(part))
                    for period in periods:
                        result[period+'_below'] = sum(r[period+'_neighbor_mm'] < limit for r in part)
                    result['early_below_and_arrival'] = sum(
                        r['early_neighbor_mm'] < limit and r['arrival_same_attempt'] for r in part)
                    result['arrival_below_in_same_attempt'] = sum(
                        r['arrival_same_attempt'] and r['arrival_neighbor_mm'] < limit for r in part)
                    yield result


def write(filename, data):
    with (HERE / filename).open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


if __name__=='__main__':
    data = list(collect())
    assert len(data)==187
    write('grasp_avoidance.csv',data)
    write('grasp_avoidance_groups.csv',list(report(data)))
