"""Compare the first 200 ms after touching the blocker in the model_88700 archive.

Use the same attempt as the first contact, not later resets. Compare the
original 30/30 task rewards with pad-independent net changes in clearance.
"""
import csv
import json
from statistics import median

import h5py
import numpy as np

from grasp_costs import HERE, ROOT, read


def collect():
    subset = read(HERE / 'grasp_avoidance.csv')
    progress = read(HERE.parent / 'training_comparison_20261216/progress_scale_first200.csv')
    stages = read(ROOT / 'evaluation_discussion/stage_scene_comparisons.csv')
    assert len(subset) == 187 and len(progress) == 186
    assert {(subset[k]['seed'], k[1]) for k in subset.keys() - progress.keys()} == {('1273', '10')}
    for rec in sorted({key[0] for key in progress}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta['iteration'] == 88700 and meta['step_dt_s'] == .02
        terms = meta['telemetry']['reward_term_names']
        term_ids = [terms.index(name) for name in ('blocker_distance', 'blocker_normal_alignment',
                                                   'blocker_contact_hold', 'clearance', 'blocker_relocation')]
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            first = int(f['scene_generation'][0])
            for key, scores in progress.items():
                if rec != key[0]:
                    continue
                s = subset[key]
                start = (int(key[1]) - first) * meta['steps_per_scene']
                i = start + round(float(stages[key]['first_contact_s'])/.02) - 1
                sl = slice(i, i+10)
                assert (f['episode_index'][sl] == f['episode_index'][i]).all()
                assert (f['scene_generation'][sl] == int(key[1])).all()
                pads = f['tactile_blocker_contact'][sl].astype(bool)
                assert pads[0].any() and pads.sum(axis=1).max() == int(s['peak'])
                q = f['task_clearance_quality'][sl].astype(float)
                assert np.isfinite(q).all()
                outcome = int(s['arrival_same_attempt'])
                # The Dec 16 comparison scaled the original relocation term from 30 to 75.
                d, a, h, c, r = (float(scores[k]) for k in 'DAHCR')
                r *= 30/75
                logged = f['reward_contributions'][sl][:,term_ids].astype(float).sum(0)
                np.testing.assert_allclose(logged, [d, a, h, c, r], atol=1.e-6)
                yield dict(recording=rec, scene=key[1], contact_200=s['group'],
                           peak_100=int(pads[:5].sum(axis=1).max()), arrival=outcome,
                           approach=d+a+h, hold=h, clearance=c, relocation=r, progress=c+r,
                           net_later_pp=100*(q[9]-q[4]), initial_ratio=float(scores['initial_ratio']))


def compare(rows):
    for keep in ('all', 'within10pct'):
        subset = [r for r in rows if keep=='all' or abs(r['initial_ratio']-1)<=.1]
        for definition in ('contact_200','peak_100'):
            for group in ('high','low','other'):
                def classify(r):
                    if definition == 'contact_200':
                        return {'multi_opposed':'high', 'one_two':'low', 'other':'other'}[r['contact_200']]
                    return 'high' if r['peak_100']>=5 else 'low' if r['peak_100']<=2 else 'other'
                for outcome in ('all',1,0):
                    part = [r for r in subset if classify(r)==group and outcome in ('all', r['arrival'])]
                    if not part:
                        continue
                    result = dict(keep=keep, definition=definition, group=group, arrival=outcome,
                                  n=len(part), reached=sum(r['arrival'] for r in part))
                    for metric in ['approach','hold','clearance','relocation','progress','net_later_pp']:
                        result[metric+'_median'] = median(r[metric] for r in part)
                    yield result


if __name__ == '__main__':
    rows = list(collect())
    report = list(compare(rows))
    with (HERE/'contact_progress.csv').open('w',newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(report[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(report)
