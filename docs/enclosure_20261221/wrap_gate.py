"""Replay candidate grasp criteria on model_88700 at 50 Hz.

The score shares are relative to this archive, not a prediction of new learning.
Also check early contact windows including failed attempts. No simulator or trainer.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / 'test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview'
TIP = [4, 7, 10, 13, 16]
INNER = [1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]
DIGITS = [range(1, 5), range(5, 8), range(8, 11), range(11, 14), range(14, 17)]


def write(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


def contact_vectors(f, sl, pads, names):
    # XY reaction directions from two distinct hand regions. The force view
    # is blocker-specific. At least one of the two must be an inner phalanx.
    xy_force = f['tactile_blocker_force_w'][sl,:,:2].astype(float)
    assert np.isfinite(xy_force).all()
    mag = np.linalg.norm(xy_force, axis=-1)
    unit = xy_force / np.maximum(mag[:,:,None], 1.e-10)
    i, j = np.triu_indices(17, 1)
    region = np.array([name.split('_')[1] for name in names])
    keep = (region[i]!=region[j]) & (np.isin(i,INNER) | np.isin(j,INNER))
    i, j = i[keep], j[keep]
    strength = np.minimum(mag[:,i], mag[:,j]) * (pads[:,i] & pads[:,j])
    angle_cos = (unit[:,i]*unit[:,j]).sum(2)
    # Store arrays, not a closure that might accidentally borrow another episode.
    force = (strength, angle_cos)
    return force


def episodes():
    with (ROOT / 'evaluation_discussion/displacement_phase_scenes.csv').open() as f:
        wins = {(r['recording'], r['scene']): r for r in csv.DictReader(f)}
    archived = defaultdict(dict)
    with (OUT / 'contact.csv').open() as f:
        for r in csv.DictReader(f):
            archived[r['recording'], r['scene']][int(r['step'])] = r
    assert wins.keys() == archived.keys() and len(wins) == 210
    for rec in sorted({k[0] for k in wins}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        info = meta['telemetry']
        assert meta['step_dt_s'] == .02 and info['tactile_threshold_N'] == .01
        names = info['tactile_pad_names']
        assert [i for i,n in enumerate(names) if n.endswith('_4' if 'thumb' in n else '_3')] == TIP
        assert [names[g[0]].split('_')[1] for g in DIGITS] == ['thumb','index','middle','ring','little']
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            origin = int(f['scene_generation'][0])
            for k, w in wins.items():
                if k[0] != rec:
                    continue
                base = (int(k[1]) - origin) * meta['steps_per_scene']
                start = base + int(w['episode_start_frame'])
                sl = slice(start, base + int(w['arrival_frame']) + 1)
                assert f['episode_step'][start] == 1 and (f['scene_generation'][sl] == int(k[1])).all()
                assert (f['episode_index'][sl] == f['episode_index'][start]).all()
                b, = np.flatnonzero(f['object_blocker'][start])
                assert f['tactile_blocker_valid'][sl].all() and f['object_obb_valid'][sl,b].all()
                pads = f['tactile_blocker_contact'][sl].astype(bool)
                assert (f['tactile_blocker_collection_index'][sl][pads] == b).all()
                xy = f['object_obb_center_w'][sl,b,:2].astype(float)
                origin_xy = f['object_initial_obb_center_w'][start,b,:2].astype(float) + f['env_origin_w'][start,:2]
                d = np.linalg.norm(xy - origin_xy, axis=1) * 1000
                n = pads.sum(1)
                steps = np.flatnonzero(n)
                data = archived[k]
                assert set(steps) == data.keys() and steps[0] == int(w['contact_step'])
                def score(name):
                    result = np.zeros(len(n))
                    result[steps] = [float(data[t][name]) for t in steps]
                    return result
                assert np.array_equal(score('n'), n)
                a = score('hand_fill')
                digits = np.column_stack([pads[:, g].any(1) for g in DIGITS])
                inner = pads[:, INNER].sum(1)
                tips = pads[:, TIP].sum(1)
                assert np.array_equal((n == tips) & (n > 0), score('tips_only'))
                force = contact_vectors(f, sl, pads, names)
                rewards = f['reward_contributions'][sl].astype(float)
                progress = {name: rewards[:, info['reward_term_names'].index(name)].clip(min=0.)
                            for name in ('clearance','blocker_relocation')}
                meta_row = dict(recording=rec, scene=k[1], seed=w['seed'], asset=data[steps[0]]['asset'])
                yield meta_row, d, n, a, digits, inner, tips, force, score('mean_curl'), progress


def lag(x):
    return np.r_[False, x[:-1]]


def proposals(n, a, digits, inner, force):
    strength, angle_cos = force
    def spread(newtons=.1, degrees=60):
        return ((strength >= newtons) & (angle_cos <= np.cos(np.radians(degrees)))).any(1)
    multi = digits.sum(1) >= 2
    core = (n >= 3) & multi & (inner >= 1)
    pair = spread()
    yield 'original', n > 0, 1
    yield '3pads', n >= 3, 2
    yield '5pads', n >= 5, 2
    yield '3pads_A30', (n >= 3) & (a >= .3), 2
    yield 'core', core, 2
    yield 'core_2inner', core & (inner >= 2), 2
    yield 'core_thumb', core & digits[:,0], 2
    for t in (10, 15, 20, 25, 30, 40, 50, 60):
        yield f'core_A{t}', core & (a >= t/100), 2
    for nf in (.05, .1, .2, .5, 1.):
        yield f'core_pair_{nf}N', core & spread(nf), 2
    for degrees in (45, 75, 90, 120):
        yield f'core_pair_{degrees}deg', core & spread(degrees=degrees), 2
    for t in (10, 15, 20, 25, 30, 40, 50):
        yield f'core_pair_A{t}', core & pair & (a >= t/100), 2
    for threshold in (2, 4, 5):
        yield f'multi_pair_{threshold}pads', multi & pair & (n>=threshold), 2
    yield 'core_pair_thumb', core & pair & digits[:,0], 2
    yield 'core_pair_2inner', core & pair & (inner>=2), 2
    yield 'core_A30_or_pair', core & ((a >= .30) | pair), 2
    for duration in (1,3,4,5):
        yield f'core_{duration}sample', core, duration
        yield f'core_pair_{duration}sample', core & pair, duration
        yield f'core_pair_A20_{duration}sample', core & pair & (a>=.2), duration


def consecutive(condition, duration):
    allow = condition.copy()
    for _ in range(duration - 1):
        allow = condition & lag(allow)
    return allow


def evaluate():
    rows = []
    for meta, d, n, a, digits, inner, tips, force, curl, progress in episodes():
        first = int(np.flatnonzero(n)[0])
        pressed = (n > 0) & (curl < .2)
        support = ((force[0] >= .1) & (force[1] <= .5)).any(1)
        crest = np.maximum.accumulate(d)
        for tag, condition, duration in proposals(n, a, digits, inner, force):
            # Count control samples, not substeps. At 2 samples, (t-1,t] is paid
            # only if the hand already met the criterion at the start and still does at t.
            allow = consecutive(condition, duration)
            idx = np.flatnonzero(allow)
            t = int(idx[0]) if len(idx) else None
            # The reward step ending at t is included, so t-1 is the last unpaid step.
            begin = t-1 if t is not None else None
            peak_before = crest[begin] if begin is not None and begin>=0 else 0. if begin is not None else None
            peak_unpaid = crest[-1] if peak_before is None else peak_before
            both_without_thumb = allow & ~digits[:,0] & lag(~digits[:,0])
            row = dict(**meta, rule=tag, has_eligible_step=int(allow.any()),
                       contact_step=first, confirmation_step=t, delay_ms=(t-first)*20 if len(idx) else None,
                       first_xy_mm=d[t] if len(idx) else None,
                       max_xy_until_confirmation_mm=d[:t+1].max() if len(idx) else None,
                       three_plus_no_pair_before_gate=int(((n>=3) & ~support & (np.arange(len(n)) < (t if len(idx) else len(n)))).sum()),
                       pre_interval_le5=int(t is not None and begin>=0 and crest[begin]<=5),
                       precontact_peak_mm=d[:first].max(initial=0.), first_contact_mm=d[first],
                       eligible_steps=int(allow.sum()), tip_only_steps=int(((tips == n) & allow).sum()),
                       low_curl_steps=int((pressed & allow).sum()), all_low_curl_steps=int(pressed.sum()),
                       support_steps=int((support & allow).sum()), all_support_steps=int(support.sum()),
                       peak_before_paid_interval_mm=peak_before,
                       pregrasp_cost_10mm=-.001*max(0.,peak_unpaid-10.),
                       both_endpoints_without_thumb=int(both_without_thumb.any()),
                       eligible_without_thumb_steps=int((allow & ~digits[:,0]).sum()),
                       has_eligible_without_thumb=int((allow & ~digits[:,0]).any()))
            for name, values in progress.items():
                row[name] = values[allow].sum()
                row['original_'+name] = values.sum()
            rows.append(row)
    return rows


def summarize(rows):
    results = []
    for rule in dict.fromkeys(r['rule'] for r in rows):
        s = [r for r in rows if r['rule']==rule]
        yes = [r for r in s if r['has_eligible_step']]
        total = lambda k: sum(r[k] for r in s)
        mm = np.array([r['max_xy_until_confirmation_mm'] for r in yes])
        p = dict(rule=rule, eligible_scenes=len(yes),
                 before_5mm=int((mm <= 5).sum()), before_10mm=int((mm <= 10).sum()),
                 before_20mm=int((mm <= 20).sum()), peak_mm_median=np.median(mm),
                 peak_mm_p75=np.quantile(mm,.75), delay_ms_median=np.median([r['delay_ms'] for r in yes]),
                 tip_only_steps=total('tip_only_steps'), low_curl_steps=total('low_curl_steps'),
                 eligible_steps=total('eligible_steps'), multi_direction_steps=total('support_steps'),
                 no_thumb_scenes=total('has_eligible_without_thumb'),
                 both_endpoints_without_thumb=total('both_endpoints_without_thumb'),
                 total_pregrasp_cost_median=np.median([r['pregrasp_cost_10mm'] for r in s]),
                 pre_interval_peak_median=np.median([r['peak_before_paid_interval_mm'] for r in yes]),
                 pre_interval_peak_le5=total('pre_interval_le5'),
                 pre_interval_peak_le10=sum(r['peak_before_paid_interval_mm']<=10 for r in yes),
                 scenes_with_multiple_eligible_steps=sum(r['eligible_steps']>1 for r in s))
        for key in ['clearance','blocker_relocation']:
            # Keep every scene equal. Pooled clearance is dominated by an old overlap anomaly.
            shares = [r[key]/r['original_'+key] for r in s if r['original_'+key]>0]
            p[key+'_mean_share']=np.mean(shares)
            p[key+'_scenes']=sum(r[key]>0 for r in s)
        for asset in ('ycb_003_cracker_box','ycb_004_sugar_box'):
            p[asset] = sum(r['has_eligible_step'] for r in s if r['asset']==asset)
        results.append(p)
    return results


def early_check():
    """Independent of eventual success selection. Requires 10 valid contact-window samples."""
    def load(path):
        with path.open() as f:
            return {(r['recording'],r['scene']):r for r in csv.DictReader(f)}
    cases = load(OUT.parent/'training_comparison_20261218/grasp_avoidance.csv')
    stages = load(ROOT/'evaluation_discussion/stage_scene_comparisons.csv')
    rows = []
    for rec in sorted({k[0] for k in cases}):
        meta = json.loads((ROOT/rec/'metadata.json').read_text())
        names = meta['telemetry']['tactile_pad_names']
        with h5py.File(ROOT/rec/'telemetry.h5','r') as f:
            origin = int(f['scene_generation'][0])
            for k, g in cases.items():
                if k[0] != rec:
                    continue
                base = (int(k[1])-origin)*meta['steps_per_scene']
                t = base + round(float(stages[k]['first_contact_s'])/.02)-1
                sl = slice(t,t+10)
                assert (f['scene_generation'][sl]==int(k[1])).all()
                assert (f['episode_index'][sl]==f['episode_index'][t]).all()
                assert f['tactile_blocker_valid'][sl].all()
                pads = f['tactile_blocker_contact'][sl].astype(bool)
                assert pads[0].any()
                n = pads.sum(1)
                digits = np.column_stack([pads[:, group].any(1) for group in DIGITS])
                inner = pads[:, INNER].sum(1)
                forces = contact_vectors(f, sl, pads, names)
                row = dict(recording=rec,scene=k[1],asset=g['asset'],first_tips_only=int(pads[0,TIP].sum()==n[0]),
                           same_attempt_success=int(g['arrival_same_attempt']))
                # These tests do not use enclosure, which is not available for failed episodes here.
                for tag, condition, duration in proposals(n, np.zeros_like(n), digits, inner, forces):
                    if tag in ('3pads','core','core_pair_0.1N','core_pair_0.5N','core_pair_3sample'):
                        row[tag] = int(consecutive(condition,duration).any())
                rows.append(row)
    assert len(rows)==187
    return rows


if __name__ == '__main__':
    rows = evaluate()
    table = summarize(rows)
    selected = {'core', '3pads', '5pads', 'core_A30', 'core_pair_0.1N', 'core_pair_A20', 'core_pair_3sample'}
    write('wrap_gate_scenes.csv',[r for r in rows if r['rule'] in selected])
    write('wrap_gate_early.csv',early_check())
    write('wrap_gate_summary.csv',table)
    for r in table:
        print(' '.join(str(round(v,3)) if isinstance(v, (np.floating,float)) else str(v) for v in r.values()))
