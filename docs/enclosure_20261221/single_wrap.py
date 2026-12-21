"""CPU-only replay of sustained Blocker support before granting manipulation credit."""
import csv
import json
import h5py
import numpy as np

from wrap_gate import DIGITS, INNER, OUT, ROOT, TIP, contact_vectors, write

SECOND = (OUT.parents[1] / "test_logs/sever_computer/contact_manipulation_symmetric"
          / "2026-11-23_10-38-43/videos/multiview")
REVIEW = SECOND / "evaluation_86650_through_0046"


def read(path):
    with path.open() as f:
        return {(r['recording'], r['scene']): r for r in csv.DictReader(f)}


def intervals(mask):
    return mask & np.concatenate((np.zeros_like(mask[:1]), mask[:-1]))


def movement_cost(distance_mm, gate):
    """Increment in the running maximum beyond 10 mm, capped at 90 mm of excess."""
    peak = np.maximum.accumulate(distance_mm)
    charged = np.clip(peak - 10., 0., 90.)
    before = ~np.logical_or.accumulate(gate)
    return -.001 * np.diff(charged, prepend=0.) * before


def contact_areas(mask):
    fingers = np.column_stack([mask[:, group].any(1) for group in DIGITS])
    return (mask.sum(1) >= 3) & (fingers.sum(1) >= 2) & mask[:, INNER].any(1)


def windows(root, report):
    wins = read(report / 'evaluation_discussion/displacement_phase_scenes.csv')
    stages = read(report / 'evaluation_discussion/stage_scene_comparisons.csv')
    early = read(OUT / 'wrap_gate_early.csv') if root == ROOT else {}
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((root / rec / 'metadata.json').read_text())
        info = meta['telemetry']
        names = info['tactile_pad_names']
        assert meta['step_dt_s'] == .02 and info['tactile_threshold_N'] == .01
        assert [names[g[0]].split('_')[1] for g in DIGITS] == ['thumb','index','middle','ring','little']
        assert [i for i,n in enumerate(names) if n.endswith('_4' if 'thumb' in n else '_3')] == TIP
        qids = [info['robot_joint_names'].index(f'right_{digit}_{link}_joint')
                for digit in ('index','middle','ring','little') for link in (1,2)]
        with h5py.File(root / rec / 'telemetry.h5', 'r') as f:
            origin = int(f['scene_generation'][0])
            for key, row in stages.items():
                if key[0] != rec:
                    continue
                base = (int(key[1])-origin) * meta['steps_per_scene']
                slices = []
                if key in wins:
                    w = wins[key]
                    slices.append(('win', base+int(w['episode_start_frame']), base+int(w['arrival_frame'])+1, 1))
                if key in early:
                    t = base + round(float(row['first_contact_s'])/.02)-1
                    slices.append(('early', t-int(f['episode_step'][t])+1, t+10, int(early[key]['same_attempt_success'])))
                for scope, start, stop, won in slices:
                    sl = slice(start, stop)
                    assert start >= base and (f['scene_generation'][sl] == int(key[1])).all()
                    assert f['episode_step'][start] == 1 and (f['episode_index'][sl] == f['episode_index'][start]).all()
                    b, = np.flatnonzero(f['object_blocker'][start])
                    assert f['tactile_blocker_valid'][sl].all() and f['object_obb_valid'][sl,b].all()
                    pads = f['tactile_blocker_contact'][sl].astype(bool)
                    assert (f['tactile_blocker_collection_index'][sl][pads] == b).all()
                    xy = f['object_obb_center_w'][sl,b,:2].astype(float)
                    initial = f['object_initial_obb_center_w'][start,b,:2].astype(float) + f['env_origin_w'][start,:2]
                    d = np.linalg.norm(xy-initial,axis=1)*1000.
                    assert np.isfinite(d).all()
                    first = np.flatnonzero(pads.any(1))
                    if scope == 'early':
                        assert first[0] == len(pads)-10
                    curl = f['robot_joint_position'][sl].astype(float)[:,qids].sum(1)/4
                    strength, cos = contact_vectors(f, sl, pads, names)
                    force_pair = (strength >= .1) & (cos <= .5)
                    repeated = intervals(pads)
                    core = intervals(contact_areas(pads))
                    current = contact_areas(repeated)
                    pair = intervals(force_pair).any(1)
                    tags = {'areas':core, 'same_pads':current, 'same_pair':core & pair,
                            'same_pads_pair':current & pair}
                    base_row = dict(model=meta['iteration'], scope=scope, recording=rec, scene=key[1],
                                    asset=row['object'], success=won)
                    hold = .03*(pads.sum(1)+repeated.sum(1))
                    for name, gate in tags.items():
                        eligible = np.flatnonzero(gate)
                        t = int(eligible[0]) if eligible.size else len(gate)
                        # A paid transition ends at t. Cost includes only frames strictly before it.
                        peak = float(d[:t].max(initial=0.))
                        cost = movement_cost(d, gate)
                        assert np.isclose(cost.sum(), -.001*np.clip(peak-10.,0.,90.))
                        assert not np.any(cost[t:])
                        yield dict(**base_row, rule=name, available=int(eligible.size>0), steps=int(eligible.size),
                                   delay_ms=int(20*(t-first[0])) if eligible.size else '',
                                   start_peak_mm=peak, window_peak_mm=float(d.max(initial=0.)),
                                   pre_cost=float(cost.sum()), pre_hold=float(hold[:t].sum()),
                                   low_curl=int((gate & (curl<.2)).sum()),
                                   both_without_thumb=int((gate & intervals(~pads[:,1:5].any(1))).any()),
                                   only_tips_first=int(bool(first.size) and pads[first[0],TIP].sum()==pads[first[0]].sum()),
                                   all_parallel_or_weak=int((gate & ~force_pair.any(1)).sum()))


def summary(rows):
    for model,scope,rule in sorted({(r['model'],r['scope'],r['rule']) for r in rows}):
        sub = [r for r in rows if (r['model'],r['scope'],r['rule'])==(model,scope,rule)]
        valid = [r for r in sub if r['available']]
        other = [r for r in sub if not r['available']]
        peaks = [r['start_peak_mm'] for r in valid]
        yield dict(model=model,scope=scope,rule=rule,total=len(sub),eligible=len(valid),
                   won_if_yes=sum(r['success'] for r in valid),won_if_no=sum(r['success'] for r in other),
                   intervals=sum(r['steps'] for r in valid),low_curl=sum(r['low_curl'] for r in valid),
                   thumb_free=sum(r['both_without_thumb'] for r in valid),
                   peak_median_mm=np.median(peaks),peak_p75_mm=np.quantile(peaks,.75),
                   le10=sum(p<=10 for p in peaks),delay_median_ms=np.median([r['delay_ms'] for r in valid]),
                   cost_abs_p90=np.quantile([-r['pre_cost'] for r in sub],.90),
                   capped=sum(r['start_peak_mm']>=100. for r in sub),
                   no_pair_intervals=sum(r['all_parallel_or_weak'] for r in valid))


if __name__ == '__main__':
    np.testing.assert_allclose(movement_cost([8,13,13,11,16,18,50], [0,0,0,0,0,1,0]),
                               [0,-.003,0,0,-.003,0,0], atol=1e-12)
    np.testing.assert_allclose(movement_cost([80,110,220],[0,0,0]), [-.07,-.02,0], atol=1e-12)
    rows = list(windows(ROOT, ROOT)) + list(windows(SECOND, REVIEW))
    data = list(summary(rows))
    assert len(data)==12 and len(rows)==(210+187+30)*4
    write("single_wrap_cases.csv",rows)
    write("single_wrap_summary.csv",data)
