"""Replay candidate pre-wrap and regrasp costs on historical data. CPU only."""
from itertools import groupby
import json

import h5py
import numpy as np

from simple_gate import OUT, ROOT, REVIEW, SECOND, hand_fill, intervals, read, write


def movement(xy_mm, gate, tolerance, cap_mm=90.0):
    """XY is relative to reset. gate[i] describes the interval ending at i.

    A qualified interval rebases the next unqualified run, without renewing
    the per-episode cost budget. Units of the output are final reward points.
    """
    xy = np.asarray(xy_mm, dtype=float)
    gate = np.asarray(gate, dtype=bool)
    assert xy.shape == (len(gate), 2) and np.isfinite(xy).all()
    last = np.maximum.accumulate(np.where(gate, np.arange(1, len(gate) + 1), 0))
    anchor = np.vstack((np.zeros(2), xy))[last]
    distance = np.linalg.norm(xy - anchor, axis=1)
    peak = np.zeros_like(distance)
    for i, d in enumerate(distance):
        peak[i] = 0. if gate[i] else max(d, peak[i-1] if i else 0.)
    excess = np.maximum(peak - tolerance, 0.)
    growth = np.maximum(np.diff(excess, prepend=0.), 0.)
    charged = np.minimum(np.cumsum(growth), cap_mm)
    return -.001 * np.diff(charged, prepend=0.), peak


def replay(root, report, *, include_trace=False):
    wins = read(report / 'evaluation_discussion/displacement_phase_scenes.csv')
    stages = read(report / 'evaluation_discussion/stage_scene_comparisons.csv')
    early = read(OUT / 'wrap_gate_early.csv') if root == ROOT else {}
    for rec, keys in groupby(sorted(set(wins) | set(early)), key=lambda k: k[0]):
        meta = json.loads((root / rec / 'metadata.json').read_text())
        names = meta['telemetry']['tactile_pad_names']
        assert meta['step_dt_s'] == .02 and meta['telemetry']['tactile_threshold_N'] == .01
        with h5py.File(root / rec / 'telemetry.h5') as f:
            origin = int(f['scene_generation'][0])
            for key in keys:
                stage = stages[key]
                offset = (int(key[1]) - origin) * meta['steps_per_scene']
                windows = []
                if key in wins:
                    w = wins[key]
                    windows.append(('win', offset + int(w['episode_start_frame']),
                                    offset + int(w['arrival_frame']) + 1))
                if key in early:
                    t = offset + round(float(stage['first_contact_s']) / .02) - 1
                    windows.append(('early', t - int(f['episode_step'][t]) + 1, t + 10))
                for scope, start, stop in windows:
                    sl = slice(start, stop)
                    assert (f['scene_generation'][sl] == int(key[1])).all()
                    assert f['episode_step'][start] == 1
                    assert (f['episode_index'][sl] == f['episode_index'][start]).all()
                    b, = np.flatnonzero(f['object_blocker'][start])
                    assert f['object_obb_valid'][sl, b].all() and f['object_blocker'][sl, b].all()
                    assert f['tactile_blocker_valid'][sl].all()
                    pads = f['tactile_blocker_contact'][sl].astype(bool)
                    assert (f['tactile_blocker_collection_index'][sl][pads] == b).all()
                    n = pads.sum(1)
                    e = hand_fill(pads, f, sl, names, b)
                    gate = intervals((n >= 3) & (e >= .30))
                    first = int(gate.argmax()) if gate.any() else len(gate)
                    initial = f['object_initial_obb_center_w'][start, b, :2].astype(float)
                    initial += f['env_origin_w'][start, :2]
                    xy = 1000 * (f['object_obb_center_w'][sl, b, :2].astype(float) - initial)
                    hold = .03 * (n + intervals(pads).sum(1))
                    first_touch = np.flatnonzero(n > 0)
                    if scope == 'early':
                        assert first_touch[0] == len(n) - 10
                    row = dict(model=meta['iteration'], recording=rec, scene=key[1], asset=stage['object'],
                               scope=scope, ever_qualified=int(gate.any()), first_eligible=first if gate.any() else '',
                               total_hold=hold.sum(), pre_hold=hold[:first].sum(),
                               pre_peak_mm=np.linalg.norm(xy[:first], axis=1).max(initial=0.),
                               pre_touch_peak_mm=np.linalg.norm(xy[:first_touch[0]], axis=1).max(initial=0.)
                               if first_touch.size else '')
                    for tol in (5, 10, 15, 20):
                        cost, peak = movement(xy, gate, tol)
                        assert np.all(cost[gate] == 0.) and -cost.sum() <= .09 + 1.e-10
                        assert np.isclose(cost[:first].sum(), -.001 * np.clip(row['pre_peak_mm'] - tol, 0., 90.))
                        row['pre_cost_' + str(tol)] = cost[:first].sum()
                        row['total_cost_' + str(tol)] = cost.sum()
                        if tol == 15:
                            # Separate costs due to failed occupancy despite multiple contacts.
                            after = np.arange(len(n)) > first
                            row['post_cost_15'] = cost[after].sum()
                            row['post_cost_15_low_fill_multi'] = cost[after & (n >= 3) & (e < .30)].sum()
                            row['post_cost_15_few_pads'] = cost[after & (n < 3)].sum()
                            row['post_cost_15_first_recontact'] = cost[after & (n >= 3) & (e >= .30)].sum()
                            assert np.isclose(row['post_cost_15'], sum(
                                row[k] for k in row if k.startswith('post_cost_15_')))
                    row['post_peak_mm'] = peak[first:].max(initial=0.)
                    if include_trace:
                        # The maximum distance within each unqualified interval
                        # is independent of tolerance, scale and cost budget.
                        row['trace'] = (peak, gate, first)
                    yield row


def summary(rows):
    for model, scope in sorted({(r['model'], r['scope']) for r in rows}):
        selected = [r for r in rows if (r['model'], r['scope']) == (model, scope)]
        for qualified in (1, 0):
            group = [r for r in selected if r['ever_qualified'] == qualified]
            peak = np.array([r['pre_peak_mm'] for r in group])
            for tol in (5, 10, 15, 20):
                cost = np.array([-r['total_cost_' + str(tol)] for r in group])
                pre = np.array([-r['pre_cost_' + str(tol)] for r in group])
                yield dict(model=model, scope=scope, ever_qualified=qualified, tolerance_mm=tol,
                           scenes=len(group), pre_free=int((peak <= tol).sum()),
                           peak_p50_mm=np.median(peak), peak_p75_mm=np.quantile(peak, .75),
                           peak_p90_mm=np.quantile(peak, .9), pre_cost_mean=pre.mean(),
                           pre_cost_p90=np.quantile(pre, .9), total_cost_mean=cost.mean(),
                           total_cost_p90=np.quantile(cost, .9), capped=int((cost >= .09 - 1.e-10).sum()),
                           post_above_tol=sum(r['post_peak_mm'] > tol for r in group),
                           pre_more_than_hold=sum(c > r['pre_hold'] for c, r in zip(pre, group)))


if __name__ == '__main__':
    example = np.column_stack(([8, 13, 13, 11, 16, 100, 106, 113, 113, 120, 230], np.zeros(11)))
    costs, _ = movement(example, [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], 10)
    np.testing.assert_allclose(costs, [0, -.003, 0, 0, -.003, 0, 0, -.003, 0, 0, -.081])
    results = [*replay(ROOT, ROOT), *replay(SECOND, REVIEW)]
    assert len(results) == 210 + 30 + 187
    assert [sum(r['ever_qualified'] for r in results if r['scope'] == 'win' and r['model'] == m)
            for m in (88700, 86650)] == [189, 19]
    write('wrap_motion_scenes.csv', results)
    write('wrap_motion_summary.csv', list(summary(results)))
