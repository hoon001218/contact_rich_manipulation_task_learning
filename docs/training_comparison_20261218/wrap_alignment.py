"""Rescore archived approaches with a virtual blocker center near the palm.

Run in this directory with numpy, scipy and h5py. No simulator, policy, contact
prediction or GPU. Full flex is a kinematic stress test, not a feasible pose.
"""
from __future__ import annotations

import csv
import numpy as np

from preshape_replay import HERE, PAD, WINDOWS, collect, match, read, rotate, score, write


def palm_preview(points, normals, center, inverse, half):
    # Translate the aiming point by the palm-to-OBB distance along the center line.
    # This need not put an obliquely viewed OBB exactly on the palm.
    baseline = score(points, normals, center, inverse, half)
    ray = center - points[:, :1]
    gap = np.linalg.norm(np.maximum(np.abs(rotate(inverse, ray)) - half, 0.), axis=-1, keepdims=True)
    virtual = center - gap * ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1.e-10)
    aim = virtual - points[:, PAD]
    length = np.linalg.norm(aim, axis=-1)
    cosine = ((normals[:, PAD] * aim).sum(-1) / np.maximum(length, 1.e-10)).clip(-1, 1)
    aligned = np.exp(-np.log(2.) / (1. - np.cos(np.pi / 4)) * (1. - cosine))
    return dict(D=baseline['D'], A=baseline['A'], gap=baseline['gap'],
                preview=np.where(length > 1.e-8, aligned, 0.).mean(1), palm_gap_mm=gap[:, 0, 0]*1000)


def evaluate(rows):
    for span in WINDOWS:
        cases = [r for r in rows if r['span'] == span]
        hi = [r for r in cases if r['peak'] >= 5]
        lo = [r for r in cases if r['peak'] <= 2]
        trials = {
            'high_vs_open': [(r, 'actual', r, 'open') for r in hi if r['open_by_min'] >= .1-1.e-7],
            'low_flex_vs_actual': [(r, 'flex', r, 'actual') for r in lo if r['flex_by_min'] >= .1-1.e-7],
            'full_flex_vs_actual': [(r, 'closed', r, 'actual') for r in cases],
            'matched_high_vs_low': [(r, 'actual', other, 'actual') for r, other in match(lo, hi)],
        }
        for name, pairs in trials.items():
            def difference(metric):
                return np.array([r[a+'_'+metric] - other[b+'_'+metric] for r, a, other, b in pairs])

            d, a, v = map(difference, ('D', 'A', 'preview'))
            assert np.isfinite([d, a, v]).all()
            out = dict(span=span, comparison=name, n=len(pairs))
            for tag, delta in {
                'alignment': a, 'preview_alignment': v, 'base': 5*d+a,
                'half_alignment': 5*d+.5*a, 'mix': 5*d+.5*(a+v), 'preview': 5*d+v,
            }.items():
                out[tag+'_higher'] = int((delta > 0.).sum())
                out[tag+'_median_delta'] = float(np.median(delta))
            yield out


if __name__ == '__main__':
    data = list(collect(scorer=palm_preview, include_full_flex=True))
    assert len(data) == len({(r['recording'], r['scene'], r['span']) for r in data}) == 892
    previous = {(r['span'], r['comparison']): r for r in
                csv.DictReader((HERE / 'preshape_summary.csv').read_text().splitlines())}
    summary = list(evaluate(data))
    for r in summary:
        if r['comparison'] != 'full_flex_vs_actual':
            base = previous[r['span'], r['comparison']]
            assert (r['n'], r['base_higher']) == (int(base['n']), int(base['baseline_higher']))
    write('wrap_alignment.csv', summary)
    pairs = list(read(HERE / 'contact_pairs.csv').values())
    for lo, hi in ((1, 2), (3, 4), (5, 17)):
        sample = [r for r in pairs if lo <= int(r['peak']) <= hi]
        bonus = np.array([float(r['bonus_equivalent_one_pad']) for r in sample])
        print('peak', lo, hi, 'n', len(sample), 'bonus>0', int((bonus > 0).sum()),
              'mean existing hold', np.mean([float(r['hold']) for r in sample]), 'mean bonus', bonus.mean())
