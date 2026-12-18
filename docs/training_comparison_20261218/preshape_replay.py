"""Offline geometric diagnostic using model_88700 recordings and pad body origins.

Run with numpy, scipy and h5py. Only files in this analysis directory are written.
The hypothetical poses preserve the wrist, thumb, object and recorded layout.
No contact dynamics or policy actions are inferred for these poses.
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

from grasp_costs import FINGERS, ROOT, read

HERE = Path(__file__).resolve().parent
OLDER = HERE.parent / "training_comparison_20261216"
sys.path.insert(0, str(OLDER))
from probe_pretouch import PAD, rotate

GROUP = np.repeat(np.arange(6), [1, 4, 3, 3, 3, 3])[PAD]
WINDOWS = ("D50", "D55", "D60", "D65", "pre100")
WEIGHTS = {"baseline": (1, 0), "half": (.5, 0), "blend": (.5, .5), "palm_only": (0, 1)}


def score(points, normals, center, inverse, half):
    relative = center - points
    distance = np.linalg.norm(np.maximum(0., np.abs(rotate(inverse, relative)) - half), axis=-1)
    proximity = np.exp(-10 * distance)
    u = relative[:, PAD] / np.maximum(np.linalg.norm(relative[:, PAD], axis=-1, keepdims=True), 1.e-10)
    cosine = (normals[:, PAD] * u).sum(-1).clip(-1, 1)
    alignment = np.exp(-np.log(2) / (1 - np.cos(np.pi / 4)) * (1 - cosine))
    # Additional candidate P. Match each pad to a different digit or the palm.
    w = proximity[:, PAD] * alignment
    divergence = (1 - (u @ u.transpose(0, 2, 1)).clip(-1, 1)) / 2
    pair = np.sqrt(w[:, :, None] * w[:, None, :]) * divergence * (GROUP[:, None] != GROUP[None, :])
    return dict(D=proximity.mean(1), A=alignment.mean(1), P=pair.max(axis=2).mean(axis=1),
                palm=alignment[:, 0], gap=distance.min(1))


def flex(points, normals, frames, delta):
    # URDF revolute axis is local -Z on both links. Rotate the distal joint first.
    x, n = points.copy(), normals.copy()
    for k in (1, 0):
        ids = [5 + 3 * digit + pad for digit in range(4) for pad in range(k, 3)]
        link = frames[:, :, k].repeat(3 - k, axis=1)
        axis = rotate(link[..., 3:], np.array([0., 0., -1.]))
        angle = delta[:, :, k].repeat(3 - k, axis=1)[..., None] / 2
        rot = np.concatenate((np.cos(angle), axis * np.sin(angle)), axis=2)
        x[:, ids] = link[:, :, :3] + rotate(rot, x[:, ids] - link[:, :, :3])
        n[:, ids] = rotate(rot, n[:, ids])
    return x, n


def windows(distance):
    for span in WINDOWS[:-1]:
        mark = int(span[1:]) / 100
        ids = np.flatnonzero((distance[:-1] < mark) & (distance[1:] >= mark))
        if ids.size:
            idx = ids[0] + 1
            yield span, slice(idx, idx + 1), (len(distance) - idx) * 20
    yield 'pre100', slice(-5, None), ''


def collect(*, scorer=score, include_full_flex=False):
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    prev = read(OLDER / 'archived_alignment_contact.csv')
    pairs = read(HERE / 'contact_pairs.csv')
    assert len(pairs) == 187
    names = [f'right_{finger}_{link}' for finger in FINGERS for link in (1, 2)]
    for rec in sorted({k[0] for k in pairs}):
        meta = json.loads((ROOT / rec / 'metadata.json').read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta['telemetry']
        bi = [info['robot_body_names'].index(k) for k in names]
        palm = info['robot_body_names'].index("right_plam_force_sensor")
        ji = [info['robot_joint_names'].index(k + '_joint') for k in names]
        di, ai = [info['reward_term_names'].index(k) for k in ('blocker_distance', 'blocker_normal_alignment')]
        with h5py.File(ROOT / rec / 'telemetry.h5', 'r') as f:
            gen = int(f['scene_generation'][0])
            for key, r in pairs.items():
                if key[0] != rec:
                    continue
                first = (int(key[1]) - gen) * meta['steps_per_scene']
                onset = first + round(float(stages[key]['first_contact_s']) / .02) - 1
                sl = slice(onset - int(prev[key]['pre_steps']), onset)
                assert sl.start >= first and (f['episode_index'][sl] == f['episode_index'][onset]).all()
                assert not f['tactile_blocker_contact'][sl].any() and f['tactile_blocker_contact'][onset].any()
                bid, = np.flatnonzero(f['object_blocker'][onset])
                assert f['object_obb_valid'][sl, bid].all()
                pos = f['tactile_pad_pose_w'][sl].astype(float)
                x = pos[:, :, :3]
                n = rotate(pos[:, :, 3:], np.array([0., 0., 1.]))
                c = f['object_obb_center_w'][sl, bid].astype(float)[:, None]
                q = f['object_obb_rotation_w'][sl, bid].astype(float)[:, None] * [1., -1., -1., -1.]
                h = np.abs(rotate(q, f['object_obb_corners_w'][sl, bid].astype(float) - c)).max(1, keepdims=True)
                t = f['reward_contributions'][sl].astype(float)
                D, A = t[:, di] / .1, t[:, ai] / .02
                b = f['robot_body_pose_w'][sl].astype(float)
                j = f['robot_joint_position'][sl].astype(float)[:, ji].reshape(-1, 4, 2)
                frames = b[:, bi].reshape(-1, 4, 2, 7)
                # Reconstruct the next measured finger locations in the palm frame.
                origin = b[:, palm:palm+1, :3]
                inverse = b[:, palm:palm+1, 3:] * [1., -1., -1., -1.]
                stationary = rotate(inverse, x - origin)
                predicted, _ = flex(x[:-1], n[:-1], frames[:-1], np.diff(j, axis=0))
                local = rotate(inverse[:-1], predicted - origin[:-1])
                fk_err = np.linalg.norm(local[:, 5:] - stationary[1:, 5:], axis=2)
                assert fk_err.max() < 1e-5
                # Use the URDF limits and distal mimic ratio for the four non-thumb fingers.
                limit = np.minimum(1.4381 - j[:, :, 0], (1.476374 - j[:, :, 1])/1.0843).clip(min=0)
                close = np.minimum(.1, limit)
                opened = np.minimum(.1, np.minimum(j[:, :, 0], j[:, :, 1]/1.0843)).clip(min=0)
                scores = dict(actual=scorer(x, n, c, q, h))
                alternatives = [('flex', close), ('open', -opened)]
                if include_full_flex:
                    alternatives.append(('closed', limit))
                for label, delta in alternatives:
                    y, m = flex(x, n, frames, delta[..., None] * [1, 1.0843])
                    scores[label] = scorer(y, m, c, q, h)
                for span, window, ms in windows(D):
                    row = dict(recording=rec, scene=key[1], asset=r['asset'], peak=int(r['peak']), span=span,
                               fk_err_mm=fk_err.max()*1000, ms_before_touch=ms,
                               logD=D[window].mean(), logA=A[window].mean(),
                               errD=np.abs(scores['actual']['D'][window] - D[window]).mean(),
                               errA=np.abs(scores['actual']['A'][window] - A[window]).mean())
                    for label, stats in scores.items():
                        for k, values in stats.items():
                            row[label+'_'+k] = values[window].mean()
                        row[label+'_min_mm'] = stats['gap'][window].min()*1000
                    row['open_by_min'] = opened[window].min()
                    row['flex_by_min'] = close[window].min()
                    yield row


def match(lo, hi):
    # One-to-one matches within a window. Maximize count, then minimize total D difference.
    dist = np.array([[abs(a['logD'] - b['logD']) if a['asset'] == b['asset'] else 3.
                      for a in lo] for b in hi])
    i, j = linear_sum_assignment(np.where(dist <= .01, dist, 100.))
    return [(hi[u], lo[v]) for u, v in zip(i, j) if dist[u, v] <= .01]


def summarize(rows):
    for span in WINDOWS:
        group = [r for r in rows if r['span'] == span]
        lo = [r for r in group if r['peak'] <= 2]
        hi = [r for r in group if r['peak'] >= 5]
        contrasts = {
            'matched_high_vs_low': [(a, 'actual', b, 'actual') for a, b in match(lo, hi)],
            'high_vs_open': [(a, 'actual', a, 'open') for a in hi if a['open_by_min'] >= .1 - 1e-7],
            'low_flex_vs_actual': [(a, 'flex', a, 'actual') for a in lo if a['flex_by_min'] >= .1 - 1e-7],
        }
        for label, comparisons in contrasts.items():
            def delta(metric):
                return np.array([a[x+'_'+metric] - b[y+'_'+metric] for a, x, b, y in comparisons])

            d, a, palm = map(delta, ('D', 'A', 'palm'))
            row = dict(span=span, comparison=label, n=len(comparisons), align_higher=int((a > 0).sum()),
                       distance_higher=int((d > 0).sum()))
            for name, (wa, wp) in WEIGHTS.items():
                change = 5*d + wa*a + wp*palm
                row[name+'_higher'] = int((change > 0).sum())
                row[name+'_median_delta'] = float(np.median(change))
            row['plus_pair_higher'] = int((5*d + a + delta('P') > 0).sum())
            yield row


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    rows = list(collect())
    write('preshape_replay.csv', rows)
    write('preshape_summary.csv', list(summarize(rows)))
