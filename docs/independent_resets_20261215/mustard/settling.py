"""Extract endpoint diagnostics for never-reset rows in the 1,024-environment test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
INPUT = HERE / 'settling_inputs.npz'
TESTS = [
    ('pool_capacity_20261215/proposed', 32, 20),
    ('mustard_20261215/r1_32', 32, 5),
    ('mustard_20261215/r1_8', 8, 5),
    ('mustard_20261215/r1_4', 4, 5),
    ('mustard_20261215/r1_1', 1, 5),
]


def capture():
    """Use the first launch per geometry. Regenerate this archive from project root."""
    out = {}
    for i, (name, n, offset) in enumerate(TESTS):
        root = Path('outputs') / name
        entries = [json.loads(row) for row in root.with_suffix('.jsonl').read_text().splitlines()]
        cfg, = [d for d in entries if d['test'] == 'config']
        assert (cfg['seed'], cfg['n'], cfg['pool_size'], cfg['iteration']) == (42, 1024, 40, 15000)
        assert np.isclose(cfg['dt'] * cfg['decimation'], 0.020)
        runs = [d for d in entries if d['test'] in ('warmup', 'run')]
        assert sum(d.get('steps', d.get('count')) for d in runs) == 128
        assert sum(d['total_resets'] for d in runs) == 480
        if offset == 5:
            check, = [d for d in entries if d['test'] == 'offset']
            assert check['shape_counts'][-1] == n and np.allclose(check['after_m'], 0.005)
        with np.load(root.with_suffix('.initial.npz')) as a, np.load(root.with_suffix('.after.npz')) as b:
            if i == 0:
                original = dict(a)
            for key in ('seeds', 'slots', 'roles', 'access'):
                np.testing.assert_array_equal(a[key], original[key])
            np.testing.assert_allclose(a['poses'], original['poses'], rtol=0, atol=2.e-6)
            valid = (a['seeds'] == b['seeds'])
            np.testing.assert_array_equal(valid, np.arange(1024) >= 480)
            np.testing.assert_array_equal(a['slots'][valid], b['slots'][valid])
            rows, cols = np.where(valid[:, None] & (a['slots'] // 10 == 9))
            assert (len(rows), len(np.unique(rows))) == (836, 416)
            if i == 0:
                out.update(env=rows, slot=cols, obj=a['slots'][rows, cols])
            out[f'initial{i}'] = a['poses'][rows, cols]
            out[f'final{i}'] = b['poses'][rows, cols]
    np.savez_compressed(INPUT, **out)


def write_csv(name, rows):
    with (HERE / name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def metrics():
    with np.load(INPUT) as a:
        details = []
        summary = []
        for i, (name, n, offset) in enumerate(TESTS):
            initial = a[f'initial{i}'].astype(float)
            final = a[f'final{i}'].astype(float)
            delta = (final[:, :3] - initial[:, :3]) * 1.e3
            # PhysX tensor API uses xyzw and the YCB bottle's top is local -Y.
            up = Rotation.from_quat(final[:, 3:]).apply([0., -1., 0.])
            tilt = np.rad2deg(np.arctan2(np.linalg.norm(up[:, :2], axis=1), up[:, 2]))
            measures = dict(dz_mm=delta[:, 2], xy_mm=np.linalg.norm(delta[:, :2], axis=1), tilt_deg=tilt)
            fields = dict(run=name, hulls=n, offset_mm=offset)
            for j, env_id in enumerate(a['env']):
                details.append(dict(**fields, env_id=int(env_id), slot=a['slot'][j], object_id=a['obj'][j],
                                    **{k: v[j] for k, v in measures.items()}))
            results = dict(**fields, env_count=len(np.unique(a['env'])), bottle_count=len(delta))
            for k, v in measures.items():
                for stat, p in zip(('min', 'median', 'p95', 'max'), [0, 50, 95, 100]):
                    results[f'{k}_{stat}'] = np.percentile(v, p)
            results.update(xy_ge_1_mm=np.count_nonzero(measures['xy_mm'] >= 1),
                           tilt_ge_0_5_deg=np.count_nonzero(tilt >= .5))
            summary.append(results)
    write_csv('settling.csv', summary)
    write_csv('settling_objects.csv', details)


def check_single_hull():
    """Is the observed single-hull tilt explained by the cooked support triangle?"""
    from scipy.spatial import ConvexHull
    with np.load(HERE / 'mesh_inputs.npz') as data:
        hull = ConvexHull(data['hull1_0'] * 1000)
        nominal_center = -data['source'][:, 2].min() * 1000 + 1.0
    face = np.argmin(hull.equations[:, 2])
    nx, ny, nz, d = hull.equations[face]
    # Convert a canonical upright vector to the YCB rigid body's local frame.
    with np.load(INPUT) as a:
        index, = [i for i, (_, n, _) in enumerate(TESTS) if n == 1]
        final = a[f'final{index}'].astype(float)
    rotation = Rotation.from_quat(final[:, 3:])
    normal = rotation.apply([nx, -nz, ny])
    angle = np.rad2deg(np.arctan2(np.linalg.norm(normal[:, :2], axis=1), -normal[:, 2]))
    write_csv('support_triangle.csv', [dict(
        face_vertices=' '.join(map(str, hull.simplices[face])),
        predicted_tilt_deg=np.rad2deg(np.arccos(-nz)),
        predicted_dz_mm=-d - nominal_center,
        final_face_angle_to_horizontal_median_deg=np.median(angle),
        final_face_angle_to_horizontal_max_deg=angle.max(),
    )])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='Rebuild the input archive from the raw probe outputs.')
    args = parser.parse_args()
    if args.capture:
        capture()
    metrics()
    check_single_hull()
