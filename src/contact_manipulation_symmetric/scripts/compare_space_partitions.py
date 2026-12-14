"""Compare area and short-side partitions offline. No simulator or policy is used.

Run with the repository Python environment. The archived sensory inputs and
prevalidated destinations suffice. --build-candidates replays the original
5 mm path sweep and requires the local layout exports in outputs/.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import (
    ShelfGrid, _camera_axes, detect_free_space, partition_free_space,
)

ROOT = Path(__file__).resolve().parents[3]
SENSOR = ROOT / "docs/figures/initial_free_space"
OUT = SENSOR / "partition/comparison"
BASE = ROOT / "outputs/contact_manipulation_symmetric"
GRID = ShelfGrid()
ORIGIN = np.array([GRID.x_range[0], GRID.y_range[0]])
PITCH = GRID.pitch
EPS = 1e-9
MODES = ("area", "short_side")
BUDGETS = (4, 6, 8, 12)


def normals(poly):
    d = np.roll(poly, -1, axis=0) - poly
    d = d[np.linalg.norm(d, axis=1) > 1e-10]
    return d[:, ::-1] * [-1, 1] / np.linalg.norm(d, axis=1, keepdims=True)


def clear_segment(a, b, obstacles, box, dim):
    """Separating axes of the obstacles and the swept fixed-yaw rectangle."""
    keep = np.ones(len(a), dtype=bool)
    for obstacle in obstacles:
        idx = np.flatnonzero(keep)
        if not len(idx):
            break
        axes = np.vstack((normals(box), normals(obstacle), np.eye(2)[1-dim])).T
        ob = obstacle @ axes
        block = box @ axes
        lo = ob.min(0) - block.max(0) - .003 + EPS
        hi = ob.max(0) - block.min(0) + .003 - EPS
        u, v = a[idx] @ axes, b[idx] @ axes
        keep[idx] = ((np.maximum(u, v) <= lo) | (np.minimum(u, v) >= hi)).any(1)
    return keep


def destinations(scene, bounds, sign, offsets, obstacles):
    """Replay the earlier direct or front-then-lateral sweep for one generator side."""
    path = np.array(scene['paths'][str(sign)])
    start, goal = path[0], path[-1]
    h = offsets.max(0)
    assert sign*goal[1]-h[1] >= sign*scene['access'][2+int(sign > 0)] - EPS
    x = np.unique(np.r_[np.arange(start[0], bounds[1]-.015-h[0]+EPS, PITCH), goal[0]])
    y = sign*np.arange(sign*goal[1], sign*bounds[2+int(sign > 0)]-.015-h[1]+EPS, PITCH)
    bends = np.column_stack((x, np.full_like(x, start[1])))
    bends = bends[clear_segment(np.broadcast_to(start, bends.shape), bends, obstacles, offsets, 0)]
    a = np.repeat(bends, len(y), axis=0)
    b = a.copy()
    b[:, 1] = np.tile(y, len(bends))
    ends = b[clear_segment(a, b, obstacles, offsets, 1)]
    assert (np.abs(ends-goal).max(1) < EPS).any()
    return ends


def build_candidates():
    """Archive evaluation-only trajectories in a compact format, apart from sensor data."""
    records = {}
    for seed in (42, 7078):
        for group in ('sparse', 'dense'):
            if seed == 42:
                tag = '' if group == 'sparse' else 'max15_'
                folder = BASE / f'balanced_layout_{tag}seed42_20261214'
            else:
                folder = BASE / f'partition_seed{seed}' / group
            archive = json.loads((folder / 'scenes.json').read_text())
            assert np.allclose(archive['bounds'], (*GRID.x_range, *GRID.y_range))
            for scene in archive['scenes']:
                assert scene['seed'] == seed
                blocker = next(o for o in scene['objects'] if o['role'] == 'blocker')
                obstacles = [np.array(o['collision']) for o in scene['objects'] if o['role'] != 'blocker']
                start = np.array(blocker['center_xy'])
                offsets = np.array(blocker['box']) - start
                assert np.allclose(offsets.max(0), -offsets.min(0))
                sides = {}
                for sign in map(int, scene['paths']):
                    side = 'left' if sign < 0 else 'right'
                    ends = destinations(scene, archive['bounds'], sign, offsets, obstacles)
                    sides[side] = dict(kind=scene[side], ends=ends.tolist())
                key = f"{seed}_{group}_{scene['generation']:04d}"
                # These boxes provide context in the figures. Only collision outlines
                # above are used to validate the sweep.
                boxes = [o['box'] for role in ('target', 'neighbor')
                         for o in scene['objects'] if o['role'] == role]
                records[key] = dict(objects=scene['n_total'], blocker=scene['blocker'], context=boxes,
                                    start=start.tolist(), access=scene['access'][2:],
                                    offsets=offsets.tolist(), sides=sides)
    raw = json.dumps(records, separators=(',', ':')).encode()
    (OUT / 'destinations.json.gz').write_bytes(gzip.compress(raw, mtime=0))


def make_partitions(depth, pose, role, k):
    """Initial sensor data only. Keep all tiles until partition checks are complete."""
    free = detect_free_space(depth, k, pose).free
    r, c = np.where(role == 2)
    if len(r) < 3:
        raise ValueError("Too few visible Blocker points")
    rays = np.column_stack((c+.5, r+.5, np.ones_like(r))) @ np.linalg.inv(k).T
    points = (rays * depth[r, c, None]) @ _camera_axes(pose).T + pose[:3]
    p = points[:, :2] - points[:, :2].mean(0)
    axes = np.linalg.eigh(p.T @ p)[1]
    q = p @ axes
    center = points[:, :2].mean(0) + ((q.min(0) + q.max(0))*.5) @ axes.T
    threshold = np.maximum(np.ptp(q, axis=0), .004).prod()
    choices = {}
    for mode in MODES:
        tiles = partition_free_space(free, priority=mode)
        mirrored = partition_free_space(free[:, ::-1], priority=mode)
        w = free.shape[1]
        assert tiles == sorted((a, w-d, b, w-l) for a, l, b, d in mirrored)
        coverage = np.zeros_like(free, dtype=np.int32)
        for b, l, f, rgt in tiles:
            coverage[b:f, l:rgt] += 1
        np.testing.assert_array_equal(coverage, free)
        kept = np.asarray([t for t in tiles if t.cells*PITCH**2 >= threshold]).reshape(-1, 4)
        low, high = kept[:, :2], kept[:, 2:]
        pos = (center - ORIGIN)/PITCH
        dist = np.linalg.norm(np.maximum(0., np.maximum(low-pos, pos-high)), axis=1)
        areas = (high-low).prod(1)
        choices[mode] = dict(tiles=kept, largest=np.lexsort((dist, -areas)), nearest=np.lexsort((-areas, dist)))
    return free, threshold, choices


def mask_tests(free, ends, offsets):
    """Separate cell-center visibility, full rotated footprint and its shelf-axis bounding rectangle."""
    bound = offsets.max(0)
    lo = np.floor((ends-bound-ORIGIN+EPS)/PITCH).astype(int)
    hi = np.ceil((ends+bound-ORIGIN-EPS)/PITCH).astype(int)
    assert (lo >= 0).all() and (hi <= free.shape).all()
    axes = normals(offsets)[:2].T
    limits = (offsets @ axes).max(0)
    # SAT between a cell and the OBB. Shelf axes are handled by lo and hi.
    touch = limits + PITCH/2 * np.abs(axes).sum(0) - EPS
    xy = np.stack(GRID.centers(), axis=-1)
    result = []
    for a, b, center in zip(lo, hi, ends, strict=True):
        cut = np.s_[a[0]:b[0], a[1]:b[1]]
        delta = np.abs((xy[cut]-center) @ axes)
        patch = free[cut]
        result.append((patch[(delta < limits).all(2)].all(), patch[(delta < touch).all(2)].all(),
                       patch.all(), int((~patch & (delta < touch).all(2)).sum())))
    centers, exact, possible, missing = np.asarray(result).T
    assert np.all(possible <= exact) and np.all(exact <= centers)
    return centers.astype(bool), exact.astype(bool), possible.astype(bool), missing


def classify(a, b, visible, exact, possible):
    if a and b:
        return 'both'
    if a or b:
        return 'area_only' if a else 'short_only'
    if possible:
        return 'split_miss'
    if exact:
        return 'axis_miss'
    return 'edge_miss' if visible else 'vision_miss'


def evaluate(name, observation, truth, side):
    free, threshold, choices = observation
    seed, group, sid = name.split('_')
    offsets = np.array(truth['offsets'])
    direction = truth['sides'][side]
    ends = np.array(direction['ends'])
    mask, exact, possible, missing = mask_tests(free, ends, offsets)
    row = dict(seed=int(seed), scene=group+'_'+sid, side=side, kind=direction['kind'],
               layout=side+'_only' if len(truth['sides']) == 1 else 'two_sides',
               objects=truth['objects'], blocker=truth['blocker'], observed_area_mm2=threshold*1e6,
               checked=len(ends), mask=int(mask.sum()), rotated=int(exact.sum()), aligned=int(possible.sum()))
    lo = ((ends+offsets.min(0))-ORIGIN)/PITCH
    hi = ((ends+offsets.max(0))-ORIGIN)/PITCH
    margins, hits = [], []
    for mode in MODES:
        choices_for_mode = choices[mode]
        tiles = choices_for_mode['tiles']
        slack = np.minimum(lo[:, None]-tiles[:, :2], tiles[:, 2:]-hi[:, None]).min(2)
        good = slack >= -EPS/PITCH
        fits = good.any(1)
        assert not (fits & ~possible).any()
        hits.append(fits)
        margins.append(slack.max(1, initial=-1e5))
        row[mode+'_nodes'] = len(tiles)
        row[mode] = int(fits.sum())
        for order in ('largest', 'nearest'):
            for k in BUDGETS:
                ids = choices_for_mode[order][:k]
                row[f'{mode}_{order}_{k}'] = int(good[:, ids].any(1).sum())
    a, b = hits
    row['shared_positions'] = int((a & b).sum())
    row['case'] = classify(a.any(), b.any(), mask.any(), exact.any(), possible.any())
    # One shared position for both panels. Prefer a jointly covered point if possible.
    m, n = margins
    if (a & b).any():
        pool, score = a & b, np.minimum(m, n)
    elif a.any() or b.any():
        pool = b if b.sum() > a.sum() else a
        score = np.maximum(m, n) - .5*np.minimum(m, n)
    else:
        pool = next(p for p in (possible, exact, mask, np.ones(len(ends), bool)) if p.any())
        score = -missing*1000 + np.maximum(m, n)
    j = int(np.argmax(np.where(pool, score, -np.inf)))
    row.update(x_m=ends[j, 0], y_m=ends[j, 1], shown_area=int(a[j]), shown_short=int(b[j]))
    def grid_xy(p):
        return ((np.array(p)-ORIGIN)/PITCH)[..., ::-1]
    return dict(row=row, box=grid_xy(ends[j]+offsets), start=grid_xy(offsets+truth['start']),
                objects=grid_xy(truth['context']), access=(np.array(truth['access'])-ORIGIN[1])/PITCH,
                tiles=[choices[mode]['tiles'][:, [1, 0, 3, 2]] for mode in MODES], free=free,
                positions=grid_xy(ends), hits=hits, visible=mask)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    metrics = ('checked','mask','rotated','aligned', *MODES,
               *(f'{m}_{s}_{k}' for m in MODES for s in ('largest','nearest') for k in BUDGETS))
    for seed in (42, 7078, 'all'):
        subset = [r for r in rows if seed == 'all' or r['seed'] == seed]
        for name in ('all','left','right','direct','front','sparse','dense','left_only','right_only','two_sides'):
            selected = [r for r in subset if name in ('all',r['side'],r['kind'],r['scene'].split('_')[0],r['layout'])]
            for metric in metrics:
                hit = [r for r in selected if r[metric]]
                yield dict(seed=seed, group=name, metric=metric, directions=len(hit),
                           positions=sum(r[metric] for r in hit),
                           scenes=len({(r['seed'], r['scene']) for r in hit}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-candidates', action='store_true')
    parser.add_argument('--metrics-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.build_candidates:
        build_candidates()
    observations = {}
    for seed in (42, 7078):
        for group in ('sparse','dense'):
            with np.load((SENSOR if seed == 42 else OUT) / f'{group}_vision.npz') as v:
                for i, depth, pose, role in zip(v['scene'],v['depth'],v['camera_pose'],v['role_mask'],strict=True):
                    observations[f'{seed}_{group}_{i:04d}'] = make_partitions(
                        depth, pose.astype(float), role, v['intrinsics'].astype(float))
    # Only now read the actual geometry and valid endpoints used as labels.
    truth = json.loads(gzip.decompress((OUT / 'destinations.json.gz').read_bytes()))
    assert set(truth) == set(observations)
    cases = [evaluate(key, observations[key], scene, side)
             for key, scene in truth.items() for side in scene['sides']]
    rows = [c['row'] for c in cases]
    with (SENSOR/'partition/rectangle_priority_audit.csv').open() as f:
        old = {(r['scene'],r['side']): r for r in csv.DictReader(f)}
    for r in rows:
        if r['seed']==42:
            ref = old[r['scene'],r['side']]
            assert (r['mask'],r['area'],r['short_side']) == tuple(
                int(ref[k]) for k in ('mask_full','area_one_exact','max_short_one_exact'))
    from plot_space_partitions import ordered_cases, render
    for i, case in enumerate(ordered_cases(cases)):
        case['row'].update(page=i//4+1, panel=i%4+1)
    write_csv(OUT/'directions.csv', rows)
    aggregate = list(summary(rows))
    write_csv(OUT/'summary.csv', aggregate)
    for r in aggregate:
        if r['group']=='all':
            print(*r.values())
    if not args.metrics_only:
        render(cases, OUT)


if __name__ == '__main__':
    main()
