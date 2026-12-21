"""CPU-only geometry diagnostics on model_88700, from reset through first clearance."""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

OUT = Path(__file__).resolve().parent
PREV = OUT.parent / "training_comparison_20261220"
sys.path.insert(0, str(PREV))
from wrap_enclosure import collect, pad_offsets, rotate

SIGNS = np.array(list(itertools.product([-1., 1.], repeat=3)))
BOX_EDGES = np.array([(i, j) for i in range(8) for j in range(i)
                      if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1])
NORM = np.vstack([np.eye(3), -np.eye(3)])


def clip_edges(points, edges, normals, offsets):
    """Return endpoints of segments clipped by all n.x <= c planes, in mm."""
    a, b = points[edges].transpose(1, 0, 2)
    direction = b - a
    num = offsets - a @ normals.T
    den = direction @ normals.T
    cut = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-12)
    lo = np.maximum(0, np.max(np.where(den < -1e-12, cut, -np.inf), axis=1))
    hi = np.minimum(1, np.min(np.where(den > 1e-12, cut, np.inf), axis=1))
    valid = (lo <= hi) & ~np.any((np.abs(den) <= 1e-12) & (num < -1e-9), axis=1)
    return np.vstack([(a + t[:, None] * direction)[valid] for t in [lo, hi]])


def overlap(points, half, shift=None):
    """Both hulls are convex. Each intersection vertex lies on an edge of one hull."""
    if shift is not None:
        points = points - shift
    hull = ConvexHull(points)
    tris = hull.simplices
    edges = np.stack([tris.ravel(), np.roll(tris, 1, axis=1).ravel()], axis=1)
    vertices = np.vstack([clip_edges(points, edges, NORM, np.tile(half, 2)),
                          clip_edges(SIGNS * half, BOX_EDGES, hull.equations[:, :3], -hull.equations[:, 3])])
    volume = 0.
    if len(vertices) > 3 and np.linalg.matrix_rank(vertices - vertices[0], tol=1e-7) == 3:
        volume = ConvexHull(vertices).volume
    assert -1e-7 <= volume <= min(hull.volume, 8*np.prod(half)) + 1e-5
    return hull.volume / 1000, volume / 1000


def check():
    # Enclosed box, enclosed hand, partial overlap, face contact, separated.
    for hand, box, shift, expected in [(10, 5, 0, 1.), (5, 10, 0, 1.), (5, 5, 4, .6),
                                        (5, 5, 10, 0.), (5, 5, 16, 0.)]:
        _, vol = overlap(SIGNS * hand, np.full(3, box), np.array([shift, 0., 0.]))
        assert np.isclose(vol, expected)
    # Rotated cube inscribed in a square prism, with clipped corners.
    R = np.array([[1.,1.,0.],[-1.,1.,0.],[0.,0.,2**.5]]) / 2**.5
    _, vol = overlap((SIGNS*5) @ R, np.full(3, 5.))
    assert np.isclose(vol, 2*(2**.5-1))


def main():
    check()
    def key(r):
        return (r["recording"], int(r["scene"]), int(r["step"]))
    with (PREV / "wrap_enclosure_contact.csv").open() as f:
        old = {key(x): x for x in csv.DictReader(f) if x["scope"] == "success"}
    with (PREV / "partial_wrap_contact.csv").open() as f:
        aux = {key(x): x for x in csv.DictReader(f)}
    assert len(old) == len(aux) == 3848
    rows = []
    for r, data in collect(with_geometry=True):
        if r['scope'] != 'success':
            continue
        pose, center, inv, half, pads, curl, peak, names, _, _ = data
        points = pose[:, :, :3] + rotate(pose[:, :, 3:], pad_offsets(tuple(names)))
        local = 1000*rotate(inv, points-center)
        for t in np.flatnonzero(pads.any(1)):
            k = (r['recording'], int(r['scene']), t)
            prior = old.pop(k)
            diag = aux[k]
            assert int(prior['n']) == pads[t].sum() and prior['asset'] == r['asset']
            xyz, h = local[t], 1000*half[t, 0]
            hand, shared = overlap(xyz, h)
            obb = 8*np.prod(h)/1000
            _, no_thumb = overlap(xyz[[0,*range(5,17)]], h)
            assert no_thumb <= shared + 1e-7
            rows.append(dict(recording=k[0], scene=k[1], step=t, seed=r['seed'], asset=r['asset'],
                             n=int(prior['n']), tips_only=int(prior['tips_only']), thumb=int(prior['thumb']),
                             center_in=int(diag['h3']), force_pair=int(diag['pair']),
                             mean_curl=curl[t], surface_share=float(prior['hull_raw']),
                             obb_cm3=obb, hand_cm3=hand, intersection_cm3=shared,
                             object_fill=shared/obb, hand_fill=shared/hand, no_thumb_cm3=no_thumb))
            if k == ('model_88700-1796822545955583245',154,54):
                # Extend one side of the box along its local width, away from the hand.
                sign = -np.sign(xyz[:,0].mean())
                h2 = h.copy()
                h2[0] += 50.
                _, extended = overlap(xyz, h2, np.array([sign*50.,0.,0.]))
                assert np.isclose(extended, shared) and not diag['h3']=='1'
                print("scene 154 frame 90 width mm, object cm3, hand cm3, overlap cm3")
                print(2*h[0], obb, hand, shared)
                print(2*h2[0], 8*np.prod(h2)/1000, hand, extended)
    assert not old and len(rows)==3848 and len({key(r)[:2] for r in rows})==210
    ref = np.quantile([r['hand_cm3'] for r in rows], .95)
    print('Illustrative reference volume (95th percentile of recorded hand hulls)',ref)
    for r in rows:
        r['fixed_fill'] = min(1.,r['intersection_cm3']/min(ref,r['obb_cm3']))
    with (OUT / 'contact.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
