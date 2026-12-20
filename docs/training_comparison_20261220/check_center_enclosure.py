"""Offline Grasp2Twist-style geometric diagnostic, not a training term.

Use all ten sets of three RH56E2 fingertip pads and the palm pad.
For each frame, pick the smallest nonnegative coefficient sum. The
inside test is checked independently with a hull of all six points.
"""
from itertools import combinations

import numpy as np

from assess_wrap import save
from finger_wrap import collect, rotate
from wrap_enclosure import pad_offsets, inside


TIPS = (4, 7, 10, 13, 16)
TRIPLES = np.array(list(combinations(TIPS, 3)))


def measure(points, center):
    palm = points[:, 0]
    matrices = (points[:, TRIPLES] - palm[:, None, None, :]).swapaxes(-1, -2)
    rhs = np.broadcast_to((center - palm)[:, None, :, None], (*matrices.shape[:-1], 1))
    valid = np.abs(np.linalg.det(matrices)) > 1.e-12
    coefficients = np.full(matrices.shape[:-1], np.nan)
    coefficients[valid] = np.linalg.solve(matrices[valid], rhs[valid])[..., 0]
    feasible = valid & (coefficients >= -1.e-9).all(axis=-1)
    m = np.where(feasible, coefficients.sum(-1), np.inf)
    return m.min(axis=1), m[:, TRIPLES[:, 0] != 4].min(axis=1)


def main():
    records = []
    for row, data in collect(with_geometry=True):
        if row["scope"] != "success":
            continue
        pose, center, _, _, pads, _, _, names, _, _ = data
        points = pose[:, :, :3] + rotate(pose[:, :, 3:], pad_offsets(tuple(names)))
        center = center[:, 0]
        m, m4 = measure(points, center)
        hit, no_thumb = m <= 1+1.e-9, m4 <= 1+1.e-9
        contact = pads.any(1)
        # Cross-check all contact samples and any additional non-contact hits.
        for t in np.flatnonzero(contact | hit):
            assert hit[t] == inside(points[t, [0, *TIPS]], center[t:t+1])[0]
        assert (no_thumb <= hit).all()
        best = m[contact].min()
        narrow = np.isin(pads.sum(1), (3, 4))
        tips_only = narrow & (pads[:, TIPS].sum(1) == pads.sum(1))
        inner = narrow & ~tips_only
        without_thumb_contact = contact & ~pads[:, 1:5].any(1)
        records.append(dict(
            **{k:row[k] for k in ("recording", "scene", "seed", "asset")},
            samples=len(pads), contacts=contact.sum(), enclosed=hit.sum(),
            contact_in=(contact & hit).sum(), contact_in_without_thumb=(contact & no_thumb).sum(),
            enclosed_without_thumb_contact=(hit & without_thumb_contact).sum(),
            tips34=tips_only.sum(), tips34_in=(tips_only & hit).sum(),
            inner34=inner.sum(), inner34_in=(inner & hit).sum(),
            two_pad_in=((pads.sum(1) >= 2) & hit).sum(),
            contact_feasible=(contact & np.isfinite(m)).sum(),
            min_m_on_contact=best if np.isfinite(best) else "",
        ))
    assert len(records) == 210 and sum(r["contacts"] for r in records) == 3848
    assert sum(r["tips34"] for r in records) == 95 and sum(r["inner34"] for r in records) == 463
    save("center_enclosure_scenes.csv", records)
    for key in ("samples", "contacts", "enclosed", "contact_in", "contact_in_without_thumb",
                "two_pad_in", "contact_feasible", "tips34_in", "inner34_in", "enclosed_without_thumb_contact"):
        print(key, sum(r[key] != 0 for r in records), sum(r[key] for r in records))


if __name__ == "__main__":
    main()
