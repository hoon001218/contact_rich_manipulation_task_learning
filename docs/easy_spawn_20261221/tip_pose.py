"""Decode geometry of the eleven finger pads facing the palm from current fingertip poses.
Offline CPU comparison, model_88700. Input contains no Blocker ground truth.
"""
import csv

import numpy as np
from scipy.spatial.transform import Rotation

from pad_geometry import DISTAL, FINGER, INNER, PROXIMAL, geometry
from tip_history import OUT, TIP, predict, read, windows


def inputs():
    obs, poses = list(windows()), list(geometry(with_frames=True))
    assert len(obs) == len(poses) == 187
    seed = np.repeat([r[0] for r in obs], 14)
    assert (seed == np.repeat([r[0] for r in poses], 14)).all()
    history = np.concatenate([r[1] for r in obs])
    xyz, normal, axes = (np.concatenate([r[j] for r in poses]) for j in (1, 2, 3))
    np.testing.assert_allclose(normal, axes[..., 2], atol=1.e-8)
    np.testing.assert_allclose(xyz[:, TIP].reshape(len(seed), -1),
                               np.concatenate([r[2] for r in obs]), atol=1.e-8)
    return history, xyz, normal, axes, seed


def variants(xyz, normal, axes):
    tip = xyz[:, TIP]
    r = axes[:, TIP]
    quat = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*tip.shape[:2], 4)
    quat *= np.where(quat[..., 3:] < 0, -1., 1.)
    # The pad normal is local +Z. The +X axis completes the orientation.
    yield "robot_only", tip[:, :0]
    yield "tip_pos", tip
    yield "tip_pos_z", np.concatenate((tip, normal[:, TIP]), axis=-1)
    yield "tip_pos_quat", np.concatenate((tip, quat), axis=-1)
    yield "tip_pos_xz", np.concatenate((tip, r[..., 0], r[..., 2]), axis=-1)
    yield "inner12_pos", xyz[:, INNER]


def measure(history, xyz, normal, axes, seed):
    phase = np.tile(np.arange(-5, 9), len(history) // 14)
    y = np.c_[xyz.reshape(len(seed), -1), normal.reshape(len(seed), -1)]
    for label, features in variants(xyz, normal, axes):
        x = np.c_[history, features.reshape(len(seed), -1)]
        for scheme, alpha in (("by_seed", 1.), ("two_folds", 1.), ("by_seed", .01), ("by_seed", 10.)):
            yhat = predict(x, y, seed, scheme, alpha)
            p, n = [z.reshape(xyz.shape) for z in np.split(yhat, 2, axis=1)]
            n /= np.maximum(1.e-12, np.linalg.norm(n, axis=2, keepdims=True))
            err = np.linalg.norm(p - xyz, axis=2) * 1000.
            ang = np.degrees(np.arccos((n * normal).sum(2).clip(-1, 1)))
            for name, ix in (("pre100", phase < 0), ("post", phase >= 0), ("all", phase >= -5)):
                for segment, ids in (("inner_finger", FINGER), ("same_link", DISTAL), ("other_link", PROXIMAL)):
                    mm = err[ix][:, ids]
                    deg = ang[ix][:, ids]
                    yield dict(method=label, added_dim=x.shape[1] - 132, scheme=scheme, ridge=alpha,
                               phase=name, output=segment, frames=int(ix.sum()), pads=len(ids),
                               median_mm=np.median(mm) if label != "inner12_pos" else "",
                               p95_mm=np.percentile(mm, 95) if label != "inner12_pos" else "",
                               median_deg=np.median(deg), p95_deg=np.percentile(deg, 95))


def outcomes(seed):
    # Keep the same recording and scene order as geometry() and windows().
    subset = read(OUT.parent / "training_comparison_20261218/grasp_avoidance.csv")
    with (OUT.parent / "training_comparison_20261220/first_pad.csv").open() as f:
        flags = {(r["recording"], r["scene"]): r for r in csv.DictReader(f) if r["scope"] == "first200"}
    records = [flags[k] for rec in sorted({r[0] for r in subset}) for k in subset if k[0] == rec]
    assert len(records) == 187
    np.testing.assert_array_equal(seed[::14], [int(r["seed"]) for r in records])
    return np.array([[int(f["inner_seen"]), int(f["inner_held"])] for f in records])


def auc(y, pred):
    gap = pred[y == 1, None] - pred[y == 0][None, :]
    return np.mean((gap > 0) + .5 * (gap == 0))


def contact_probe(history, xyz, normal, axes, seed):
    """One sample per scene and lag. Predict early inner contact, not task success.

    Each held label requires at least one same inner finger pad to contact the
    Blocker at two successive samples in the first ten samples from first touch.
    No object geometry or Blocker-specific contact readings enter the features.
    """
    labels = outcomes(seed)
    for lag in (5, 1):
        j = np.arange(5 - lag, len(seed), 14)
        for label, features in variants(xyz, normal, axes):
            x = np.c_[history, features.reshape(len(seed), -1)]
            for scheme, alpha in (("by_seed", 1.), ("by_seed", 10.), ("by_seed", 100.),
                                  ("by_seed", 1000.), ("two_folds", 100.)):
                score = predict(x[j], labels, seed[j], scheme, alpha)
                yield dict(method=label, before_ms=lag * 20, scheme=scheme, ridge=alpha, n=len(j),
                           seen_n=labels[:, 0].sum(), held_n=labels[:, 1].sum(),
                           seen_auc=auc(labels[:, 0], score[:, 0]), held_auc=auc(labels[:, 1], score[:, 1]))


if __name__ == "__main__":
    data = inputs()
    for name, fn in (("tip_pose_geometry", measure), ("tip_pose_contact", contact_probe)):
        rows = list(fn(*data))
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows))
