"""How much inner pad geometry can be decoded from observed XYZ subsets?
Same two robot samples and 187 archived windows as tip_history.py. No rollout.
"""
import csv
import json

import h5py
import numpy as np

from tip_history import OUT, ROOT, TIP, act, pad_offsets, predict, read, rot, windows

INNER = np.setdiff1d(np.arange(17), TIP)
FINGER = INNER[1:]  # Exclude rigid palm in finger-only statistics.
DISTAL = TIP - 1  # On the same links as the five tip caps, facing the palm.
PROXIMAL = np.setdiff1d(FINGER, DISTAL)


def geometry(*, with_frames=False):
    subset = read(OUT.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    for recording in sorted({k[0] for k in subset}):
        meta = json.loads((ROOT / recording / "metadata.json").read_text())
        info = meta["telemetry"]
        offsets = pad_offsets(tuple(info["tactile_pad_names"]))
        with h5py.File(ROOT / recording / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for key, row in subset.items():
                if key[0] != recording:
                    continue
                base = (int(key[1]) - origin) * meta["steps_per_scene"]
                t = base + round(float(stages[key]["first_contact_s"]) / .02) - 1
                sl = slice(t-5, t+9)
                assert (f["episode_index"][sl] == f["episode_index"][t]).all()
                root = f["robot_root_pose_w"][sl].astype(float)
                inverse = rot(root).transpose(0, 2, 1)[:, None]
                pads = f["tactile_pad_pose_w"][sl].astype(float)
                axes = np.stack([rot(pads[:, i]) for i in range(len(offsets))], axis=1)
                xyz = act(inverse, pads[..., :3] + act(axes, offsets) - root[:, None, :3])
                normal = act(inverse, axes[..., 2])
                if with_frames:
                    yield int(row["seed"]), xyz, normal, inverse @ axes
                else:
                    yield int(row["seed"]), xyz, normal


def measure():
    obs, geo = list(windows()), list(geometry())
    assert len(obs) == len(geo) == 187
    seed = np.repeat([r[0] for r in obs], 14)
    assert (seed == np.repeat([r[0] for r in geo], 14)).all()
    robot = np.concatenate([r[1] for r in obs])
    xyz, normal = (np.concatenate([r[j] for r in geo]) for j in (1, 2))
    np.testing.assert_allclose(xyz[:, TIP].reshape(len(seed), -1), np.concatenate([r[2] for r in obs]), atol=1.e-8)
    phase = np.tile(np.arange(-5, 9), len(obs))
    for label, ids in (("robot_only", []), ("tips5", TIP), ("distal_inner5", DISTAL),
                       ("inner12", INNER), ("all17", np.arange(17))):
        x = np.c_[robot, xyz[:, ids].reshape(len(seed), -1)]
        for scheme, strength in (("by_seed", 1.), ("two_folds", 1.), ("by_seed", .01), ("by_seed", 10.)):
            y = np.c_[xyz.reshape(len(seed), -1), normal.reshape(len(seed), -1)]
            fitted = predict(x, y, seed, scheme, strength)
            p, n = [z.reshape(xyz.shape) for z in np.split(fitted, 2, axis=1)]
            n /= np.maximum(1.e-12, np.linalg.norm(n, axis=2, keepdims=True))
            err = np.linalg.norm(p - xyz, axis=2) * 1000.
            deg = np.degrees(np.arccos((n * normal).sum(2).clip(-1, 1)))
            for name, ix in (("pre100", phase < 0), ("post", phase >= 0), ("all", phase >= -5)):
                for section, parts in (("inner_finger", FINGER), ("inner_and_palm", INNER),
                                       ("proximal6", PROXIMAL), ("tips", TIP)):
                    # Only score withheld positions. Normals are always withheld.
                    outside = np.setdiff1d(parts, ids)
                    mm = err[ix][:, outside]
                    angle = deg[ix][:, parts]
                    yield dict(method=label, scheme=scheme, strength=strength, phase=name, output=section,
                               points=len(parts), steps=int(ix.sum()), withheld_points=len(outside),
                               median_mm=np.median(mm) if mm.size else "",
                               p95_mm=np.percentile(mm,95) if mm.size else "",
                               median_deg=np.median(angle), p95_deg=np.percentile(angle,95))


if __name__ == "__main__":
    rows = list(measure())
    with (OUT / "pad_geometry.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["phase"] == "all" and r["scheme"] == "by_seed" and r["strength"] == 1.:
            print(r["method"], r["output"], r["withheld_points"], r["median_mm"], r["median_deg"])
