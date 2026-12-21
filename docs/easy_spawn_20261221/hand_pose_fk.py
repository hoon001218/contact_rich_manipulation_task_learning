"""Compare nominal six-angle FK with recorded tactile pad poses. CPU only."""
import csv
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "training_comparison_20261220"))
from assess_wrap import ROOT, read
from wrap_enclosure import pad_offsets

ROBOT = OUT.parents[1] / "assets/robots/Roas_provided_inspire_urdf/RH56E2 URDF/RH56E2_R_2025_9_11"
URDF = ET.parse(ROBOT / "urdf/RH56E2_R_2025_9_11_relative.urdf")
TIP = np.array([4, 7, 10, 13, 16])
DIGITS = ["thumb", "index", "middle", "ring", "little"]


def rot(p):
    return Rotation.from_quat(p[:, [4, 5, 6, 3]]).as_matrix()


def act(r, v):
    return (r @ v[..., None])[..., 0]


def fk(joint_names, angles, pad_names, nominal):
    """Pose of the pad's scoring point and its local Z in the hand mount frame."""
    positions = {"base_link": np.zeros((len(angles), 3))}
    axes = {"base_link": np.broadcast_to(np.eye(3), (len(angles), 3, 3))}
    q = {}
    for j in URDF.findall("joint"):
        name = j.get("name")
        child, parent = j.find("child").get("link"), j.find("parent").get("link")
        xyz = np.fromstring(j.find("origin").get("xyz"), sep=" ")
        rpy = np.fromstring(j.find("origin").get("rpy"), sep=" ")
        positions[child] = positions[parent] + axes[parent] @ xyz
        r = axes[parent] @ Rotation.from_euler("xyz", rpy).as_matrix()
        if j.get("type") == "revolute":
            mimic = j.find("mimic")
            if nominal and mimic is not None:
                q[name] = q[mimic.get("joint")] * float(mimic.get("multiplier")) + float(mimic.get("offset"))
            else:
                q[name] = angles[:, joint_names.index(name)]
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            r = r @ Rotation.from_rotvec(q[name][:, None] * (axis / np.linalg.norm(axis))).as_matrix()
        axes[child] = r
    origins = np.stack([positions[name] for name in pad_names], axis=1)
    basis = np.stack([axes[name] for name in pad_names], axis=1)
    return origins + act(basis, pad_offsets(tuple(pad_names))), basis[..., 2]


def error_evaluator(info, root, pads, joints):
    names = info["tactile_pad_names"]
    offsets = pad_offsets(tuple(names))
    p = pads[:, :, :3] + np.stack([rot(pads[:, i]) @ v for i, v in enumerate(offsets)], axis=1)
    normal = np.stack([rot(pads[:, i])[:, :, 2] for i in range(len(names))], axis=1)
    inverse = rot(root).transpose(0, 2, 1)[:, None]
    rel = act(inverse, p - root[:, None, :3])
    local_n = act(inverse, normal)

    def evaluate(nominal):
        pos, n = fk(info["robot_joint_names"], joints, names, nominal)
        mm = 1000 * np.linalg.norm(pos-rel, axis=-1)
        deg = np.degrees(np.arccos(np.clip((n*local_n).sum(-1), -1, 1)))
        return mm, deg
    return evaluate

def samples():
    subset = read(OUT.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    masters = ["right_thumb_1_joint", "right_thumb_2_joint", *[f"right_{d}_1_joint" for d in DIGITS[1:]]]
    for rec in sorted({r[0] for r in subset}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        assert [info["tactile_pad_names"][i].split("_")[1] for i in TIP] == DIGITS
        indices = [info["robot_joint_names"].index(name) for name in masters]
        mount = info["robot_body_names"].index("base_link_0")
        with h5py.File(ROOT / rec / "telemetry.h5") as f:
            origin = int(f["scene_generation"][0])
            for key, row in subset.items():
                if key[0] != rec:
                    continue
                first = (int(key[1])-origin)*meta["steps_per_scene"]
                t = first + round(float(stages[key]["first_contact_s"]) / .02) - 1
                sl = slice(t-6, t+10)
                assert (f["scene_generation"][sl] == int(key[1])).all()
                assert (f["episode_index"][sl] == f["episode_index"][t]).all()
                assert f["tactile_blocker_valid"][sl].all() and f["tactile_valid"][sl].all()
                hits = f["tactile_blocker_contact"][sl].astype(bool)
                assert not hits[:6].any() and hits[6].any()
                qp = f["robot_joint_position"][sl].astype(float)
                x = np.column_stack([qp[:, indices], f["robot_joint_velocity"][sl][:, indices],
                                     f["accepted_action"][sl, 6:12], f["tactile_contact"][sl]])
                yield (key, int(row["seed"]), info, f["robot_body_pose_w"][sl, mount][1:].astype(float),
                       f["tactile_pad_pose_w"][sl][1:].astype(float), qp[1:], hits[1:], np.c_[x[1:], x[:-1]])



def predict(x, y, seeds):
    """Ridge probe on separate scenes. The two folds separate seed 42 from the other seeds."""
    estimate = np.empty_like(y)
    for test in (seeds == 42, seeds != 42):
        train_x = x[~test]
        normalized = (x - train_x.mean(0)) / np.maximum(1e-5, train_x.std(0))
        mu = y[~test].mean(0)
        a = normalized[~test]
        beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y[~test] - mu))
        estimate[test] = normalized[test] @ beta + mu
    return estimate


def evaluate():
    data = list(samples())
    assert len(data) == 187
    info = data[0][2]
    for item in data:
        for key in ("robot_joint_names", "tactile_pad_names"):
            assert item[2][key] == info[key]
    root, pads, q, hit, x = [np.concatenate([r[i] for r in data]) for i in range(3, 8)]
    seeds = np.repeat([r[1] for r in data], 15)
    phase = np.tile(np.arange(-5, 10), len(data))
    assert x.shape == (len(data)*15, 70)
    names = info["robot_joint_names"]
    dep = [names.index(f"right_{digit}_{i}_joint")
           for digit, i in zip(["thumb", *DIGITS], [3, 4, 2, 2, 2, 2])]
    assert {names[j] for j in dep} == {j.get("name") for j in URDF.findall("joint")
                                        if j.find("mimic") is not None}
    # Compute FK in the hand mount frame so wrist and arm motion cancel out.
    recorded = error_evaluator(info, root, pads, q)
    results = {"nominal_6": recorded(True), "actual_12": recorded(False)}
    assert results["actual_12"][0].max() < .001
    # Only the six unobserved joint angles are predicted. Hand q, qdot, accepted
    # commands and general tactile flags are used. Blocker IDs are for scoring only.
    for label, cols in (("ridge_6", list(range(6))),
                        ("ridge_history", list(range(18)) + list(range(35, 53))),
                        ("ridge_history_tactile", list(range(70)))):
        est = q.copy()
        est[:, dep] = predict(x[:, cols], q[:, dep], seeds)
        results[label] = error_evaluator(info, root, pads, est)(False)

    rows = []
    for stage, mask in (("pre100", (phase < 0)[:, None] & np.ones_like(hit)),
                        ("touch", hit), ("post_no_touch", (phase >= 0)[:, None] & ~hit)):
        for group, ids in (("all_tips", TIP), ("thumb", TIP[:1]), ("index_to_little", TIP[1:])):
            ok = mask[:, ids]
            for label, (mm, deg) in results.items():
                e = mm[:, ids][ok]
                angle = deg[:, ids][ok]
                assert np.isfinite(e).all() and np.isfinite(angle).all()
                rows.append(dict(stage=stage, digits=group, method=label,
                                 scenes=ok.reshape(len(data), -1).any(1).sum(), pad_steps=len(e),
                                 median_mm=np.median(e), p95_mm=np.percentile(e, 95), max_mm=e.max(),
                                 over_10_mm=(e > 10).sum(), median_deg=np.median(angle),
                                 p95_deg=np.percentile(angle, 95)))
    return rows


if __name__ == "__main__":
    rows = evaluate()
    with (OUT / "hand_pose_fk.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["stage"] == "touch":
            print(row["digits"], row["method"], row["pad_steps"], row["median_mm"], row["p95_mm"])
