"""Is previous tip position informative given two existing robot samples?
Use the model_88700 archive only. No policy training or simulation.
"""
import csv
import json

import h5py
import numpy as np

from hand_pose_fk import DIGITS, OUT, ROOT, TIP, act, pad_offsets, read, rot


def windows():
    subset = read(OUT.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    for recording in sorted({k[0] for k in subset}):
        meta = json.loads((ROOT / recording / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        offsets = pad_offsets(tuple(info["tactile_pad_names"]))[TIP]
        names = info["robot_joint_names"]
        main = [names.index(f"right_{d}_{j}_joint") for d, j in zip(["thumb", *DIGITS], [1, 2, 1, 1, 1, 1])]
        active = list(range(6)) + main
        hidden = [names.index(f"right_{d}_{j}_joint") for d, j in zip(["thumb", *DIGITS], [3, 4, 2, 2, 2, 2])]
        assert sorted(active + hidden) == list(range(18))
        with h5py.File(ROOT / recording / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for key, row in subset.items():
                if key[0] != recording:
                    continue
                base = (int(key[1]) - origin) * meta["steps_per_scene"]
                touch = base + round(float(stages[key]["first_contact_s"]) / .02) - 1
                sl = slice(touch-6, touch+10)
                assert (f["scene_generation"][sl] == int(key[1])).all()
                assert (f["episode_index"][sl] == f["episode_index"][touch]).all()
                assert f["tactile_blocker_valid"][sl].all() and f["tactile_valid"][sl].all()
                contact = f["tactile_blocker_contact"][sl].astype(bool)
                assert not contact[:6].any() and contact[6].any()
                tips = f["tactile_pad_pose_w"][sl][:, TIP].astype(float)
                tip_w = tips[:, :, :3] + np.stack([rot(tips[:, i]) @ v for i, v in enumerate(offsets)], axis=1)

                def relative(frame):
                    pose = f[frame][sl].astype(float)
                    return act(rot(pose).transpose(0, 2, 1)[:, None], tip_w - pose[:, None, :3])

                xyz = relative("robot_root_pose_w")
                wrist = relative("eef_pose_w")
                vel = f["robot_joint_velocity"][sl].astype(float)
                robot = np.column_stack([f["robot_joint_position"][sl][:, active], vel[:, active],
                                         f["eef_pose_b"][sl], f["ft_compensated_observation_sensor"][sl],
                                         f["tactile_contact"][sl], f["accepted_action"][sl]])
                assert robot.shape == (16, 66) and np.isfinite(robot).all()
                # t = -100 to +160 ms. Reserve one frame at either end for t-1 and t+1.
                yield (int(row["seed"]), np.c_[robot[1:-1], robot[:-2]], xyz[1:-1].reshape(14, 15),
                       xyz[:-2].reshape(14, 15), vel[1:-1][:, hidden], np.diff(wrist, axis=0)[1:]*1000,
                       contact[1:-1][:, TIP], wrist[1:-1].reshape(14, 15), wrist[:-2].reshape(14, 15))


def predict(obs, y, seed, scheme, strength):
    """Both regularization and fold normalization are fixed before scoring."""
    groups = seed if scheme == "by_seed" else (seed == 42)
    estimate = np.empty_like(y)
    for group in np.unique(groups):
        test = groups == group
        train = obs[~test]
        z = (obs - train.mean(0)) / np.maximum(1.e-5, train.std(0))
        a = z[~test]
        mu = y[~test].mean(0)
        beta = np.linalg.solve(a.T @ a + strength * np.eye(a.shape[1]), a.T @ (y[~test] - mu))
        estimate[test] = z[test] @ beta + mu
    return estimate


def compare():
    data = list(windows())
    assert len(data) == 187
    seed = np.repeat([r[0] for r in data], 14)
    stage = np.tile(np.arange(-5, 9), len(data))
    x, now, prev, qd, delta, hit, hand, old_hand = [np.concatenate([r[i] for r in data]) for i in range(1, 9)]
    for variant, obs in (("robot_only", x), ("current", np.c_[x, now]),
                         ("current_previous", np.c_[x, now, prev]),
                         ("current_base_delta", np.c_[x, now, now-prev]),
                         ("current_base_current_wrist", np.c_[x, now, hand]),
                         ("current_base_wrist_delta", np.c_[x, now, hand-old_hand])):
        # Cross-validation by seed. Scene ground truth and future actions are not input.
        for scheme, strength in (("two_folds", 1.), ("by_seed", 1.), ("two_folds", .01), ("two_folds", 10.)):
            target = np.c_[qd, delta.reshape(len(seed), -1)]
            residual = predict(obs, target, seed, scheme, strength) - target
            sq_vel = np.square(residual[:, :6])
            err = np.linalg.norm(residual[:, 6:].reshape(delta.shape), axis=2)
            for label, mask in (("approach", stage < 0), ("from_first_contact", stage >= 0),
                                ("all", stage >= -5)):
                yield dict(variant=variant, scheme=scheme, ridge=strength, phase=label, count=mask.sum(),
                           hidden_velocity_rmse_rad_s=np.sqrt(sq_vel[mask].mean()),
                           next_wrist_relative_tip_mae_mm=err[mask].mean(),
                           next_wrist_relative_tip_p95_mm=np.percentile(err[mask], 95),
                           next_movement_mm=np.linalg.norm(delta[mask], axis=-1).mean(),
                           in_contact_n=hit[mask].sum(),
                           in_contact_error_mm=err[mask][hit[mask]].mean() if hit[mask].any() else "")


if __name__ == "__main__":
    rows = list(compare())
    with (OUT / "tip_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["phase"] == "from_first_contact":
            print(row["variant"], row["scheme"], row["ridge"], round(row["hidden_velocity_rmse_rad_s"],4),
                  round(row["next_wrist_relative_tip_mae_mm"],4), round(row["in_contact_error_mm"],4))
