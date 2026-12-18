"""Read archived model_88700 telemetry with h5py and numpy, then write grasp_costs.csv.

For each eligible scene use its first QC-approved Blocker touch as t = 0.
Group on the four non-thumb commands at -100 ms. Windows are [-100, 0)
and [0, 200) ms within one episode. Report means of integrated rewards,
without dividing by episode duration. The groups contain different scenes.

For the independent overspeed diagnostic, count scenes with at least one arm
overspeed termination before the first raw Blocker touch across retries,
stopping at success or recording end. Include all attempts in this count,
even those excluded from QC. This cannot identify intended finger posture.
"""

import csv
import json
from pathlib import Path
from statistics import mean, median

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview"
FINGERS = ("index", "middle", "ring", "little")


def read(path):
    with path.open() as f:
        return {(r["recording"], r["scene"]): r for r in csv.DictReader(f)}


def collect():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    pairs = read(HERE / "contact_pairs.csv")
    assert len(stages) == 324 and len(pairs) == 187
    rows = []
    for rec in sorted({k[0] for k in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        info = meta["telemetry"]
        oc, hold = [info["reward_term_names"].index(t) for t in ("object_collision", "blocker_contact_hold")]
        finger_ids = [info["robot_joint_names"].index(f"right_{name}_1_joint") for name in FINGERS]
        size = meta["steps_per_scene"]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            generation = f["scene_generation"][:]
            episode = f["episode_index"][:]
            contacts = f["tactile_blocker_contact"][:].sum(axis=1)
            valid = f["tactile_blocker_valid"][:].all(axis=1)
            speed = f["termination_terms"][:, info["termination_term_names"].index("hand_velocity")]
            rewards = f["reward_contributions"][:].astype(float)
            for key, s in stages.items():
                if key[0] != rec:
                    continue
                first = (int(key[1]) - int(generation[0])) * size
                stop = first + size
                assert first >= 0 and stop <= len(generation) and (generation[first:stop] == int(key[1])).all()
                end = first + int(s["arrival_frame"]) + 1 if s["arrival_frame"] else stop
                touch = np.flatnonzero(contacts[first:end] > 0)
                raw = first + int(touch[0]) if len(touch) else end
                row = dict(touched=int(raw < end), overspeed=int(speed[first:raw].any()),
                           near=s["near_side"], action=None)
                rows.append(row)
                if key not in pairs:
                    continue
                p = pairs[key]
                assert s["first_touch_window"] == "eligible"
                onset = first + round(float(s["first_contact_s"]) / .02) - 1
                pre, post = slice(onset - 5, onset), slice(onset, onset + 10)
                span = slice(pre.start, post.stop)
                assert first <= pre.start and post.stop <= end
                assert valid[span].all() and (episode[span] == episode[onset]).all()
                assert not contacts[pre].any() and contacts[onset] == int(p["start"])
                assert contacts[post].max() == int(p["peak"])
                assert np.isclose(rewards[post, hold].sum(), float(p["hold"]))
                if contacts[onset] != 1:
                    continue
                # Archived env.yaml orders actions 8:12 as index, middle, ring, little.
                command = f["accepted_action"][pre.start, 8:12]
                assert np.isclose(command.mean(), float(p["pre100_action"]))
                if not (np.all(command == 2) or np.all(command == -2)):
                    continue
                target = f["robot_joint_position_target"][pre.start][finger_ids]
                assert np.allclose(target, 1.3615918 if command[0] > 0 else 0.0, atol=1.e-5)
                row.update(action=int(command[0]), five=int(contacts[post].max() >= 5),
                           pre=rewards[pre, oc].sum(), post=rewards[post, oc].sum(),
                           total=rewards[span, oc].sum(), hold=rewards[post, hold].sum(),
                           angle=f["robot_joint_position"][onset][finger_ids].mean())
    assert len(rows) == len(stages)
    return rows


def summarize(rows, group, side="all"):
    result = dict(group=group, near_side=side, scenes=len(rows),
                  scenes_raw_touch=sum(r["touched"] for r in rows),
                  scenes_arm_termination_before_raw_touch_or_end=sum(r["overspeed"] for r in rows))
    if group != "all_scenes":
        result.update(action_pre100=rows[0]["action"], five_pads_in_200ms=sum(r["five"] for r in rows),
                      median_angle_at_touch_rad=median(float(r["angle"]) for r in rows),
                      mean_object_collision_pre100=mean(r["pre"] for r in rows),
                      mean_object_collision_post200=mean(r["post"] for r in rows),
                      mean_object_collision_combined=mean(r["total"] for r in rows),
                      mean_contact_hold_post200=mean(r["hold"] for r in rows))
    return result


if __name__ == "__main__":
    rows = collect()
    output = []
    for side in ("all", "left", "right"):
        for command, label in ((2, "flex"), (-2, "extend")):
            selected = [r for r in rows if r["action"] == command and (side == "all" or r["near"] == side)]
            output.append(summarize(selected, label, side))
    output.append(summarize(rows, "all_scenes"))
    with (HERE / "grasp_costs.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
