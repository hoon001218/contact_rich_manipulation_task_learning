"""Re-score archived model_88700 successes through first clearance, on CPU."""

import csv
import json
from collections import defaultdict
from itertools import groupby

import h5py
import numpy as np

from wrap_gate import ROOT, OUT, lag, write


def rows():
    contact = defaultdict(dict)
    with (OUT / "contact.csv").open() as file:
        for row in csv.DictReader(file):
            contact[row["recording"], row["scene"]][int(row["step"])] = row
    with (ROOT / "evaluation_discussion/displacement_phase_scenes.csv").open() as file:
        wins = {(r["recording"], r["scene"]): r for r in csv.DictReader(file)}
    assert wins.keys() == contact.keys()
    for recording, keys in groupby(sorted(wins), key=lambda key: key[0]):
        metadata = json.loads((ROOT / recording / "metadata.json").read_text())
        telemetry = metadata["telemetry"]
        assert metadata["step_dt_s"] == .02 and telemetry["tactile_threshold_N"] == .01
        parts = [name.split("_")[1] for name in telemetry["tactile_pad_names"]]
        assert parts[1:5] == ["thumb"] * 4 and set(parts[5:]) == {"index", "middle", "ring", "little"}
        ids = [telemetry["robot_joint_names"].index(f"right_thumb_{j}_joint") for j in range(1, 5)]
        with h5py.File(ROOT / recording / "telemetry.h5") as f:
            origin = int(f["scene_generation"][0])
            for key in keys:
                win, frames = wins[key], contact[key]
                base = (int(key[1]) - origin) * metadata["steps_per_scene"]
                sl = slice(base + int(win["episode_start_frame"]), base + int(win["arrival_frame"]) + 1)
                assert (f["scene_generation"][sl] == int(key[1])).all()
                assert np.unique(f["episode_index"][sl]).size == 1 and f["episode_step"][sl.start] == 1
                assert f["tactile_blocker_valid"][sl].all()
                touch = f["tactile_blocker_contact"][sl].astype(bool)
                force = f["tactile_blocker_force_w"][sl, :, :2].astype(float)
                assert np.isfinite(force).all()
                count = touch.sum(1)
                assert set(np.flatnonzero(count)) == frames.keys()
                first = min(frames)
                fill = np.zeros(len(count))
                for t, row in frames.items():
                    assert int(row["n"]) == count[t] and int(row["thumb"]) == touch[t, 1:5].any()
                    fill[t] = float(row["hand_fill"])
                mag = np.linalg.norm(force, axis=-1)
                direction = force / np.maximum(mag[:, :, None], 1.e-10)
                pair = touch[:, 1:5, None] & touch[:, None, 5:]
                cosine = direction[:, 1:5] @ direction[:, 5:].transpose(0, 2, 1)
                opposition = (pair & (mag[:, 1:5, None] >= .1) & (mag[:, None, 5:] >= .1)
                              & (cosine <= -.5)).any((1, 2))
                gate = (count >= 3) & (fill >= .30)
                joint = f["robot_joint_position"][sl][:, ids]
                target = f["robot_joint_position_target"][sl][:, ids]
                assert np.isfinite(joint).all() and np.isfinite(target).all()
                summary = dict(recording=recording, scene=key[1], seed=win["seed"], asset=frames[first]["asset"],
                               frames=len(count), first_contact_step=first, max_contact_fill=fill.max(),
                               thumb_contact_steps=int(touch[:, 1:5].any(1).sum()))
                for name, mask in (("gate", gate), ("gate_thumb_finger", gate & pair.any((1, 2))),
                                   ("gate_opposed", gate & opposition), ("opposed", opposition)):
                    active = np.flatnonzero(mask & lag(mask))
                    summary[name + "_intervals"] = len(active)
                    summary[name + "_first_end"] = int(active[0]) if len(active) else ""
                # Native target buffers, not raw network outputs. Check the actual
                # actuator angles separately, including the two coupled links.
                assert first >= 5
                closing = np.flatnonzero(target[:, 1] > .58)
                summary["thumb2_first_closing_ms_from_contact"] = (int(closing[0]) - first) * 20 if len(closing) else ""
                for j in range(2):
                    prefix = f"thumb{j + 1}_"
                    summary[prefix + "target_min"] = target[:, j].min()
                    summary[prefix + "target_max"] = target[:, j].max()
                    for name, idx in (("first_step", 0), ("before_100ms", first-5), ("contact", first), ("arrival", -1)):
                        summary[prefix + "target_at_" + name] = target[idx, j]
                        summary[prefix + "angle_at_" + name] = joint[idx, j]
                summary["thumb3_angle_at_arrival"] = joint[-1, 2]
                summary["thumb4_angle_at_arrival"] = joint[-1, 3]
                yield summary


if __name__ == "__main__":
    scenes = list(rows())
    write("thumb_support_scenes.csv", scenes)
    for name in ["all", *sorted({r["asset"] for r in scenes})]:
        group = [r for r in scenes if name == "all" or r["asset"] == name]
        print(name, len(group), *(sum(r[key + "_intervals"] > 0 for r in group)
                                  for key in ("gate", "gate_thumb_finger", "gate_opposed", "opposed")))
