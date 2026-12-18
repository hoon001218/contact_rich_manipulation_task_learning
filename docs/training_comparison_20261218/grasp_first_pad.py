"""Group archived single-pad first touches by pad and pre-touch commands."""
import csv
import json

import h5py
import numpy as np

from grasp_costs import HERE, ROOT, read


def classify(name):
    if name == "right_plam_force_sensor":
        return "palm"
    digit = name.split("_")[1]
    tip = 4 if digit == "thumb" else 3
    return ("thumb" if digit == "thumb" else "other") + (
        "_tip" if name.endswith(f"_{tip}") else "_inner"
    )


def collect():
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    pairs = read(HERE / "contact_pairs.csv")
    rows = []
    for recording in sorted({rec for rec, _ in pairs}):
        meta = json.loads((ROOT / recording / "metadata.json").read_text())
        assert meta["step_dt_s"] == .02
        names = meta["telemetry"]["tactile_pad_names"]
        with h5py.File(ROOT / recording / "telemetry.h5", "r") as f:
            first_scene = int(f["scene_generation"][0])
            for key, r in pairs.items():
                if key[0] != recording or int(r["start"]) != 1:
                    continue
                i = (int(key[1]) - first_scene) * meta["steps_per_scene"]
                i += round(float(stages[key]["first_contact_s"]) / .02) - 1
                assert (f["episode_index"][i-5:i+10] == f["episode_index"][i]).all()
                pads = f["tactile_blocker_contact"][i:i+10].astype(bool)
                assert pads.sum(-1).max() == int(r["peak"])
                pad, = np.flatnonzero(pads[0])
                cmd = f["accepted_action"][i-5, 8:12]
                assert np.isclose(cmd.mean(), float(r["pre100_action"]))
                posture = "flex" if (cmd == 2).all() else "extend" if (cmd == -2).all() else "mixed"
                rows.append(dict(recording=key[0], scene=key[1], first_pad=names[pad],
                                 group=classify(names[pad]), command_minus100ms=posture,
                                 peak5=int(int(r["peak"]) >= 5), opposed_pair_held=int(int(r["same120"]) > 0)))
    assert len(rows) == 163
    return rows


if __name__ == "__main__":
    rows = collect()
    with (HERE / "grasp_first_pad.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
