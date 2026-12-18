"""Offline training command bounds and archived first-touch timing.

Argument: TensorBoard scalar JSON for 2026-12-17_21-42-03, keyed by tag.
Use the h5py environment for the archived playback. No simulator is imported.
"""
import argparse
import csv
import json
from statistics import fmean, median

import h5py
import numpy as np

from grasp_costs import HERE, ROOT, read


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training(path):
    with open(path) as f:
        data = {k: {i: x for _, i, x in xs} for k, xs in json.load(f).items()}
    groups = {"thumb1": ["thumb_1"], "thumb2": ["thumb_2"],
              "fingers": ["index_1", "middle_1", "ring_1", "little_1"]}
    scalar = ["Reset/scene_object_count", "Train/mean_episode_length",
              "Episode_Reward/blocker_contact_hold", "Episode_Reward/blocker_distance",
              "Episode_Reward/blocker_normal_alignment", "Episode_Reward/object_collision",
              "Episode_Reward/target_collision", "Episode_Termination/hand_velocity",
              "Episode_Reward/clearance", "Episode_Reward/blocker_relocation"]
    tags = ("Action/Applied/Mean/", "Action/Applied/RMS/", "Action/PolicyRaw/Mean/")
    names = [k + "right_" + j + "_joint" for k in tags for ids in groups.values() for j in ids]
    common = sorted(set.intersection(*(set(data[k]) for k in scalar + names)))
    result = []
    for start, stop in [(0, 199), (200, 599), (600, 1499), (1500, 2499), (2500, 3499),
                        (3500, 4999), (5000, 6499), (6500, 7999), (8000, 9999),
                        (10000, 12562), (12563, 13562)]:
        it = [i for i in common if start <= i <= stop]
        row = dict(start=start, stop=stop, first=it[0], last=it[-1], n=len(it))
        for k in scalar:
            row[k.split("/")[-1]] = fmean(data[k][i] for i in it)
        for name, joints in groups.items():
            def values(prefix):
                return [data[prefix + "right_" + j + "_joint"][i] for i in it for j in joints]

            m = fmean(values(tags[0]))
            q = fmean(x*x for x in values(tags[1]))
            assert m*m <= q + 1e-6 and q <= 4.000001
            row[name + "_raw"] = fmean(values(tags[2]))
            row[name + "_mean"] = m
            row[name + "_rms"] = q**0.5
            # (a²+2a)/8 <= I(a>0) <= 1-(a²-2a)/8 when |a| <= 2.
            row[name + "_positive_min_pct"] = 100*max(0, (q+2*m)/8)
            row[name + "_positive_max_pct"] = 100*min(1, 1-(q-2*m)/8)
        result.append(row)
    save("grasp_rollouts.csv", result)


def playback():
    scenes = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    chosen = read(HERE / "contact_pairs.csv")
    rows = []
    for rec in sorted({key[0] for key in chosen}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["step_dt_s"] == .02
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            actions = f["accepted_action"][:]
            pads = f["tactile_blocker_contact"][:].sum(axis=1)
            episode = f["episode_index"][:]
            scene = f["scene_generation"][:]
            for key, r in chosen.items():
                if key[0] != rec:
                    continue
                idx = (int(key[1]) - int(scene[0])) * meta["steps_per_scene"]
                idx += round(float(scenes[key]["first_contact_s"])/.02) - 1
                sl = slice(idx-5, idx+10)
                assert (scene[sl] == int(key[1])).all() and (episode[sl] == episode[idx]).all()
                assert (pads[idx-5:idx] == 0).all() and pads[idx] == int(r["start"])
                assert max(pads[idx:idx+10]) == int(r["peak"])
                cmd = actions[sl, 6:12]
                assert np.isclose(cmd[0, 2:].mean(), float(r["pre100_action"]))
                close = np.flatnonzero(cmd[:, 1] > 0)
                rows.append(dict(peak=int(r["peak"]), first=int(r["start"]),
                                 early=(cmd[0, 2:] == 2).all(), late=(cmd[-1, 2:] == 2).all(),
                                 thumb2_pre=cmd[0, 1] > 0, thumb2_at=cmd[5, 1] > 0,
                                 thumb2_post=(cmd[5:, 1] > 0).any(),
                                 t2=int(close[0]-5)*20 if len(close) else None, t5=r["first5_ms"]))
    assert len(rows) == 187
    result = []
    for lo, hi in [(1, 2), (3, 4), (5, 17)]:
        g = [r for r in rows if lo <= r["peak"] <= hi]
        times = [r["t2"] for r in g if r["t2"] is not None]
        result.append(dict(peak=f"{lo}-{hi}", n=len(g), four_plus2_minus100=sum(r["early"] for r in g),
                           four_plus2_plus180=sum(r["late"] for r in g),
                           thumb2_pos_minus100=sum(r["thumb2_pre"] for r in g),
                           thumb2_pos_at_touch=sum(r["thumb2_at"] for r in g),
                           thumb2_pos_any_0_180=sum(r["thumb2_post"] for r in g),
                           thumb2_pos_any_minus100_180=len(times),
                           median_first_thumb2_pos_ms=median(times) if times else "",
                           thumb2_pos_before_five=sum(r["t2"] is not None and r["t2"] < int(r["t5"])
                                                      for r in g) if lo == 5 else ""))
    save("grasp_playback_timing.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scalar_json")
    training(parser.parse_args().scalar_json)
    playback()
