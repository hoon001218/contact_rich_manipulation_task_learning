"""Explore local clutter in the archived model_88700, one observation per scene.

Run with Python 3 from any directory. Uses three existing CSVs, no inference.
All 324 scenes contribute to scenes and touched. Only the 187 first-touch
windows with 10 samples in the same attempt and no early success contribute
to posture and peak counts. Peak5 means >=5 simultaneous pads at least once,
not guaranteed grasping. Flex and extend mean the four non-thumb applied
commands at -100 ms were all +2 or all -2. Other combinations are mixed.

The 125/150/175 mm radii are exploratory. Distances are from initial Blocker
OBB center to neighbor OBB center in XY, not clearances, impacts or costs.
Near side is the closer boundary of the access region, not the exit direction.
Each radius, quadrant, side and count split reuses scenes. Do not sum splits.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = (
    HERE.parents[1] / "test_logs/base_computer/contact_manipulation_symmetric"
    / "2026-11-19_18-49-12/videos/multiview/evaluation_discussion"
)


def rows(path):
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            yield (row["recording"], row["scene"]), row


def summarize(keys, scenes, contacts):
    selected = [contacts[k] for k in keys if k in contacts]
    result = dict(scenes=len(keys), touched=sum(scenes[k]["touched"] == "True" for k in keys),
                  eligible=len(selected), peak5=sum(int(r["peak"]) >= 5 for r in selected))
    gestures = {2: "flex", -2: "extend"}
    for label in ("flex", "extend", "mixed"):
        subset = [r for r in selected if gestures.get(float(r["pre100_action"]), "mixed") == label]
        result[label] = len(subset)
        result[label + "_peak5"] = sum(int(r["peak"]) >= 5 for r in subset)
    return result


def main():
    scenes = dict(rows(SOURCE / "stage_scene_comparisons.csv"))
    contacts = dict(rows(HERE / "contact_pairs.csv"))
    assert len(scenes) == 324 and len(contacts) == 187
    assert set(contacts) == {k for k, s in scenes.items() if s["first_touch_window"] == "eligible"}
    nearest = {side: defaultdict(lambda: math.inf) for side in ("front_right", "front_left")}
    counts = defaultdict(int)
    for key, r in rows(SOURCE / "neighbor_locations_50mm/neighbor_locations.csv"):
        counts[key] += 1  # Target and Blocker are excluded upstream.
        # Same axes as analyze_multiview_neighbor_locations.py. +Y right, +X toward front.
        lateral, depth = float(r["initial_lateral_mm"]), float(r["initial_depth_mm"])
        radius = float(r["initial_radius_mm"])
        assert math.isclose(radius, math.hypot(lateral, depth))
        if depth < 0:
            quadrant = "front_right" if lateral >= 0 else "front_left"
            nearest[quadrant][key] = min(nearest[quadrant][key], radius)
    assert counts == {k: int(s["background_count"]) for k, s in scenes.items()}
    assert min(counts.values()) == 13 and max(counts.values()) == 23

    output = []
    for side in ("all", "left", "right"):
        keys = [k for k, s in scenes.items() if side == "all" or s["near_side"] == side]
        for group, subset in (("13-17", [k for k in keys if counts[k] < 18]),
                              ("18-23", [k for k in keys if counts[k] >= 18])):
            output.append(dict(near_side=side, split="neighbor_count", radius_mm="", group=group,
                               **summarize(subset, scenes, contacts)))
        for quadrant, distances in nearest.items():
            for radius in (125, 150, 175):
                for present in (True, False):
                    subset = [k for k in keys if (distances[k] < radius) == present]
                    output.append(dict(near_side=side, split=quadrant, radius_mm=radius,
                                       group="inside" if present else "none_inside",
                                       **summarize(subset, scenes, contacts)))
    with (HERE / "grasp_neighbors.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
