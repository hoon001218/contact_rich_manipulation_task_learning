"""CPU-only comparison of the real full-density sampler, by seed and pool."""
from __future__ import annotations

import csv
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from contact_manipulation_symmetric.placement import sampling as m
from contact_manipulation_symmetric.placement.layout_generator import LayoutGeometryCache
from contact_manipulation_symmetric.placement.rules import SCENE_LAYOUTS_BY_DIFFICULTY

OUTPUT = Path(__file__).parent
CATALOG = Path("outputs/contact_manipulation_symmetric/layout_curriculum/layout_assets.json")
NATIVE = Path("outputs/pool_capacity_20261215")
NAMES = ("easy", "medium", "hard")


def write_rows(filename, rows):
    with (OUTPUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sample(geometries, rules, seed, cache):
    rng = random.Random(f"scene-layout/42/{seed}")
    difficulty = rng.choices(range(3), weights=(1 / 3,) * 3, k=1)[0]
    a, b = rng.choice(SCENE_LAYOUTS_BY_DIFFICULTY[difficulty])
    near = rng.choice((-1, 1))
    s = m.sample_sequential_scene(
        geometries, rules, seed=seed, layout=(near, a, b), geometry_cache=cache
    )
    cert = s.parameter_certificate
    assert cert["requested_count"] == 15 and cert["layout_difficulty"] == difficulty
    counts = Counter(geometries[k].asset_name for k in s.active_ids)
    assert counts[cert["target_asset"]] == 1
    return s, counts


def measure(copies, data):
    catalog = tuple(m.ObjectGeometry(**g) for i, g in enumerate(data["geometries"]) if i % 8 < copies)
    assert len(catalog) == 10 * copies
    rules = m.SpawnRules(**{**data["rules"], "max_objects": 15, "min_objects": 15, "min_asset_types": 4})
    cache = LayoutGeometryCache()
    records = []
    key = "current" if copies == 5 else "proposed"
    path = NATIVE / f"{key}.initial.npz"
    first_scene = dict(np.load(path)) if path.is_file() else None
    for i in range(1024):
        seed = m._episode_seed(42, i, 0)
        s, counts = sample(catalog, rules, seed, cache)
        cert = s.parameter_certificate
        assert max(counts.values()) <= copies
        ids = [10 * (j // copies) + (j % copies) for j in s.active_ids]
        row = dict(
            env=i, seed=seed, difficulty=NAMES[cert["layout_difficulty"]],
            near=cert["layout_near_side"], near_status=cert["layout_near_status"], far_status=cert["layout_far_status"],
            target=cert["target_asset"], blocker=cert["blocker_asset"],
            requested=cert["requested_count"], actual=len(s.active_ids), selected_types=len(cert["selected_types"]),
            actual_types=len(counts), max_copies=max(counts.values()), stop_reason=cert["background_stop_reason"] or "",
            counts=" ".join(f"{name}={count}" for name, count in sorted(counts.items())),
            layout=tuple((slot, s.positions[k], s.yaws[k]) for slot, k in zip(ids, s.active_ids)),
            access=s.access_region,
        )
        if first_scene is not None:
            row["native_ids_match"] = int(list(first_scene["slots"][i]) == ids + [-1] * (15 - len(ids)))
            row["native_count"] = int(np.sum(first_scene["slots"][i] >= 0))
            assert first_scene["seeds"][i] == seed
        records.append(row)
    return records


def main():
    data = json.loads(CATALOG.read_text())
    paired, summary = [], []
    rows_50, rows_40 = [measure(copies, data) for copies in (5, 4)]
    for key, rows in ((50, rows_50), (40, rows_40)):
        for group in ("all", *NAMES):
            subset = [r for r in rows if group == "all" or group == r["difficulty"]]
            n = len(subset)
            counts = Counter(r["actual"] for r in subset)
            types = Counter(r["actual_types"] for r in subset)
            summary.append(dict(
                pool=key, difficulty=group, n=n, full=counts[15], full_pct=100 * counts[15] / n,
                mean_count=statistics.mean(r["actual"] for r in subset), min_count=min(counts),
                mean_types=statistics.mean(r["actual_types"] for r in subset),
                max_copies_gt4=sum(r["max_copies"] > 4 for r in subset),
                **{f"n_{i}": counts[i] for i in range(15, 6, -1)},
                **{f"types_{i}": types[i] for i in range(4, 11)}
            ))
        print(key, "stop reasons", Counter(r["stop_reason"] for r in rows))
        if "native_count" in rows[0]:
            print(key, "native matches", sum(r["native_ids_match"] for r in rows),
                  "native count", Counter(r["native_count"] for r in rows))
    for a, b in zip(rows_50, rows_40):
        common = ("env", "seed", "difficulty", "near", "near_status", "far_status", "requested")
        assert all(a[k] == b[k] for k in common)
        record = {k: a[k] for k in common}
        for key, row in ((50, a), (40, b)):
            record.update({f"{k}_{key}": v for k, v in row.items() if k not in common + ("layout", "access")})
        record.update(same_geometry=int(a["layout"] == b["layout"]), same_access=int(a["access"] == b["access"]))
        paired.append(record)
    write_rows("paired.csv", paired)
    write_rows("summary.csv", summary)
    print("15 objects before/after", Counter((x["actual_50"] == 15, x["actual_40"] == 15) for x in paired))
    print("Below 15 by difficulty", Counter(x["difficulty"] for x in paired if x["actual_40"] < 15))
    print("Equal layouts", sum(x["same_geometry"] for x in paired), "same access", sum(x["same_access"] for x in paired))


if __name__ == "__main__":
    main()
