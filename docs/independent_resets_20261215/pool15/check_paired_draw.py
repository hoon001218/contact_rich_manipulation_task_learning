"""Optional paired-seed test. Keep the 50-body type draw unless fewer than five kinds were requested."""
from __future__ import annotations

import json
import random
from collections import Counter

from check_capacity import CATALOG, LayoutGeometryCache, NAMES, SCENE_LAYOUTS_BY_DIFFICULTY, m, write_rows


class PairedRandom(random.Random):
    def randint(self, low, high):
        # The placement sampler calls randint for total count, then type count.
        if (low, high) == (5, 10):
            legacy = super().randint(4, 10)
            if legacy >= low:
                return legacy
        return super().randint(low, high)


def main():
    data = json.loads(CATALOG.read_text())
    geometries = {n: tuple(m.ObjectGeometry(**g) for i, g in enumerate(data["geometries"]) if i % 8 < n)
                  for n in (4, 5)}
    caches = {n: LayoutGeometryCache() for n in (4, 5)}
    rules = m.SpawnRules(**{**data["rules"], "max_objects": 15, "min_objects": 15, "min_asset_types": 4})
    rows = []
    for env in range(1024):
        seed = m._episode_seed(42, env, 0)
        draw = random.Random(f"scene-layout/42/{seed}")
        difficulty = draw.choices(range(3), weights=(1 / 3,) * 3, k=1)[0]
        near_status, far_status = draw.choice(SCENE_LAYOUTS_BY_DIFFICULTY[difficulty])
        layout = draw.choice((-1, 1)), near_status, far_status
        scenes = {}
        for n in (5, 4):
            s = m.sample_sequential_scene(geometries[n], rules, seed=seed, layout=layout,
                                          rng=PairedRandom(seed) if n == 4 else random.Random(seed),
                                          geometry_cache=caches[n])
            scenes[n] = tuple((k // n, k % n, s.positions[k], s.yaws[k]) for k in s.active_ids)
        rows.append(dict(env=env, difficulty=NAMES[difficulty], count_50=len(scenes[5]),
                         count_40=len(scenes[4]), same_geometry=int(scenes[5] == scenes[4]),
                         max_copies_50=max(Counter(v[0] for v in scenes[5]).values())))
    write_rows("paired_draw.csv", rows)
    print("Same placements", sum(r["same_geometry"] for r in rows))
    print("Full placements", sum(r["count_40"] == 15 for r in rows))


if __name__ == "__main__":
    main()
