"""CPU check of initial XY clearances. Run with PYTHONPATH=src/contact_manipulation_symmetric."""
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit

from contact_manipulation_symmetric.placement import sampling as m
from contact_manipulation_symmetric.placement.layout_generator import HAND_APPROACH_WIDTH_METERS, LayoutGeometryCache


@njit
def vertex_edge_sq(a, b):
    best = np.inf
    for i in range(len(b)):
        x, y = b[i, 0], b[i, 1]
        dx, dy = b[i-1, 0]-x, b[i-1, 1]-y
        inv = 1.0 / max(dx*dx + dy*dy, 1e-24)
        for j in range(len(a)):
            u, v = a[j, 0]-x, a[j, 1]-y
            t = max(0., min(1., (dx*u+dy*v)*inv))
            best = min(best, (u-dx*t)**2 + (v-dy*t)**2)
    return best


def gap_mm(a, b):
    # The placement sampler already separates the two convex footprints.
    return 1000 * np.sqrt(min(vertex_edge_sq(a, b), vertex_edge_sq(b, a)))


@njit
def foremost_x_in_band(poly, center_y, half_width):
    """Front is +X. Include intersections of polygon edges with the band boundaries."""
    result = -np.inf
    for i in range(len(poly)):
        x, y = poly[i, 0], poly[i, 1]
        x0, y0 = poly[i-1, 0], poly[i-1, 1]
        if abs(y-center_y) <= half_width:
            result = max(result, x)
        for edge in (center_y-half_width, center_y+half_width):
            if min(y, y0) < edge < max(y, y0):
                result = max(result, x0+(x-x0)*(edge-y0)/(y-y0))
    return result


def measure(sample, footprints, iteration, env_id):
    cert = sample.parameter_certificate
    b, t = sample.blocker_id, sample.target_id
    nb = [i for i in sample.active_ids if i not in (b, t)]
    xy = {i: m._sequential_rot(footprints[i], sample.yaws[i]) + sample.positions[i][:2]
          for i in sample.active_ids}
    x, y = sample.positions[b][:2]
    front, back = xy[b][:, 0].max(), xy[b][:, 0].min()
    gaps = {i: gap_mm(xy[b], xy[i]) for i in nb}
    guards = cert["layout_guards"]
    row = dict(iteration=iteration, env=env_id, difficulty=cert["layout_difficulty"],
               near=cert["layout_near_status"], far=cert["layout_far_status"],
               near_side=cert["layout_near_side"], blocker=cert["blocker_asset"],
               target=cert["target_asset"], neighbors=len(nb), guards=len(guards),
               nearest_neighbor_mm=min(gaps.values()), target_gap_mm=gap_mm(xy[b], xy[t]),
               closest_is_guard=int(min(gaps, key=gaps.get) in guards))
    for role, ids in (("neighbor", nb), ("target", [t])):
        extent = max(foremost_x_in_band(xy[i], y, HAND_APPROACH_WIDTH_METERS/2) for i in ids)
        for key, limit in (("front", front), ("center", x), ("back", back),
                           ("back_plus_20mm", back-.02), ("back_plus_50mm", back-.05)):
            row[f"{role}_{key}"] = int(extent >= limit)
    return row


def main():
    root = Path(__file__).resolve().parents[2]
    assets = json.loads((root/"outputs/contact_manipulation_symmetric/layout_curriculum/layout_assets.json").read_text())
    geo = tuple(m.ObjectGeometry(**obj) for i, obj in enumerate(assets["geometries"]) if i % 8 < 4)
    footprints = [np.asarray(g.collision_footprint_vertices) - .5*(np.array(g.lower[:2])+g.upper[:2]) for g in geo]
    rules = m.SpawnRules(**(assets["rules"] | dict(min_objects=15, max_objects=15)))
    # Load just the curriculum without importing the simulator's MDP registry.
    spec = importlib.util.spec_from_file_location("contact_manipulation_symmetric.mdp.curriculums",
                                                Path(m.__file__).parents[1]/"mdp/curriculums.py")
    cur = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cur)
    cfg = SimpleNamespace(seed=42, independent_scene_resets=True, layout_initial_neighbor_range=(5, 7),
                          layout_curriculum_start_weights=(1/3,)*3, layout_curriculum_end_weights=(1/3,)*3)
    env = SimpleNamespace(spawn_rules=rules, cfg=cfg)
    cache = LayoutGeometryCache()
    rows = []
    for step in (0, 15000):
        cur._update_layout_phase(cfg, step, start_step=5000, end_step=15000, warmup_steps=0)
        for i in range(1024):
            seed = m._episode_seed(42, i, 0)
            sr, kw = cur.scene_sampling_parameters(env, seed)
            sample = m.sample_sequential_scene(geo, sr, seed=seed, geometry_cache=cache, **kw)
            rows.append(measure(sample, footprints, step, i))
    with Path(__file__).with_name("clearances.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
