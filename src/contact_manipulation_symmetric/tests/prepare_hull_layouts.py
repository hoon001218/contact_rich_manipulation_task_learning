"""CPU-only clearance inputs from both complete symmetric scene generators.

The fixed schedules preserve the original two-object warm-up (36 steps/iteration,
400 steps/shared scene). Neither physics, sensors nor IK are started.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from test_mdp import task
from contact_manipulation_symmetric.mdp import curriculums as cur

BASE = Path(__file__).resolve().parents[3] / "outputs/contact_manipulation_symmetric"


def scenes(assets, mode, seed, count):
    cfg = SimpleNamespace(
        scene_layout_mode=mode, seed=seed, curriculum=SimpleNamespace(), layout_spawn_height_offset=.001,
        spawn_rules=task.SpawnRules(**(assets["rules"] | {"spawn_height_offset": .0001})),
        layout_curriculum_start_iteration=5000, layout_curriculum_end_iteration=15000,
        layout_two_object_warmup_iterations=5000, layout_curriculum_start_weights=cur.TWO_OBJECT_RAMP_WEIGHTS,
        layout_curriculum_end_weights=cur.EQUAL_LAYOUT_WEIGHTS,
    )
    cur.prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36), completed_iterations=0, training=False)
    env = SimpleNamespace(cfg=cfg, spawn_rules=cfg.spawn_rules)
    geometries = tuple(task.ObjectGeometry(
        name=g["name"], asset_name=g["asset_name"], lower=tuple(g["lower"]), upper=tuple(g["upper"]),
        collision_footprint_vertices=tuple(map(tuple, g["collision_footprint_vertices"])),
        visual_footprint_vertices=tuple(map(tuple, g["visual_footprint_vertices"]))) for g in assets["geometries"])
    start, end = (5000, 15000) if mode == "main" else (10000, 45000)
    for stage, lo, hi in (("warmup", 0, start), ("ramp", start, end), ("full", end, 90000)):
        for generation in np.linspace(lo*36//400, hi*36//400 - 1, count, dtype=int):
            env.common_step_counter = int(generation) * 400
            params = dict(start_step=start*36, end_step=end*36, resume_steps=0)
            if mode == "main":
                cur.scene_layout_curriculum(env, None, **params, warmup_steps=start*36)
            else:
                cur.scene_object_count_curriculum(env, None, **params, final_min=15, final_max=25)
            rules, kwargs = cur.scene_sampling_parameters(env, int(generation))
            sample = task.sample_sequential_scene(geometries, rules, seed=task._episode_seed(seed, 0, generation),
                                                   **kwargs)
            yield f"{mode}_{stage}", generation, sample
        print(mode, stage, count, flush=True)


def prepare(assets_path, output, seed, count):
    if not 1 <= count <= 450:
        raise ValueError("Choose 1–450 distinct shared scenes per stage.")
    assets = json.loads(assets_path.read_text())
    objects = assets["geometries"]
    if len(objects) != 80:
        raise ValueError("Expected the symmetric 80-object catalogue.")
    lower, upper = (torch.tensor([g[key] for g in objects], dtype=torch.float32) for key in ("lower", "upper"))
    # Match ObjectSpec in config/ur5e/scene.py, including the YCB upright correction.
    ycb = (math.sqrt(.5), -math.sqrt(.5), 0., 0.)
    upright = lower.new_tensor([ycb if g["asset_name"].startswith("ycb_") else (1., 0., 0., 0.) for g in objects])
    groups, generations, samples = zip(*(entry for mode in ("main", "rollback")
                                         for entry in scenes(assets, mode, seed, count)))
    states, _, _ = task.pack_episode_states(lower.new_zeros((80, 13)), samples, lower, upper, upright,
                                             max_objects=assets["rules"]["max_objects"])
    ids = torch.tensor([s.blocker_id for s in samples])
    center = (lower + upper) * .5
    signs = lower.new_tensor(list(np.ndindex(2, 2, 2))) * 2 - 1
    local = center[:, None] + .5 * (upper - lower)[:, None] * signs
    pose = states[torch.arange(len(samples)), ids, :7]
    _, corners, _ = task.object_geometry(pose, center[ids], local[ids], upright[ids])
    bounds = lower.new_tensor([*assets["rules"]["x_range"], *assets["rules"]["y_range"]])
    regions = lower.new_tensor([s.access_region for s in samples])
    access = task.evaluation_access_region(regions, bounds.expand_as(regions), to_back_wall=True)
    torch.testing.assert_close(access[:, 0], bounds[0].expand(len(samples)), atol=0., rtol=0.)
    torch.testing.assert_close(access[:, 1:], regions[:, 1:], atol=0., rtol=0.)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, corners=corners.numpy(), region=access.numpy(), group=groups,
                        seed=np.full(len(samples), seed), scene=generations,
                        blocker=[objects[s.blocker_id]["asset_name"] for s in samples],
                        object_count=[len(s.active_ids) for s in samples])
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=BASE / "layout_curriculum/layout_assets.json")
    parser.add_argument("--output", type=Path, default=BASE / "hull_validation/layouts.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=360)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.assets, args.output, args.seed, args.count)
