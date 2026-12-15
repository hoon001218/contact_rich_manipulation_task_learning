"""Time independent resets and render their exact seeded layouts in a separate run.

Run with --enable_cameras to record images, without it for headless profiling.
The seed-counter replay is confined to this benchmark. It never reuses layouts.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from probe_independent_reset import AppLauncher


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(env, ids):
    """Store the active set and actual local poses, including role boxes in XY."""
    import torch
    from contact_manipulation_symmetric.mdp import events

    data, rt = env.task_scene_data, env._episode_reset
    slots = data.object_ids[ids]
    objects = env.scene["object_collection"]
    raw = objects.reshape_view_to_data(objects.root_physx_view.get_transforms())[ids]
    poses = raw[..., [0, 1, 2, 6, 3, 4, 5]]
    poses[..., :3] -= env.scene.env_origins[ids, None]
    roles = torch.stack([data.target_id[ids], data.blocker_id[ids]], dim=-1)
    role_pose = poses[torch.arange(len(ids), device=env.device)[:, None], roles]
    lower, upper = data.lower[roles], data.upper[roles]
    bits = lower.new_tensor([(j >> 2 & 1, j >> 1 & 1, j & 1) for j in range(8)])
    local = lower[..., None, :] + (upper - lower)[..., None, :] * bits
    _, corners, _ = events.object_geometry(role_pose, .5 * (lower + upper), local, data.upright[roles])
    result = []
    for index, seed, pool, pair, pose, box in zip(ids.tolist(), rt.episode_seeds[ids].tolist(),
            slots.tolist(), roles.tolist(), poses.tolist(), corners.tolist()):
        result.append(dict(scene=index+1, env=index, seed=seed, target=rt.specs[pair[0]].asset_name,
            blocker=rt.specs[pair[1]].asset_name, role_ids=pair,
            ids=[k for k in pool if k >= 0], poses=[pose[k] for k in pool if k >= 0], boxes=box))
    return result


def render(env, ids, out):
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, UsdGeom

    env.reset(env_ids=ids)
    scenes = snapshot(env, ids)
    (out / "render.json").write_text(json.dumps(scenes))
    images = out / "top"
    images.mkdir(exist_ok=True)
    rules = env.spawn_rules
    cam = UsdGeom.Camera.Define(env.sim.stage, "/World/SceneAuditTop")
    pose = cam.AddTransformOp()
    cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    cam.CreateHorizontalApertureAttr(10.)
    cam.CreateVerticalApertureAttr(5.)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.0001, rules.ceiling-rules.shelf_top+.06))
    product = rep.create.render_product(cam.GetPath().pathString, (1440, 720))
    reader = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    reader.attach([product.path])
    try:
        for number, (x, y, z) in enumerate(env.scene.env_origins[ids].tolist(), 1):
            x += sum(rules.x_range)/2
            y += sum(rules.y_range)/2
            eye = Gf.Vec3d(x, y, z + rules.ceiling - .005)
            look = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(x, y, z + rules.shelf_top), Gf.Vec3d(-1, 0, 0))
            pose.Set(look.GetInverse())
            for _ in range(20 if number == 1 else 7):
                env.sim.render()
            frame = np.asarray(reader.get_data())
            assert frame.shape[:2] == (720, 1440) and np.std(frame[..., :3]) > 10
            Image.fromarray(frame[..., :3]).save(images / f"scene_{number:02d}.png")
            print("CAPTURE", number, scenes[number-1]["target"], scenes[number-1]["blocker"], flush=True)
    finally:
        reader.detach([product.path])
        product.destroy()


def profile(env, ids, args):
    import random
    import time
    from collections import Counter
    from contextlib import ExitStack
    from unittest.mock import patch

    import torch
    from contact_manipulation_symmetric import initial_free_space
    from contact_manipulation_symmetric.mdp import events
    from contact_manipulation_symmetric.placement import layout_generator, sampling

    rt = env._episode_reset
    workers = rt.workers
    assert workers is not None and not env.sim.has_rtx_sensors()
    saved_counts = rt.reset_counts.clone()
    rng = random.Random(args.seed)
    singles = [ids[i:i+1] for i in range(len(ids))]
    records = []
    profiles = []
    metadata = {}
    trace = Counter()
    stack = []
    layouts = []

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter_ns()

    # Exclude first-use JIT, worker startup and CUDA graph capture.
    for _ in range(3):
        env.reset(env_ids=ids[-1:] + 1)
        env.reset(env_ids=ids + 1)
    rt.reset_counts[ids] = saved_counts[ids]
    # The probe repeats the exact same (run seed, env ID, episode counter)
    # across configurations. Physics, placement and sensing run from scratch.
    def measure(mode, repeat, instrumented):
        rt.workers = None if mode == "serial_batch" else workers
        order = list(range(len(ids))) if mode == "single" else [-1]
        if repeat > 0:
            rng.shuffle(order)
        rt.reset_counts[ids] = saved_counts[ids]
        for index in order:
            group = ids if index < 0 else singles[index]
            trace.clear()
            layouts.clear()
            start = clock()
            env.reset(env_ids=group)
            total = clock() - start
            row = dict(mode=mode, trial=repeat+1, scene=index+1, total_ms=total/1e6)
            if not instrumented:
                records.append(row)
                continue
            assert not stack and total >= sum(trace.values()) and len(layouts) == len(group)
            trace["managers"] += total - sum(trace.values())
            row.update({name + "_ms": trace[name]/1e6 for name in stages})
            diagnostics = env.extras["log"]
            for name in ("search_rounds", "fallback_count", "recovery_count"):
                row[name] = diagnostics.get("Reset/robot_start_" + name)
            profiles.append(row)
            if index >= 0:
                cert = layouts[0].parameter_certificate
                metadata[index+1] = dict(
                    scene=index+1, difficulty=["easy", "medium", "hard"][cert["layout_difficulty"]],
                    near="left" if cert["layout_near_side"] < 0 else "right",
                    near_status=cert["layout_near_status"], far_status=cert["layout_far_status"],
                    guards=len(cert["layout_guards"]), requested=cert["requested_count"],
                    objects=len(layouts[0].active_ids), stop_reason=cert["background_stop_reason"])
        snapshot_now = snapshot(env, ids)
        if reference:
            assert snapshot_now == reference, f"Layout changed during {mode}, repeat {repeat}"
        else:
            reference.extend(snapshot_now)

    def watch(ctx, obj, name, stage, *, cpu=False):
        original = getattr(obj, name)
        stamp = time.perf_counter_ns if cpu else clock

        def timed(*a, **kw):
            # Split the anchor search and its randomized second pass, which
            # calls the same solver. Do not charge a nested function twice.
            label = "random_ik" if stage == "anchor_ik" and "random_ik" in stack else stage
            begin = stamp()
            stack.append(label)
            value = original(*a, **kw)
            duration = stamp() - begin
            stack.pop()
            trace[label] += duration
            if stack:
                trace[stack[-1]] -= duration
            if stage == "layout":
                layouts.extend(value)
            return value

        ctx.enter_context(patch.object(obj, name, timed))

    reference = []
    stages = ["routes", "background", "layout", "packing", "rays", "obb", "free_space", "space_cpu", "vision",
              "relocation", "anchor_ik", "random_ik", "commit", "fk", "scene_other",
              "friction", "mdp", "validation", "geometry", "snapshot", "state", "overlap",
              "obs", "write", "forward", "managers"]
    modes = ["single", "batch", "serial_batch"]
    try:
        for repeat in range(args.repeats):
            for mode in modes[repeat % 3:] + modes[:repeat % 3]:
                measure(mode, repeat, False)
            save_csv(args.output / "raw.csv", records)
            print("BASELINE", repeat+1, flush=True)
        (args.output / "timing.json").write_text(json.dumps(reference))
        with ExitStack() as ctx:
            term = env.event_manager.get_term_cfg
            watch(ctx, term("reset_scene"), "func", "scene_other")
            watch(ctx, term("reset_mdp"), "func", "mdp")
            watch(ctx, term("scene_friction").func, "_randomize_active", "friction")
            watch(ctx, events, "_build_episode_batch", "packing")
            watch(ctx, events, "_sample_independent_layouts", "layout")
            watch(ctx, layout_generator, "populate_layout", "routes", cpu=True)
            watch(ctx, sampling.SequentialSceneGenerator, "step7_background", "background", cpu=True)
            watch(ctx, rt.vision, "observe_at_viewpoint", "vision")
            watch(ctx, rt.vision, "_trace", "rays")
            watch(ctx, rt.vision, "_fit_observation", "obb")
            watch(ctx, rt.vision, "_initial_spaces_batch", "free_space")
            watch(ctx, initial_free_space, "space_nodes_from_views", "space_cpu", cpu=True)
            watch(ctx, workers, "spaces", "space_cpu", cpu=True)
            watch(ctx, events, "_independent_relocation", "relocation")
            watch(ctx, events, "_sample_robot_starts", "anchor_ik")
            watch(ctx, events, "_recover_initial_robot_starts", "anchor_ik")
            watch(ctx, events, "_randomize_episode_starts", "random_ik")
            watch(ctx, events, "apply_episode_batch", "commit")
            watch(ctx, events, "_check_physical_robot_starts", "fk")
            watch(ctx, events, "_validate_reset_data", "validation")
            watch(ctx, events, "_prepare_reset_geometry", "geometry")
            watch(ctx, events, "_read_reset_snapshot", "snapshot")
            watch(ctx, env._contact_mdp, "reset", "state")
            watch(ctx, events, "_blocker_access_overlap", "overlap")
            watch(ctx, env.observation_manager, "compute", "obs")
            watch(ctx, env.scene, "write_data_to_sim", "write")
            watch(ctx, env.sim, "forward", "forward")
            for repeat in range(args.repeats):
                for mode in modes[repeat % 3:] + modes[:repeat % 3]:
                    measure(mode, repeat, True)
                save_csv(args.output / "stages.csv", profiles)
                save_csv(args.output / "layouts.csv", [metadata[i+1] for i in range(len(ids))])
                print("PROFILE", repeat+1, flush=True)
    finally:
        rt.workers = workers


def run(args):
    import gymnasium as gym
    import torch
    import time
    from isaaclab_tasks.utils import load_cfg_from_registry
    from contact_manipulation_symmetric.mdp.curriculums import prepare_scene_layout
    from contact_manipulation_symmetric.placement.workers import close_reset_workers

    cfg = load_cfg_from_registry("Isaac-Contact-Manipulation-Symmetric-UR5e-v0", "env_cfg_entry_point")
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    assert cfg.independent_scene_resets
    prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36), completed_iterations=args.iteration, training=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    wrapped = gym.make("Isaac-Contact-Manipulation-Symmetric-UR5e-v0", cfg=cfg)
    env = wrapped.unwrapped
    try:
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        env.reset()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        ids = torch.arange(args.count, device=env.device)
        metadata = dict(device=torch.cuda.get_device_name(), envs=env.num_envs, count=args.count,
            seed=args.seed, iteration=args.iteration, workers=len(env._episode_reset.workers._workers)
            if env._episode_reset.workers else 0, dt=cfg.sim.dt, decimation=cfg.decimation,
            shelf_x=env.spawn_rules.x_range, shelf_y=env.spawn_rules.y_range,
            creation_s=t1-t0, initial_reset_s=t2-t1)
        print("RUN", metadata, flush=True)
        kind = "render" if args.enable_cameras else "timing"
        (args.output / (kind + "_config.json")).write_text(json.dumps(metadata, indent=2))
        if args.enable_cameras:
            render(env, ids, args.output)
        else:
            profile(env, ids, args)
    finally:
        close_reset_workers(env)
        wrapped.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 1 <= args.count < args.num_envs or args.repeats < 1:
        parser.error("Need a spare environment for warmup and at least one trial.")
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args)
        print("SCENE_AUDIT_COMPLETE", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        app.close(wait_for_replicator=False, skip_cleanup=False)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
