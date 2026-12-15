"""Check the two-object warm-up on native PhysX without a policy or robot contact.

Run from the repository root with IsaacLab/isaaclab.sh -p <this file> --headless.
One initial registered reset sets up geometry. Subsequent scenes use the task's
layout, state packing, active mask, physical writes and friction event directly.
Skip IK, observations, policy, auto resets and rendering. Keep the shared mask
transitions in sequence, including the move from parked to dynamic bodies.
"""
import argparse
import csv
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LAB = Path(os.environ.get("ISAACLAB_PATH", ROOT / "IsaacLab")).resolve()
sys.path[:0] = [str(PROJECT), str(LAB / "source/isaaclab"), str(LAB / "source/isaaclab_tasks"),
                str(LAB / "source/isaaclab_rl")]
from isaaclab.app import AppLauncher


def scan(args):
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    import contact_manipulation_symmetric  # noqa: F401
    from contact_manipulation_symmetric.mdp import curriculums as cur, events as task

    task_name = "Isaac-Contact-Manipulation-Symmetric-UR5e-v0"
    cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    cfg.independent_scene_resets = False  # This diagnostic compares repeated trials of one layout.
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = args.seed, args.num_envs, args.device
    cfg.sim.render_interval = 2**31 - 1
    cfg.tensorboard_sensor_monitor = False
    rollout = 36
    # Reproduce the original two-object drop diagnostic independently of the training defaults.
    cfg.sim.dt, cfg.decimation = 0.01, 2
    cfg.sim.physx.solve_articulation_contact_last = False
    cfg.layout_two_object_warmup_iterations = 5000
    cfg.layout_initial_neighbor_range = None
    cfg.layout_curriculum_start_weights = cur.LEGACY_LAYOUT_WEIGHTS
    if args.kinematic_parking:
        cfg.dynamic_parking = False
    if args.output is None:
        mode = 'dynamic' if cfg.dynamic_parking else 'kinematic'
        args.output = ROOT / f"outputs/contact_manipulation_symmetric/warmup_drop_{mode}_seed{args.seed}"
    cur.prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=rollout), completed_iterations=0, training=True)
    assert cfg.scene_layout_mode == "main" and cfg.layout_warmup
    wrapped = gym.make(task_name, cfg=cfg)
    env = wrapped.unwrapped
    try:
        env.reset()
        rt, data = env._episode_reset, env.task_scene_data
        objects, shelf, robot = (env.scene[k] for k in ("object_collection", "shelf", "robot"))
        n, device, length = env.num_envs, env.device, env.max_episode_length
        assert length == 400 and rt.scene_generation == 0 and env.cfg.seed == args.seed
        assert args.scenes * length <= cfg.layout_two_object_warmup_iterations * rollout
        threshold = cfg.mdp.object_drop_height
        ids = torch.arange(n, device=device)
        friction = env.event_manager.get_term_cfg("scene_friction")
        default = objects.data.default_object_state[0]
        origins = env.scene.env_origins
        shelf_state = shelf.data.default_root_state.clone()
        shelf_state[:, :3] += origins
        shelf_state[:, 7:] = 0.
        parked = robot.data.default_root_state.clone()
        parked[:, :3] += origins
        parked[:, 2] += 8.
        parked[:, 7:] = 0.
        joints = robot.data.joint_pos.clone()
        print(f"SCAN seed={args.seed} envs={n} dt={cfg.sim.dt} height={threshold} "
              f"gap={env.spawn_rules.spawn_height_offset}m period={length} steps", flush=True)

        def pose():
            return objects.reshape_view_to_data(objects.root_physx_view.get_transforms())[:, active, :3]

        def reset(rows, first=False):
            if not first:
                task._write_physical_reset(env, rows, states.expand(len(rows), -1, -1),
                                           joints[rows], mask.expand(len(rows), -1))
                shelf.write_root_state_to_sim(shelf_state[rows], env_ids=rows)
            robot.write_root_state_to_sim(parked[rows], env_ids=rows)
            env.sim.forward()

        start = time.monotonic()
        writer = None
        count = 0
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "scenes.csv").open("w", newline="") as report:
            for gen in range(args.scenes):
                env.common_step_counter = gen * length
                env.curriculum_manager.compute(env_ids=ids)
                rules, kw = cur.scene_sampling_parameters(env, gen)
                sample = task.sample_sequential_scene(env.spawn_geometries, rules,
                    seed=task._episode_seed(args.seed, 0, gen), **kw)
                assert len(sample.active_ids) == 2 and env.cfg.layout_warmup
                slots = [int(sample.target_id), int(sample.blocker_id)]
                active = torch.tensor(slots, device=device)
                proposed = task._episode_proposals([sample], len(rt.specs), device, default.dtype,
                    support_heights=rt.support_heights, max_objects=task._active_object_capacity(env))
                states, mask, _ = task.pack_episode_states(default, [sample], data.lower, data.upper,
                                                            data.upright, proposals=proposed)
                if gen == 0:
                    torch.testing.assert_close(states, rt.shared_template.object_state, atol=1.e-6, rtol=0.)
                reset(ids, first=gen == 0)
                rt.scene_generation = gen
                if gen:
                    friction.func(env, ids, **friction.params)
                expected = states[:, active, :3] + origins[:, None]
                # Record every 10 ms step, including substeps that the termination check skips.
                traces = [pose()]
                robot_min = robot.root_physx_view.get_root_transforms()[:, 2].amin()
                for step in range(1, 2 * args.steps + 1):
                    if step == args.steps + 1:
                        reset(ids[1::2])
                        traces.append(pose())
                    objects.write_data_to_sim()
                    env.sim.step(render=False)
                    traces.append(pose())
                objects.update(dt=2 * args.steps * cfg.sim.dt)
                shelf.update(dt=2 * args.steps * cfg.sim.dt)
                robot.update(dt=2 * args.steps * cfg.sim.dt)
                xyz = torch.stack(traces)
                assert robot_min.item() > 5.0 and robot.root_physx_view.get_root_transforms()[:, 2].min().item() > 5.0
                assert torch.isfinite(xyz).all()
                for phase, hist in (("full", xyz[:args.steps+1]), ("partial", xyz[args.steps+1:, 1::2]),
                                    ("continued", xyz[args.steps+1:, ::2])):
                    sel = {"full": ids, "partial": ids[1::2], "continued": ids[::2]}[phase]
                    delta = hist - expected[sel]
                    dz = -delta[..., 2] * 1e3
                    xy = delta[..., :2].norm(dim=-1) * 1e3
                    below = hist[..., 2] < threshold
                    bad = (below | (dz > 10.)).any(0)
                    for j, role in enumerate(("target", "blocker")):
                        row = dict(generation=gen, iteration=gen*length//rollout, phase=phase, role=role,
                                   slot=slots[j], asset=rt.specs[slots[j]].asset_name, n=len(sel),
                                   spawn_z_m=float(expected[0, j, 2]), min_z_m=float(hist[..., j, 2].min()),
                                   max_descent_mm=float(dz[..., j].max()), max_xy_mm=float(xy[..., j].max()),
                                   under_1040mm=int(below[..., j].any(0).sum()),
                                   descent_over_10mm=int((dz[..., j] > 10).any(0).sum()),
                                   descent_over_30mm=int((dz[..., j] > 30).any(0).sum()),
                                   initial_error_mm=float(delta[0, :, j].norm(dim=-1).max()) * 1e3)
                        if writer is None:
                            writer = csv.DictWriter(report, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        if row["under_1040mm"] or row["descent_over_10mm"]:
                            print("SCAN HIT", row, flush=True)
                    if bad.any():
                        count += int(bad.sum())
                        keep = bad.any(-1)
                        np.savez_compressed(args.output / f"trace_{gen:04}_{phase}.npz", env=sel[keep].cpu().numpy(),
                            xyz=hist[:, keep].cpu().numpy(), expected=expected[sel[keep]].cpu().numpy(), slots=slots)
                report.flush()
                if gen < 3 or (gen+1) % 25 == 0:
                    print(f"SCAN {gen+1}/{args.scenes} hits={count} elapsed={time.monotonic()-start:.1f}s", flush=True)
        print("SCAN COMPLETE", flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--scenes", type=int, default=450)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--kinematic-parking", action="store_true", help="Use the previous shared kinematic switch.")
    parser.add_argument("--output", type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        import torch
        with torch.no_grad():
            scan(args)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
