"""Native shelf-only reset scan. No policy inference, gradients, camera or automatic termination.

From the repo root: ./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_shelf_scan.py --headless
This historical scan retains 100 Hz physics and the original contact order.
Each file covers one shared scene, from just after reset through the first 200 ms.
The first generation is preceded by a physical reset to its predecessor for the
same active-mask transition. Resume only at completed file boundaries.
"""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
LAB = Path(os.environ.get('ISAACLAB_PATH', ROOT / 'IsaacLab')).resolve()
sys.path[:0] = [str(PROJECT), *(str(LAB / 'source' / p) for p in ('isaaclab', 'isaaclab_tasks', 'isaaclab_rl'))]
from isaaclab.app import AppLauncher


def scan(args):
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    import contact_manipulation_symmetric  # noqa
    from contact_manipulation_symmetric.mdp import curriculums as cur, events as task

    name = 'Isaac-Contact-Manipulation-Symmetric-UR5e-v0'
    cfg = load_cfg_from_registry(name, 'env_cfg_entry_point')
    cfg.independent_scene_resets = False  # This diagnostic compares repeated trials of one layout.
    cfg.seed, cfg.scene.num_envs, cfg.sim.device = args.seed, args.num_envs, args.device
    if args.kinematic_parking:
        cfg.dynamic_parking = False
    cfg.tensorboard_sensor_monitor = False
    # Match the 10 ms traces and free-fall reference in summarize_shelf_scan.py.
    cfg.sim.dt, cfg.decimation = 0.01, 2
    cfg.sim.physx.solve_articulation_contact_last = False
    cfg.sim.render_interval = 2**31 - 1
    cur.prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36), completed_iterations=0, training=True)
    assert cfg.scene_layout_mode == 'main' and cfg.target_asset is None and cfg.blocker_asset is None
    mode = 'dynamic' if cfg.dynamic_parking else 'kinematic'
    out = (args.output or ROOT / f'outputs/contact_manipulation_symmetric/drop_scan_{mode}_seed{args.seed}').resolve()
    folder = out / 'scenes'
    folder.mkdir(parents=True, exist_ok=True)
    def path(g):
        return folder / f'{g:05d}.npz'
    first = args.start
    while first < args.end and path(first).is_file():
        first += 1
    if first == args.end:
        print('SCAN COMPLETE (existing)', flush=True)
        return
    assert not any(path(g).exists() for g in range(first, args.end))
    wrapped = gym.make(name, cfg=cfg)
    env = wrapped.unwrapped
    try:
        env.reset()
        rt, data = env._episode_reset, env.task_scene_data
        objects, shelf, robot = (env.scene[k] for k in ('object_collection', 'shelf', 'robot'))
        n, device, length = env.num_envs, env.device, env.max_episode_length
        assert length == 400 and rt.scene_generation == 0 and env.cfg.seed == args.seed
        assert cfg.sim.dt == .01 and cfg.decimation == 2 and cfg.mdp.object_drop_height == 1.04
        bits = env.scene.stage.GetPrimAtPath(cfg.sim.physics_prim_path).GetAttribute(
            "physxScene:envIdInBoundsBitCount").Get()
        ids = torch.arange(n, device=device)
        friction = env.event_manager.get_term_cfg('scene_friction')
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
        report = dict(seed=args.seed, envs=n, dt=cfg.sim.dt, period=length, steps=20, rollout=36,
                      bits=bits, gap=env.spawn_rules.spawn_height_offset,
                      mode=cfg.scene_layout_mode, max_objects=env.spawn_rules.max_objects,
                      dynamic_parking=cfg.dynamic_parking, pool_size=objects.num_objects,
                      device=torch.cuda.get_device_name(), torch=torch.__version__)
        manifest = out / 'manifest.json'
        if manifest.exists():
            assert json.loads(manifest.read_text()) == report, 'Previous scan used different parameters'
        manifest.write_text(json.dumps(report, indent=2))
        np.save(out / 'origins.npy', origins.cpu().numpy())
        print('SCAN', first, args.end, report, flush=True)
        # The production event draws one bucket for every environment and pool slot at each scene.
        # The first registered reset already supplied the draw for generation zero.
        first_run = max(0, first - 1)
        for _ in range(1, first_run):
            torch.randint(len(friction.func.material_buckets), (n, objects.num_objects, 1), device='cpu')
        previous = set()
        total_bad = 0
        start = time.monotonic()
        for gen in range(first_run, args.end):
            faulthandler.dump_traceback_later(45, repeat=False, file=sys.stderr)
            times = [time.monotonic()]
            env.common_step_counter = gen * length
            env.curriculum_manager.compute(env_ids=ids)
            rules, kw = cur.scene_sampling_parameters(env, gen)
            sample = task.sample_sequential_scene(env.spawn_geometries, rules,
                seed=task._episode_seed(args.seed, 0, gen), **kw)
            slots = [int(sample.target_id), int(sample.blocker_id)]
            slots += [int(x) for x in sample.active_ids if x not in slots]
            active = torch.tensor(slots, device=device)
            proposed = task._episode_proposals([sample], len(rt.specs), device, default.dtype,
                support_heights=rt.support_heights, max_objects=task._active_object_capacity(env))
            states, mask, _ = task.pack_episode_states(default, [sample], data.lower, data.upper,
                                                        data.upright, proposals=proposed)
            expected = states[:, active, :3] + origins[:, None]
            times.append(time.monotonic())
            if gen:
                task._write_physical_reset(env, ids, states.expand(n, -1, -1), joints, mask.expand(n, -1))
                shelf.write_root_state_to_sim(shelf_state, env_ids=ids)
            else:
                torch.testing.assert_close(states, rt.shared_template.object_state, atol=1.e-6, rtol=0.)
            robot.write_root_state_to_sim(parked, env_ids=ids)
            env.sim.forward()
            times.append(time.monotonic())
            rt.scene_generation = gen
            if gen:
                friction.func(env, ids, **friction.params)
            times.append(time.monotonic())
            # Fetch both rigid body views before and after each physics tick.
            history, panels, parking_errors = [], [], []
            parking_xyz = states[..., :3] + origins[:, None]
            for step in range(21):
                if step:
                    # This probe bypasses InteractiveScene.write_data_to_sim().
                    objects.write_data_to_sim()
                    env.sim.step(render=False)
                transforms = objects.reshape_view_to_data(objects.root_physx_view.get_transforms())
                history.append(transforms[:, active])
                drift = (transforms[..., :3] - parking_xyz).norm(dim=-1)
                parking_errors.append(drift.masked_fill(mask, 0.).amax())
                panels.append(shelf.root_physx_view.get_transforms().clone())
            objects.update(dt=.2)
            shelf.update(dt=.2)
            robot.update(dt=.2)
            poses = torch.stack(history)
            parking_error = torch.stack(parking_errors).amax()
            assert torch.isfinite(parking_error)
            xyz = poses[..., :3]
            panels = torch.stack(panels)
            assert robot.root_physx_view.get_root_transforms()[:, 2].min().item() > 5.
            assert torch.isfinite(poses).all() and torch.isfinite(panels).all()
            times.append(time.monotonic())
            new = [slot not in previous for slot in slots]
            previous = set(slots)
            if gen < first:
                continue
            delta = xyz - expected
            min_z = xyz[..., 2].amin(0)
            descent = -delta[..., 2].amin(0)
            xy = delta[..., :2].norm(dim=-1).amax(0)
            shift = panels[..., :3] - shelf_state[:, :3]
            shelf_drop = -shift[..., 2].amin(0)
            shelf_shift = shift.norm(dim=-1).amax(0)
            error = delta[0].norm(dim=-1).amax()
            bad = ((min_z < 1.04) | (descent > .010)).any(-1) | (shelf_shift > .010)
            bad_env = ids[bad]
            total_bad += len(bad_env)
            arrays = dict(generation=gen, scan_start=first, slots=slots, assets=[rt.specs[x].asset_name for x in slots],
                roles=['target','blocker'] + ['neighbor']*(len(slots)-2), new=new,
                min_z=min_z, max_drop=descent, peak_xy=xy, shelf_drop=shelf_drop, shelf_shift=shelf_shift,
                pose_error=error, parking_error=parking_error, bad_env=bad_env, xyz=xyz[:,bad], expected=expected[bad],
                shelf=panels[:,bad], origin=origins[bad], rotation=poses[:,bad,:,3:],
                layout_pose=states[0,active,:7], shelf_expected=shelf_state[bad,:7],
                buckets=friction.func.last_bucket_ids[:,slots].to(torch.uint8),
                friction=friction.func.material_buckets[:,0], layout_difficulty=sample.parameter_certificate.get('layout_difficulty',-1),
                timing_s=np.diff(times))
            if len(bad_env):
                # Paired diagnostic. Keep ID, world coordinates, active slots, and
                # materials fixed. Re-write the same poses without changing flags.
                task._write_physical_reset(env, bad_env, states.expand(len(bad_env), -1, -1),
                    joints[bad_env], mask.expand(len(bad_env), -1))
                shelf.write_root_state_to_sim(shelf_state[bad_env], env_ids=bad_env)
                robot.write_root_state_to_sim(parked[bad_env], env_ids=bad_env)
                env.sim.forward()
                repeat, boards = [], []
                for step in range(21):
                    if step:
                        objects.write_data_to_sim()
                        env.sim.step(render=False)
                    repeat.append(objects.reshape_view_to_data(objects.root_physx_view.get_transforms())[bad_env][:,active,:3])
                    boards.append(shelf.root_physx_view.get_transforms()[bad_env])
                objects.update(dt=.2)
                shelf.update(dt=.2)
                robot.update(dt=.2)
                arrays.update(repeat_xyz=torch.stack(repeat), repeat_shelf=torch.stack(boards))
            tmp = path(gen).with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f, **{k:v.cpu().numpy() if torch.is_tensor(v) else v for k,v in arrays.items()})
            tmp.replace(path(gen))
            faulthandler.cancel_dump_traceback_later()
            if gen < first+3 or len(bad_env) or (gen+1)%25 == 0:
                print(f'SCAN gen={gen} objects={len(slots)} bad={bad_env[:12].tolist()} '
                      f'total={total_bad} shelf_max_mm={shelf_shift.max().item()*1.e3:.4f} '
                      f'times={np.diff(times).round(3)} elapsed={time.monotonic()-start:.1f}', flush=True)
        print('SCAN COMPLETE', flush=True)
    finally:
        faulthandler.cancel_dump_traceback_later()
        wrapped.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_envs', type=int, default=1024)
    parser.add_argument('--start', type=int, default=450)
    parser.add_argument('--end', type=int, default=1500, help="First generation not inspected")
    parser.add_argument('--kinematic-parking', action='store_true', help='Use the previous shared kinematic switch.')
    parser.add_argument('--output', type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    assert 0 <= args.start < args.end
    app = AppLauncher(args).app
    try:
        import torch
        with torch.no_grad():
            scan(args)
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
