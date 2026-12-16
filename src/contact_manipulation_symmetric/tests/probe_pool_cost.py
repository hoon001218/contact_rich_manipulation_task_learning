"""Measure forces and parked bodies in an isolated Isaac Lab instance. No trainer or policy.

The 'active' mode is a negative control. Its force response differed from native
gravity in the 2026-12-15 GPU test. Never use that mode for training.
See docs/independent_resets_20261215/pool_cost.md for the comparison protocol.
"""

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from probe_independent_reset import AppLauncher

ENV_BITS_ATTR = 'physxScene:envIdInBoundsBitCount'


def match_four_copy_layouts():
    """Use the same 40-entry sampler in a 50-actor test process, retaining all 50 bodies."""
    from dataclasses import replace
    from contact_manipulation_symmetric.placement import workers

    indices = tuple(i for i in range(50) if i % 5 < 4)

    class MatchedWorkers(workers.ResetWorkers):
        def __init__(self, catalog, count):
            assert len(catalog) == 50
            super().__init__(tuple(catalog[i] for i in indices), count)

        def layouts(self, requests):
            assert all(t is None and b is None for _, _, t, b, _ in requests)
            rows = []
            for s in super().layouts(requests):
                ids = tuple(indices[i] for i in s.active_ids)
                positions = {indices[i]: p for i, p in s.positions.items()}
                yaws = {indices[i]: y for i, y in s.yaws.items()}
                role_ids = dict(target_id=indices[s.target_id], blocker_id=indices[s.blocker_id])
                fields = dict(active_ids=ids, positions=positions, yaws=yaws, **role_ids)
                cert = s.parameter_certificate
                cert['sequential_state'].update(fields)
                cert['layout_guards'] = [indices[i] for i in cert['layout_guards']]
                rows.append(replace(s, **fields))
            return rows

    workers.ResetWorkers = MatchedWorkers


def stats(env):
    import omni.physx
    import omni.usd
    from omni.physx.bindings._physx import PhysicsSceneStats
    from pxr import PhysicsSchemaTools

    s = PhysicsSceneStats()
    ok = omni.physx.get_physx_statistics_interface().get_physx_scene_statistics(
        omni.usd.get_context().get_stage_id(), PhysicsSchemaTools.sdfPathToInt(env.cfg.sim.physics_prim_path), s)
    if not ok:
        return {}
    return {k: int(getattr(s, k)) for k in (
        'nb_active_dynamic_rigids', 'nb_dynamic_rigids', 'nb_active_kinematic_rigids',
        'nb_static_rigids', 'nb_box_shapes', 'nb_plane_shapes', 'nb_trimesh_shapes', 'nb_convex_shapes',
        'nb_discrete_contact_pairs_total', 'nb_discrete_contact_pairs_with_contacts')}


def inspect_mustard_support(env, pool, output):
    """Read signed separations on the real shelf immediately following reset."""
    import csv
    import torch
    from contact_manipulation_symmetric.config.ur5e.scene import OBJECT_SPECS

    n = env.num_envs
    slots = [i for i, s in enumerate(OBJECT_SPECS) if s.asset_name == 'ycb_006_mustard_bottle']
    rows = [(e,j) for e, mask in enumerate(pool.parked_mask.cpu().tolist()) for j in slots if not mask[j]]
    paths = pool.root_physx_view.prim_paths
    shelf = env.scene['shelf'].root_physx_view
    actors = [paths[j*n+e] for e,j in rows]
    filters = [[shelf.prim_paths[e]] for e,_ in rows]
    contacts = pool._physics_sim_view.create_rigid_contact_view(actors, filter_patterns=filters,
                                                              max_contact_data_count=len(rows)*128)
    assert list(contacts.sensor_paths) == list(actors) and contacts.filter_count == 1
    indices = [j*n+e for e,j in rows]
    view = pool.root_physx_view
    xyz0 = view.get_transforms()[indices, :3].clone()
    mesh_bottom = xyz0.new_tensor([env.spawn_geometries[j].lower[2] for _, j in rows])
    origins_z = env.scene.env_origins[[e for e, _ in rows], 2]
    initial_mesh_gap = ((xyz0[:, 2] - origins_z + mesh_bottom - env.spawn_rules.shelf_top) * 1000).cpu()
    out = []
    env.action_manager.process_action(torch.zeros((n, env.action_manager.total_action_dim), device=env.device))
    for step in range(40):
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.cfg.sim.dt)
        f, _, normals, sep, count, start = [t.cpu() for t in contacts.get_contact_data(dt=env.cfg.sim.dt)]
        delta = ((view.get_transforms()[indices, :3] - xyz0) * 1000).cpu()
        xy_mm = delta[:, :2].norm(dim=1)
        assert int(count.sum()) < len(f)
        for i,(e,j) in enumerate(rows):
            sel = slice(int(start[i,0]), int(start[i,0]+count[i,0]))
            vertical = normals[sel,2].abs() > .95
            gap = sep[sel,0][vertical]*1000
            force = f[sel,0][vertical]
            out.append(dict(env=e, slot=j, tick=step+1, points=len(gap),
                            min_gap_mm=float(gap.min()) if len(gap) else None,
                            normal_N=float(force.sum()), dz_mm=float(delta[i, 2]),
                            initial_mesh_gap_mm=float(initial_mesh_gap[i]), xy_mm=float(xy_mm[i])))
    with output.with_suffix('.support.csv').open('x') as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return len(rows)


def measure_mustard_settling(env, pool, output):
    """Native reset poses and zero actions, without automatic resets for two seconds."""
    import csv
    import torch
    from contact_manipulation_symmetric.config.ur5e.scene import OBJECT_SPECS

    n, device = env.num_envs, env.device
    dt = env.sim.get_physics_dt()
    steps = round(2. / dt)
    counts = env._episode_reset.reset_counts.clone()
    zero = torch.zeros((n, env.action_manager.total_action_dim), device=device)
    mustard = torch.tensor([s.asset_name == 'ycb_006_mustard_bottle' for s in OBJECT_SPECS], device=device)
    rows, slots = torch.where(~pool.parked_mask & mustard[None])
    if not rows.numel():
        raise RuntimeError("No active Mustard bottles in the sample. Increase --num_envs.")
    view = pool.root_physx_view
    indices = slots*n + rows
    # Advanced indexing copies the selected rows from PhysX's reused xyzw buffer.
    transforms = view.get_transforms()
    poses = [transforms[indices]]
    all_rows, all_slots = torch.where(~pool.parked_mask)
    all_ids = all_slots*n + all_rows
    all_origins = env.scene.env_origins[all_rows]
    start = transforms[all_ids, :3] - all_origins
    min_height = start[:, 2].clone()
    peak_motion = torch.zeros_like(min_height)
    first_below = torch.where(min_height < 1., 0, -1)
    shelf = env.scene['shelf'].root_physx_view
    shelf_start = shelf.get_transforms()[:, :3].clone()
    shelf_min = shelf_start[:, 2].clone()
    peak_speed = torch.zeros_like(rows, dtype=poses[0].dtype)
    # Collect first termination reasons but keep measuring the same scene to 2 s.
    first = torch.full((n,), -1, device=device, dtype=torch.long)
    causes = {name: torch.zeros_like(first, dtype=torch.bool) for name in env.termination_manager.active_terms}
    for step in range(steps):
        if step % env.cfg.decimation == 0:
            env.action_manager.process_action(zero)
        env._sim_step_counter += 1
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=dt)
        transforms = view.get_transforms()
        poses.append(transforms[indices])
        position = transforms[all_ids, :3] - all_origins
        min_height = torch.minimum(min_height, position[:, 2])
        first_below = torch.where((first_below < 0) & (min_height < 1.), step+1, first_below)
        peak_motion = torch.maximum(peak_motion, (position[:, :2] - start[:, :2]).norm(dim=-1))
        shelf_min = torch.minimum(shelf_min, shelf.get_transforms()[:, 2])
        if (step + 1) % env.cfg.decimation == 0:
            env.episode_length_buf += 1
            env.common_step_counter += 1
            new = env.termination_manager.compute() & (first < 0)
            for name, values in causes.items():
                values.logical_or_(new & env.termination_manager.get_term(name))
            first = torch.where(new, step + 1, first)
        peak_speed = torch.maximum(peak_speed, view.get_velocities()[indices, :3].norm(dim=-1))
    assert torch.equal(counts, env._episode_reset.reset_counts)
    poses = torch.stack(poses)
    assert torch.isfinite(poses).all() and torch.isfinite(peak_speed).all()
    # The upright axis of the authored YCB asset is local -Y. atan2 preserves tiny tilts.
    rotation = poses[..., 3:].double()
    norm = rotation.norm(dim=-1, keepdim=True)
    assert (norm - 1.).abs().max() < .001
    x, y, z, w = (rotation / norm).unbind(-1)
    horizontal = torch.hypot(2*(w*z-x*y), 2*(x*x+z*z)-1)
    tilt = torch.rad2deg(torch.atan2(horizontal, -2*(y*z+x*w)))
    peak, peak_tick = tilt.max(0)
    delta = (poses[..., :3] - poses[:1, :, :3]) * 1000.
    xy, dz = delta[..., :2].norm(dim=-1), delta[..., 2]
    origins = env.scene.env_origins[rows]
    initial = poses[0, :, :3] - origins
    lower = initial.new_tensor([g.lower[2] for g in env.spawn_geometries])[slots]
    mesh_gap = (initial[:, 2] + lower - env.spawn_rules.shelf_top) * 1000.
    min_z = poses[..., 2].amin(0) - origins[:, 2]
    dropped = min_z < env.cfg.mdp.object_drop_height
    scene = env.task_scene_data
    assert torch.isfinite(min_height).all() and torch.isfinite(peak_motion).all()
    all_values = dict(
        env=all_rows, slot=all_slots, seed=env._episode_reset.episode_seeds[all_rows],
        target_id=scene.target_id[all_rows], blocker_id=scene.blocker_id[all_rows],
        initial_x_m=start[:, 0], initial_y_m=start[:, 1], initial_z_m=start[:, 2],
        min_z_m=min_height, final_z_m=position[:, 2], min_dz_mm=(min_height-start[:, 2])*1000.,
        peak_xy_mm=peak_motion*1000., drop=min_height < env.cfg.mdp.object_drop_height,
        below_1_m=first_below >= 0, first_below_1_s=torch.where(first_below >= 0, first_below*dt, -1.),
        shelf_min_dz_mm=(shelf_min-shelf_start[:, 2])[all_rows]*1000.,
        first_termination_tick=first[all_rows],
        **{name: flag[all_rows] for name, flag in causes.items()},
    )
    values = dict(
        env=rows, slot=slots, seed=env._episode_reset.episode_seeds[rows],
        target_id=scene.target_id[rows], blocker_id=scene.blocker_id[rows],
        initial_x_m=initial[:, 0], initial_y_m=initial[:, 1], initial_z_m=initial[:, 2],
        qx=poses[0, :, 3], qy=poses[0, :, 4], qz=poses[0, :, 5], qw=poses[0, :, 6],
        initial_mesh_gap_mm=mesh_gap, initial_tilt_deg=tilt[0],
        peak_tilt_deg=peak, peak_tilt_s=peak_tick*dt, final_tilt_deg=tilt[-1],
        peak_xy_mm=xy.amax(0), final_xy_mm=xy[-1], min_dz_mm=dz.amin(0),
        max_dz_mm=dz.amax(0), final_dz_mm=dz[-1], min_z_m=min_z, peak_speed_m_s=peak_speed,
        tilt_gt_5=peak > 5., tilt_gt_45=peak > 45., drop=dropped,
    )
    for suffix, columns in [('.settle.csv', values), ('.active.csv', all_values)]:
        with output.with_suffix(suffix).open('x', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=[*columns, 'asset', 'role'], lineterminator='\n')
            writer.writeheader()
            for row in zip(*(v.tolist() for v in columns.values())):
                r = dict(zip(columns, row))
                r['asset'] = OBJECT_SPECS[r['slot']].asset_name
                r['role'] = ('target' if r['slot'] == r['target_id'] else
                             'blocker' if r['slot'] == r['blocker_id'] else 'neighbor')
                writer.writerow(r)
    return dict(bottles=rows.numel(), environments=rows.unique().numel(), steps=steps, dt=dt,
                first_causes={name: int(flag.sum()) for name, flag in causes.items()},
                peak_tilt_deg=float(peak.max()), peak_xy_mm=float(xy.max()),
                min_dz_mm=float(dz.min()), max_dz_mm=float(dz.max()),
                tilt_gt_5=int((peak > 5.).sum()), tilt_gt_45=int((peak > 45.).sum()),
                drops=int(dropped.sum()), drop_height_m=env.cfg.mdp.object_drop_height,
                all_active=all_rows.numel(), all_drops=int(all_values['drop'].sum()),
                all_below_1_m=int((first_below >= 0).sum()),
                affected_envs_below_1_m=all_rows[first_below >= 0].unique().numel())


class PoolProbe:
    """Intercept only this process's pool, without modifying project task classes."""

    def __init__(self, pool, mode, gravity):
        import torch
        self.pool, self.mode = pool, mode
        self.write_native = pool.write_data_to_sim
        self.refresh_native = pool.refresh_parking
        self.view = pool.root_physx_view
        self.ids = torch.arange(self.view.count, device=pool.device, dtype=torch.int32)
        mass = self.view.get_masses().to(pool.device)
        self.weights = mass * torch.as_tensor(gravity, device=pool.device)
        self.buf = torch.zeros_like(self.weights)
        self.torques = torch.zeros_like(self.weights)
        self.active_ids = None
        self.parked_ids = None
        pool.write_data_to_sim = self.write
        pool.refresh_parking = self.refresh

    def refresh(self, rows, gravity):
        import torch
        if self.mode == 'active':
            self.active_ids = torch.where(~self.pool.parked_mask.T.reshape(-1))[0].to(torch.int32)
        else:
            self.refresh_native(rows, gravity)
            if self.mode in ('cached', 'parked'):
                self.fill(rows)

    def fill(self, rows):
        p = self.pool
        perm = p.permanent_wrench_composer
        for buf, value in [(self.buf, perm.composed_force_as_torch), (self.torques, perm.composed_torque_as_torch)]:
            buf.view(p.num_objects, p.num_instances, 3)[:, rows] = value[rows].transpose(0, 1)
        if self.mode == 'parked':
            # Keep every actor simulated. Only omit zero-wrench indices on the native write.
            self.parked_ids = p.parked_mask.T.reshape(-1).nonzero(as_tuple=True)[0].int()

    def write(self):
        if self.mode == 'native':
            self.write_native()
            return
        if self.pool.instantaneous_wrench_composer.active:
            raise RuntimeError("Unexpected transient object forces during parking probe")
        if self.mode in ('cached', 'parked'):
            self.view.apply_forces_and_torques_at_position(
                self.buf, self.torques, None, self.ids if self.mode == 'cached' else self.parked_ids, False)
        elif self.active_ids is not None:
            self.view.apply_forces_and_torques_at_position(
                self.weights, None, None, self.active_ids, True)

    def check(self):
        import torch
        p = self.pool
        if self.mode in ('cached', 'parked'):
            c = p.permanent_wrench_composer
            assert torch.equal(self.buf, p.reshape_data_to_view(c.composed_force_as_torch))
            assert torch.equal(self.torques, p.reshape_data_to_view(c.composed_torque_as_torch))
            if self.mode == 'parked':
                mask = p.parked_mask.T.reshape(-1)
                assert torch.equal(self.parked_ids, torch.where(mask)[0].int())
                assert not self.buf[~mask].any() and not self.torques[~mask].any()
        if self.mode == 'active':
            assert torch.equal(self.active_ids, torch.where(~p.parked_mask.T.reshape(-1))[0].int())


def run(args):
    import carb
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from contact_manipulation_symmetric.config import object_pool

    # The Gym entries are strings. Set the physical capacity in this diagnostic
    # process before importing the scene template. Keep the active limit at 15.
    if args.pool_size is not None:
        if object_pool.MAX_ACTIVE_OBJECTS != 15:
            raise ValueError("The capacity comparison needs a 15-object scene limit.")
        object_pool.OBJECT_COPIES_PER_ASSET = args.pool_size // 10
    from contact_manipulation_symmetric.mdp.curriculums import prepare_scene_layout
    from contact_manipulation_symmetric.placement.workers import close_reset_workers

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=False)

    def log(**values):
        row = json.dumps(values)
        print('PARK', row, flush=True)
        with args.output.open('a') as out:
            out.write(row+'\n')

    task = 'Isaac-Contact-Manipulation-Symmetric-UR5e-v0'
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    if args.min_types is not None:
        cfg.spawn_rules.min_asset_types = args.min_types
    if args.match_four:
        match_four_copy_layouts()
    n = cfg.scene.num_envs = args.num_envs
    cfg.seed, cfg.sim.device = args.seed, args.device
    prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36),
                         completed_iterations=args.iteration, training=True)
    if args.local_floor or args.global_box:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        # Match box on both runs. A single global slab covers the square grid.
        width = cfg.scene.env_spacing * (math.ceil(math.sqrt(n)) if args.global_box else 1) - 0.01
        cfg.scene.ground = AssetBaseCfg(
            prim_path="/World/Ground" if args.global_box else "{ENV_REGEX_NS}/SupportFloor",
            collision_group=-1 if args.global_box else 0,
            spawn=sim_utils.CuboidCfg(
                size=(width, width, .10), collision_props=sim_utils.CollisionPropertiesCfg(
                    rest_offset=0., contact_offset=.005),
                physics_material=cfg.scene.ground.spawn.physics_material),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -.05)))
    if args.env_bits is not None:
        from isaaclab.sim.utils import get_current_stage
        from pxr import Sdf, Usd
        spawn_box = cfg.scene.ground.spawn.func

        def spawn_floor_with_bits(*pos, **kw):
            # The native cloner authors 4 on the root layer after spawning. Use
            # the stronger session layer before physics attachment, for this probe only.
            stage = get_current_stage()
            scene_prim = stage.GetPrimAtPath(cfg.sim.physics_prim_path)
            if not scene_prim.IsValid():
                raise RuntimeError(f"Missing physics scene {cfg.sim.physics_prim_path}")
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                scene_prim.CreateAttribute(ENV_BITS_ATTR, Sdf.ValueTypeNames.Int).Set(args.env_bits)
            return spawn_box(*pos, **kw)

        cfg.scene.ground.spawn.func = spawn_floor_with_bits
    if args.extra_static_boxes:
        # Add the same number of per-environment boxes without moving the support surface.
        # Record the pair count to verify that the extra shapes stay out of contact checks.
        cfg.scene.unused_support = cfg.scene.ground.replace(
            prim_path="{ENV_REGEX_NS}/ExtraSlab", collision_group=0,
            spawn=cfg.scene.ground.spawn.replace(size=(2.49, 2.49, .10)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -2.05)),
        )
    if args.mode == 'active':
        for spec in cfg.scene.object_collection.rigid_objects.values():
            spec.spawn.rigid_props.disable_gravity = True
    if args.mustard_hulls:
        from contact_manipulation_symmetric.config.ur5e import scene
        from probe_mustard_shapes import set_mustard_shape
        from pxr import Usd, UsdGeom, UsdPhysics
        original_share = scene.share_rigid_body_geometry

        def share_with_mustard(stage, template_path, output_path, **kwargs):
            for spec in scene.OBJECT_SPECS:
                if spec.asset_name == 'ycb_006_mustard_bottle':
                    root = stage.GetPrimAtPath(f"{template_path}/{spec.name}")
                    mesh, = [p for p in Usd.PrimRange(root)
                             if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)]
                    set_mustard_shape(mesh, args.mustard_hulls)
            return original_share(stage, template_path, output_path, **kwargs)

        scene.share_rigid_body_geometry = share_with_mustard
    if args.spawn_ycb_mm:
        import isaaclab.sim as sim_utils
        for name, spec in cfg.scene.object_collection.rigid_objects.items():
            if name.startswith('ycb_'):
                spec.spawn.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=args.spawn_ycb_mm / 1000.)
    if args.inspect_support:
        for name, spec in cfg.scene.object_collection.rigid_objects.items():
            if name.startswith('ycb_006_'):
                spec.spawn.activate_contact_sensors = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    started = time.perf_counter()
    wrapped = gym.make(task, cfg=cfg)
    env = wrapped.unwrapped
    try:
        stage = env.scene.stage
        attr = stage.GetPrimAtPath(cfg.sim.physics_prim_path).GetAttribute(ENV_BITS_ATTR)
        actual_bits = attr.Get() if attr else None
        log(test='bounds', requested_env_bits=args.env_bits, env_bits=actual_bits,
            local_floor=args.local_floor)
        if args.env_bits is not None:
            if (actual_bits != args.env_bits or stage.GetPrimAtPath('/World/Ground').IsValid()
                    or not stage.GetPrimAtPath('/World/envs/env_0/SupportFloor').IsValid()):
                raise RuntimeError(f"Expected local floor and {args.env_bits} bounds bits, got {actual_bits}.")
        pool = env.scene['object_collection']
        view = pool.root_physx_view
        assert cfg.scene.replicate_physics and cfg.independent_scene_resets and cfg.dynamic_parking
        assert pool.num_objects == (args.pool_size or object_pool.OBJECT_COPIES_PER_ASSET * 10)
        copies = pool.num_objects // 10
        created = now()
        if args.ycb_contact_mm or args.spawn_ycb_mm or args.mustard_hulls:
            from contact_manipulation_symmetric.config.ur5e.scene import OBJECT_SPECS

            # One CPU-side attribute write before the first layout. Validate the
            # native colliders; authored USD offsets can differ from overrides.
            offsets = view.get_contact_offsets().clone()
            rest = view.get_rest_offsets().clone()
            selected = torch.tensor([s.asset_name.startswith("ycb_") for s in OBJECT_SPECS], device=offsets.device)
            selected = selected.repeat_interleave(n)
            paths = view.prim_paths
            sizes = [pool._physics_sim_view.create_rigid_body_view(paths[i*n]).max_shapes
                     for i in range(0, pool.num_objects, copies)]
            lengths = torch.tensor(sizes, device=offsets.device).repeat_interleave(copies*n)
            valid_shapes = torch.arange(view.max_shapes, device=offsets.device)[None] < lengths[:, None]
            valid = selected[:, None] & valid_shapes
            assert (offsets[valid] > 0).all() and (rest[valid] == 0).all()
            if args.mustard_hulls:
                assert sizes[-1] == args.mustard_hulls, (sizes, args.mustard_hulls)
            previous = offsets[valid].unique().tolist()
            if args.ycb_contact_mm:
                offsets[valid] = args.ycb_contact_mm / 1000
                view.set_contact_offsets(offsets, torch.where(selected)[0].int())
            if args.spawn_ycb_mm:
                assert (offsets[valid] == args.spawn_ycb_mm / 1000).all(), previous
            actual = view.get_contact_offsets()
            assert torch.equal(actual[valid_shapes], offsets[valid_shapes])
            assert torch.equal(view.get_rest_offsets()[valid_shapes], rest[valid_shapes])
            log(test='offset', before_m=previous, after_m=actual[valid].unique().tolist(),
                actors=int(selected.sum()), shapes=int(valid.sum()), max_shapes=view.max_shapes, shape_counts=sizes)
        probe = PoolProbe(pool, args.mode, cfg.sim.gravity)
        env.reset()
        first_reset = now()
        if args.inspect_support:
            log(test='support', bottles=inspect_mustard_support(env, pool, args.output))
            return
        rt = env._episode_reset
        ids = torch.arange(n, device=env.device)
        actions = torch.zeros((n, env.action_manager.total_action_dim), device=env.device)
        default_xyz = pool.data.default_object_state[..., :3] + env.scene.env_origins[:, None]
        shelf = env.scene['shelf'].root_physx_view
        shelf_xyz = shelf.get_transforms()[:, :3].clone()
        if args.global_box:
            assert env.scene.env_origins[:, :2].abs().max().item() + 1.24 <= width / 2
        initial_mask = ~pool.parked_mask
        initial_counts = rt.reset_counts.clone()

        def mask_summary():
            active = ~pool.parked_mask
            data = env.task_scene_data
            expected = (data.object_ids[..., None] == torch.arange(pool.num_objects, device=env.device)).any(1)
            assert torch.equal(active, expected)
            changed = (initial_mask != active).any(dim=1)
            reset = rt.reset_counts != initial_counts
            assert not (changed & ~reset).any()
            masks = active.cpu()
            counts = masks.reshape(n, 10, copies).sum(dim=2)
            if args.pool_size is not None:
                # Compare nominal IDs and pre-step poses across pools outside the timed regions.
                import numpy as np
                obj = data.object_ids
                roles = torch.stack((data.target_id, data.blocker_id), dim=1)
                pose = pool.reshape_view_to_data(view.get_transforms())[ids[:, None], obj.clamp_min(0)]
                pose[obj < 0] = 0
                tag = 'after' if reset.any() else 'initial'
                np.savez(args.output.with_suffix(f'.{tag}.npz'),
                         slots=torch.where(obj >= 0, obj // copies * 10 + obj % copies, -1).cpu().numpy(),
                         roles=(roles // copies).cpu().numpy(), poses=pose.cpu().numpy(),
                         seeds=rt.episode_seeds.cpu().numpy(), access=data.access_region.cpu().numpy())
            return dict(
                distinct_masks=masks.unique(dim=0).shape[0],
                distinct_inventories=counts.unique(dim=0).shape[0],
                used_histogram=torch.bincount(masks.sum(dim=1)).tolist(),
                changed_rows=int(changed.sum()), reset_rows=int(reset.sum()),
            )

        log(test='config', mode=args.mode, dt=cfg.sim.dt, sim_dt=env.sim.get_physics_dt(), gravity=cfg.sim.gravity,
            env_bits=actual_bits,
            pool_size=pool.num_objects, min_types=cfg.spawn_rules.min_asset_types, match_four=args.match_four,
            creation_s=created-started, first_reset_s=first_reset-created,
            decimation=cfg.decimation, n=n, seed=args.seed, local_floor=args.local_floor, reverse=args.reverse,
            global_box=args.global_box, floor_width_m=width if args.global_box or args.local_floor else None,
            extra_static_boxes=args.extra_static_boxes,
            gpu=torch.cuda.get_device_name(), iteration=args.iteration, count=int(view.count),
            sleeping_disabled=carb.settings.get_settings().get('/physics/disableSleeping'),
            gravity_off=int(view.get_disable_gravities().sum()), initial_active=int(initial_mask.sum()), **mask_summary())

        if args.mustard_settle:
            settled = measure_mustard_settling(env, pool, args.output)
            log(test='mustard_settle', **settled)
            if not args.profile_after_settle or any(settled["first_causes"].values()):
                return

        def audit():
            probe.check()
            parked = pool.parked_mask
            state = pool.reshape_view_to_data(view.get_transforms())
            vel = pool.reshape_view_to_data(view.get_velocities())
            assert torch.isfinite(state).all() and torch.isfinite(vel).all()
            return dict(
                active=int((~parked).sum()),
                shelf_max_mm=float((shelf.get_transforms()[:, :3] - shelf_xyz).norm(dim=-1).max() * 1000),
                parked_max_mm=float((state[..., :3] - default_xyz)[parked].norm(dim=-1).max() * 1000),
                parked_max_v=float(vel[parked].abs().max()),
                active_below_m=int((state[~parked][:, 2] < 1.0).sum()),
                **stats(env),
            )

        def steps(count, forced, start=0):
            before = rt.reset_counts.clone()
            t = now()
            for i in range(count):
                if forced:
                    env.episode_length_buf[(ids[:forced] + (start+i)*forced)%n] = env.max_episode_length-1
                obs, reward, _, _, _ = env.step(actions)
            elapsed = now()-t
            assert torch.isfinite(obs['policy']).all() and torch.isfinite(reward).all()
            return dict(total_resets=int((rt.reset_counts-before).sum()), control_ms=elapsed*1000/count,
                        env_steps_s=count*n/elapsed)

        modes = [args.mode] * 2 if args.mode == 'active' or args.native_only else ['native', 'cached']
        if args.parked_only:
            modes = ['native', 'parked']
        if args.reverse:
            modes.reverse()
        for length in [1, 7, 24]:
            log(test='warmup', count=length, **steps(length, 0), **audit())
        for forced in [0, args.forced]:
            for block in range(args.repeats):
                for part, mode in enumerate(modes if block % 2 == 0 else reversed(modes)):
                    probe.mode = mode
                    if mode in ('cached', 'parked'):
                        probe.fill(ids)
                    ordinal = 2*block+part
                    timing = steps(args.steps, forced, ordinal*args.steps)
                    log(test='run', mode=mode, block=block, ordinal=ordinal, forced=forced, steps=args.steps,
                        **timing, **audit())
        free, total = torch.cuda.mem_get_info()
        log(test='masks_after_resets', used_mib=(total-free)/2**20,
            torch_allocated_mib=torch.cuda.memory_allocated()/2**20, **mask_summary())
        # Separately synchronize the phases to distinguish submission from the actual solve.
        for block in range(args.profiles):
            for mode in (modes if block % 2 == 0 else reversed(modes)):
                probe.mode = mode
                if mode in ('cached', 'parked'):
                    probe.fill(ids)
                timing = [0.]*4
                for _ in range(12):
                    env.action_manager.apply_action()
                    a = now()
                    pool.write_data_to_sim()
                    b = now()
                    for key in env.scene.rigid_object_collections:
                        if key != 'object_collection':
                            raise RuntimeError('Unexpected collection')
                    for asset in (*env.scene.articulations.values(), *env.scene.rigid_objects.values()):
                        asset.write_data_to_sim()
                    c = now()
                    env.sim.step(render=False)
                    d = now()
                    env.scene.update(dt=cfg.sim.dt)
                    e = now()
                    timing = [s+v for s,v in zip(timing,(b-a,c-b,d-c,e-d))]
                log(test='profile', mode=mode, block=block, **dict(zip(
                    ['pool_write_ms','other_write_ms','physics_ms','update_ms'],
                    [v*1000/12 for v in timing])), **audit())
        # Drop one isolated active object per env, rotated to expose any spurious torque.
        if args.parked_only:
            probe.mode = 'parked'
            probe.fill(ids)
            probe.check()
        active = ~pool.parked_mask
        # Prefer a body with an off-axis COM when possible.
        com = view.get_coms()[:, :3].to(env.device).norm(dim=1).view(pool.num_objects, n).T
        use = (com.masked_fill(~active,-1)).argmax(1)
        test_ids = (n*use+ids).int()
        transforms = view.get_transforms().clone()
        transforms[test_ids,:3] = env.scene.env_origins + transforms.new_tensor([0.,0.,2.85])
        transforms[test_ids,3:] = transforms.new_tensor([.5,.5,.5,.5])
        velocities = torch.zeros((view.count,6),device=env.device)
        view.set_transforms(transforms,test_ids)
        view.set_velocities(velocities,test_ids)
        drop_velocity, drop_z = [], []
        for _ in range(10):
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=cfg.sim.dt)
            drop_velocity.append(float(view.get_velocities()[test_ids[0],2]))
            drop_z.append(float(view.get_transforms()[test_ids[0],2]))
        v = view.get_velocities()[test_ids]
        log(test='drop', mode=probe.mode, com_offset_mm=float(com[ids,use].max()*1000),
            drop_velocity=drop_velocity, drop_z=drop_z,
            vz_mean=float(v[:,2].mean()), vz_min=float(v[:,2].min()), vz_max=float(v[:,2].max()),
            max_xy_speed=float(v[:,:2].norm(dim=-1).max()), max_spin=float(v[:,3:].norm(dim=-1).max()),
            **audit())
        # Last, isolate native gravity and force response with a single raw step.
        # No environment steps follow this diagnostic, which skips the rest of the scene's inputs.
        for factor in (None, 0., .5, 1.):
            view.set_transforms(transforms, test_ids)
            view.set_velocities(velocities, test_ids)
            before = view.get_velocities()[test_ids].clone()
            if factor is not None:
                forces = probe.weights * factor
                view.apply_forces_and_torques_at_position(forces, None, None, test_ids, True)
            env.sim.step(render=False)
            env.scene.update(dt=cfg.sim.dt)
            delta = view.get_velocities()[test_ids] - before
            log(test='pulse', factor=factor, g_z_mean=float(delta[:,2].mean()/cfg.sim.dt),
                g_z_range=[float(delta[:,2].amin()/cfg.sim.dt), float(delta[:,2].amax()/cfg.sim.dt)],
                max_spin=float(delta[:,3:].norm(dim=-1).max()))
    finally:
        close_reset_workers(env)
        wrapped.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['native','active'], default='native',
                        help='Compare stock vs cached submission, or probe active-only gravity (diagnostic only).')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--pool-size', type=int, choices=(40, 50),
                        help='Test-only pool size. Writes normalized placement snapshots next to the log.')
    parser.add_argument('--min-types', type=int, choices=(4, 5))
    parser.add_argument('--match-four', action='store_true',
                        help='Match the 40-entry sampler on a 50-actor control using batched CPU workers.')
    parser.add_argument('--native-only', action='store_true', help='Keep the training force path for all blocks.')
    parser.add_argument('--parked-only', action='store_true',
                        help='Compare native with cached compensation submitted to parked actors only.')
    parser.add_argument('--mustard-hulls', type=int, choices=(1, 4, 8, 12, 16, 20, 24, 32),
                        help='Test the mustard collider before cloning, keep its USD mesh intact.')
    parser.add_argument('--mustard-settle', action='store_true',
                        help='Instead of timing, record two seconds of bottle stability in .settle.csv.')
    parser.add_argument('--inspect-support', action='store_true',
                        help='Record 40 physics steps of mustard/shelf contacts instead of timing throughput.')
    parser.add_argument('--profile-after-settle', action='store_true',
                        help='Continue the native timing trial only if the initial 2 s have no termination.')
    offset = parser.add_mutually_exclusive_group()
    offset.add_argument('--spawn-ycb-mm', type=float, choices=(5.0, 20.0),
                        help='Apply the YCB override at spawn and verify the native offsets without a setter.')
    offset.add_argument('--ycb-contact-mm', type=float, choices=(5.0,),
                        help='Test a one-time 5 mm contact offset for the four YCB types.')
    floor = parser.add_mutually_exclusive_group()
    floor.add_argument('--local-floor', action='store_true', help='One static box under each shelf.')
    parser.add_argument('--env-bits', type=int, choices=(8,),
                        help='Override GPU broadphase environment bits on the session layer. Requires --local-floor.')
    floor.add_argument('--global-box', action='store_true', help='One static box under the entire grid.')
    parser.add_argument('--extra-static-boxes', action='store_true',
                        help='With --global-box, also add one isolated static box per environment.')
    parser.add_argument('--num_envs', type=int, default=1024)
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--profiles', type=int, default=4)
    parser.add_argument('--forced', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.profile_after_settle and not (args.mustard_settle and args.native_only):
        parser.error('--profile-after-settle requires --mustard-settle --native-only.')
    if args.env_bits is not None and not args.local_floor:
        parser.error('--env-bits 8 requires --local-floor. A global ground may miss boundary environments.')
    if args.parked_only and (args.native_only or args.mode == 'active'):
        parser.error('--parked-only requires native gravity and two comparison modes.')
    if args.mustard_settle and (args.inspect_support or args.mode == 'active'):
        parser.error('--mustard-settle requires native gravity and cannot run with --inspect-support.')
    if args.extra_static_boxes and not args.global_box:
        parser.error("--extra-static-boxes requires --global-box.")
    if args.match_four and (args.pool_size != 50 or args.min_types != 5 or args.forced < 2 or args.num_envs < 32):
        parser.error("--match-four needs --pool-size 50 --min-types 5 with batched resets.")
    if min(args.num_envs, args.repeats, args.steps, args.profiles) < 1 or not 1 <= args.forced <= args.num_envs:
        parser.error("Use positive counts and choose 1 <= forced <= num_envs.")
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args)
        print("PARK_DONE", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        app.close(wait_for_replicator=False, skip_cleanup=False)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)
