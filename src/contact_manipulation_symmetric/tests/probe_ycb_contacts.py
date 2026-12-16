"""Paired, open-loop finger closure and OSC position commands on a support plate.

Only the setup writes poses. The arm uses feedback to produce wrenches.
A separate actor per candidate keeps each collision representation immutable.
Run with the Isaac Lab Python interpreter, --headless --output DIR.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from types import SimpleNamespace

from probe_independent_reset import AppLauncher
from probe_mustard_shapes import set_mustard_shape


def run(args):
    import torch
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    import isaaclab.sim as sim_utils
    from isaaclab.utils.math import compute_pose_error, quat_apply, quat_apply_inverse, quat_mul
    from contact_manipulation_symmetric.config import object_pool

    if not args.mustard_only:
        object_pool.OBJECT_COPIES_PER_ASSET = 5  # Historical offset comparison needs five variants.
    copies = object_pool.OBJECT_COPIES_PER_ASSET
    from contact_manipulation_symmetric.config.ur5e import scene as assets
    from contact_manipulation_symmetric.config.ur5e.ur5e_env_cfg import UR5eContactManipulationEnvCfg
    from contact_manipulation_symmetric.mdp import rewards, events

    variants = [(i, mm, hulls) for i in range(6, 10)
                for mm, hulls in ([(20, 2), (5, 2)] if i < 8 else
                                  [(20, 1), (5, 1)] if i == 8 else [(20,32), (5,32), (5,8), (5,4), (5,1)])]
    if args.mustard_only:
        variants = [(9, 5, args.mustard_only)]
    slots = [i * copies + sum(t[0] == i for t in variants[:j]) for j, (i, _, _) in enumerate(variants)]
    distances = range(45, 76, 5) if args.mustard_only else [45, 60, 75]
    angles = (0, -15, 15, -45, 45, 90) if args.mustard_only else (0,)
    cases = [(mode, x, j) for mode in ['grasp', 'push'] for x in distances
             for j in range(len(variants))]
    if args.swap_pairs:
        # Repeat each offset comparison at the same environment IDs as its counterpart.
        cases = [(mode, x, j ^ 1 if j < 8 else j) for mode, x, j in cases]
    if args.swap_mustard:
        # Compare 32 vs 8 pieces at both environment IDs, holding the offset at 5 mm.
        ids_by_shape = {h: j for j, (i, mm, h) in enumerate(variants) if i == 9 and mm == 5}
        a, b = ids_by_shape[32], ids_by_shape[8]
        cases = [(mode, x, {a: b, b: a}.get(j, j)) for mode, x, j in cases]
    yaws = [angle for angle in angles for _ in cases]
    cases = cases * len(angles)
    n = len(cases)
    cfg = UR5eContactManipulationEnvCfg()
    cfg.sim.device, cfg.sim.render_interval = args.device, 2**31-1
    cfg.scene.num_envs = n
    cfg.scene.shelf = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Shelf",
        spawn=sim_utils.CuboidCfg(size=(.40, .40, .025),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.005, rest_offset=0.)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., -2.)))
    cfg.scene.ground = None
    for slot, (_, mm, _) in zip(slots, variants):
        spec = cfg.scene.object_collection.rigid_objects[assets.OBJECT_NAMES[slot]]
        spec.spawn.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=mm / 1000.)
        spec.spawn.activate_contact_sensors = True
    share = assets.share_rigid_body_geometry

    def isolated(stage, template_path, output_path, **kwargs):
        for slot, (i, _, pieces) in zip(slots, variants):
            if i == 9:
                root = stage.GetPrimAtPath(template_path + '/' + assets.OBJECT_NAMES[slot])
                mesh, = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)]
                set_mustard_shape(mesh, pieces)
        # Each variant must preserve its own mesh approximation and offset.
        return share(stage, template_path, output_path, object_assets=None)

    assets.share_rigid_body_geometry = isolated
    sim = sim_utils.SimulationContext(cfg.sim)
    scene = InteractiveScene(cfg.scene)
    sim.reset()
    scene.reset()
    env = SimpleNamespace(scene=scene, device=sim.device, num_envs=n, cfg=cfg, sim=sim)
    robot, pool, plate = scene['robot'], scene['object_collection'], scene['shelf']
    events.configure_hand_action_limits(env)
    arm = cfg.actions.arm_action.class_type(cfg.actions.arm_action.copy(), env)
    hand = cfg.actions.hand_action.class_type(cfg.actions.hand_action.copy(), env)
    q = robot.data.default_joint_pos.clone()
    q[:, robot.joint_names.index('wrist_3_joint')] += math.pi / 2
    hand.process_actions(q.new_full((n, 6), -1 / cfg.actions.hand_action.scale))
    q[:, hand._driven_joint_ids] = hand._driven_targets
    robot.write_joint_state_to_sim(q, q * 0.)
    robot.set_joint_position_target(q)
    robot.reset()
    sim.forward()
    stage = sim_utils.get_current_stage()
    origin = stage.GetPrimAtPath('/World/envs/env_0')
    pads = rewards.tactile_pad_points(env)
    sensor = robot.body_names.index(assets.FORCE_TORQUE_BODY_NAME)
    arm_ids = robot.find_joints(list(assets.ARM_JOINT_NAMES), preserve_order=True)[0]
    links = robot.root_physx_view.link_paths
    hands = [i for i, p in enumerate(links[0]) if '/ROASRightHand/' in p]
    pad_ids = [hands.index(robot.body_names.index(name)) for name in assets.TACTILE_BODY_NAMES]
    dt = sim.get_physics_dt()
    decimation = cfg.decimation
    assert math.isclose(dt * decimation, .02) and len(hands) == 32

    def vertices(path, upright):
        body = stage.GetPrimAtPath(str(path))
        cols = [p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
        if not cols:
            return None
        pts, _ = assets._object_support_vertices(body, cols, upright, reference_frame=origin)
        return q.new_tensor(pts)

    def hand_points(i):
        v = vertices(links[0][i], (1., 0., 0., 0.))
        if v is not None:
            return robot.data.body_link_pos_w[0,i] + quat_apply(robot.data.body_link_quat_w[0,i].expand(len(v),-1), v)

    hand_v = torch.cat([v for i in hands if (v := hand_points(i)) is not None])
    normal = quat_apply(robot.data.body_link_quat_w[0, hands[pad_ids[0]]][None], q.new_tensor([[0.,0.,1.]]))[0]
    assert abs(float(normal[2])) < .05
    normal[2] = 0.
    normal /= normal.norm()
    tangent = pads[0,5:].mean(0) - pads[0,0]
    tangent -= normal * tangent.dot(normal)
    tangent /= tangent.norm()
    paths = pool.root_physx_view.prim_paths
    offsets = pool.root_physx_view.get_contact_offsets()
    obj_vertices = {}
    for slot, (i, mm, pieces) in zip(slots, variants):
        path = paths[slot*n]
        assert assets.OBJECT_NAMES[slot] in path
        count = pool._physics_sim_view.create_rigid_body_view(path).max_shapes
        assert count == pieces and (offsets[slot*n:(slot+1)*n, :count] == mm / 1000.).all(), (slot, count, mm)
        if i not in obj_vertices:
            obj_vertices[i] = vertices(path, assets.OBJECT_SPECS[slot].upright_quat)

    def place(i, x, angle):
        v = obj_vertices[i]
        width = v.amax(0) - v.amin(0)
        yaw = math.atan2(float(normal[1]), float(normal[0])) - (math.pi/2 if width[0]>width[1] else 0)
        yaw += math.radians(angle)
        rot = q.new_tensor([[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]])
        v = quat_apply(rot.expand(len(v), -1), v)
        lo, hi = v.amin(0), v.amax(0)
        contact = pads[0,0] + tangent * (x / 1000.)
        center = contact - .5*(lo+hi)
        top = torch.minimum(hand_v[:,2].min() - .015, contact[2] - .5*width[2])
        if args.mustard_only:
            # Match the training spawn rule, including the cooked bottom below the authored mesh.
            from contact_manipulation_symmetric.placement.sampling import object_spawn_height
            center[2] = object_spawn_height(
                SimpleNamespace(shelf_top=float(top), spawn_height_offset=.001),
                SimpleNamespace(asset_name=assets.ASSET_SPECS[i].name, lower=lo))
        else:
            center[2] = top + .001 - lo[2]
        mask = ((hand_v - contact) @ tangent).abs() < ((v - .5*(lo+hi)) @ tangent).abs().max() + .005
        mask &= (hand_v[:,2] >= top) & (hand_v[:,2] <= top + width[2] + .001)
        center += normal * ((hand_v[mask] @ normal).max() + .001 - center.dot(normal) - (v @ normal).min())
        support = center + (lo+hi)*.5
        support[2] = top - .0125
        rotation = quat_mul(rot, q.new_tensor([assets.ASSET_SPECS[i].upright_quat]))[0]
        return center-scene.env_origins[0], rotation, support-scene.env_origins[0]

    placements = {(i,x,a): place(i,x,a) for i in obj_vertices for x in distances for a in angles}
    ids = torch.arange(n, device=sim.device)
    selected = torch.tensor([slots[j] for _, _, j in cases], device=sim.device)
    is_push = torch.tensor([mode == 'push' for mode, _, _ in cases], device=sim.device)
    obj = pool.data.default_object_state.clone()
    obj[:,:,:3] += scene.env_origins[:,None]
    table = plate.data.default_root_state.clone()
    filt, hand_paths, headers = [], [], []
    for row, (mode, x, j) in enumerate(cases):
        i, mm, pieces = variants[j]
        slot = slots[j]
        center, rot, support = placements[i,x,yaws[row]]
        obj[row,slot,:3], obj[row,slot,3:7] = center + scene.env_origins[row], rot
        table[row,:3] = support + scene.env_origins[row]
        path = paths[slot*n+row]
        assert f'/env_{row}/' in path
        filt.extend([[path] for _ in hands])
        hand_paths.extend(str(links[row][k]) for k in hands)
        headers.append(dict(row=row, mode=mode, along_mm=x, asset=assets.ASSET_SPECS[i].name,
                            offset_mm=mm, hulls=pieces, mass_kg=float(pool.data.default_mass[row,slot,0])))
        if args.mustard_only:
            headers[-1]['yaw_deg'] = yaws[row]
    pool.parked_mask = torch.zeros((n, pool.num_objects), device=sim.device, dtype=torch.bool)
    pool.set_active_objects(selected[:,None]==torch.arange(pool.num_objects,device=sim.device), dynamic_parking=True)
    pool.write_object_state_to_sim(obj)
    pool.refresh_parking(ids, cfg.sim.gravity)
    plate.write_root_state_to_sim(table)
    sim.forward()
    view = robot._physics_sim_view.create_rigid_contact_view(hand_paths, filter_patterns=filt,
                                                            max_contact_data_count=65536)
    assert view.filter_count == 1 and list(view.sensor_paths) == hand_paths
    s0 = robot.data.body_link_pos_w[:,sensor].clone()
    q0 = robot.data.body_link_quat_w[:,sensor].clone()
    print('READY', len(cases), len(hands), normal, tangent, flush=True)
    records, poses = [], []
    def smooth(z):
        v = max(0., min(1., z))
        return v**3*(10. - 15.*v + 6.*v*v)
    def cap(v, limit):
        return v * (limit / torch.linalg.vector_norm(v,dim=1,keepdim=True).clamp_min(limit))

    # 0–2 s setup, 2–3.5 s half closure, 4.5–6 s full closure, 6–8 s hold, 8–9.5 s open.
    sub = torch.arange(128,device=sim.device)
    for step in range(round(10.3 / dt)):
        if step % decimation == 0:
            t = (step+decimation)*dt
            grip = .5*smooth((t-2)/1.5) + .5*smooth((t-4.5)/1.5) - smooth((t-8)/1.5)
            thumb = smooth(t-1) - smooth((t-8)/1.5)
            fingers = q.new_full((n,6), grip)
            fingers[:,0] = thumb
            fingers[is_push] = 0.
            hand.process_actions((2*fingers-1)/cfg.actions.hand_action.scale)
            pos = robot.data.body_link_pos_w[:,sensor]
            rot = robot.data.body_link_quat_w[:,sensor]
            vel = robot.data.body_link_lin_vel_w[:,sensor]
            omega = robot.data.body_com_ang_vel_w[:,sensor]
            move = .012*smooth((t-.6)/1.6) + .048*smooth((t-2.2)/1.6)
            force = cap(300*(s0-pos) - 40*vel, 20.)
            push = cap(80*(s0+move*normal-pos) - 12*vel, 1.8)
            force[is_push] = push[is_push]
            _, error = compute_pose_error(pos,rot,pos,q0)
            torque = cap(2*error - .1*omega, 2.)
            push_tau = cap(.5*error - .02*omega, 1.5)
            if records:
                lever = rewards.tactile_pad_points(env)[:,5:].mean(1) - pos
                push_tau += torch.cross(lever, push, dim=-1) * (records[-1][:,0:1] > .01)
            torque[is_push] = push_tau[is_push]
            arm.process_actions(torch.cat([quat_apply_inverse(rot,v) for v in (force,torque)],1)
                                / q.new_tensor(cfg.actions.arm_action.wrench_scale))
        arm.apply_actions()
        hand.apply_actions()
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        forces = view.get_contact_force_matrix(dt=dt).view(n,len(hands),3).norm(dim=-1)
        f, _, _, gap, count, start = view.get_contact_data(dt=dt)
        idx = (start.reshape(-1,1).long() + sub).clamp(0,len(f)-1)
        valid = (sub < count.reshape(-1,1)) & (f.flatten()[idx] > .01)
        depth = torch.where(valid, -gap.flatten()[idx]*1000., 0.).reshape(n,-1).amax(1)
        p = pool.data.object_link_pos_w[ids,selected]
        poses.append(pool.data.object_link_pose_w[ids,selected])
        records.append(torch.stack([forces.sum(1), depth, (forces[:,pad_ids] > cfg.mdp.tactile_threshold).sum(1),
                                    robot.data.joint_vel[:,arm_ids].abs().amax(1),
                                    (p[:,:2]-obj[ids,selected,:2]).norm(dim=-1)*1000.,
                                    (p[:,2]-obj[ids,selected,2])*1000.,
                                    pool.data.object_com_lin_vel_w[ids,selected].norm(dim=1),
                                    count.view(n,-1).amax(1), count.sum().expand(n)], dim=-1))
        if step+1 in (round(1/dt), round(4/dt), round(8/dt), round(10.3/dt)):
            print('STEP',step+1,'peak penetration (mm)',float(torch.stack(records)[:,:,1].amax()),flush=True)

    trace = torch.stack(records).cpu().numpy()
    assert np.isfinite(trace).all() and trace[:,:,7].max() <= len(sub) and trace[:,:,8].max() < len(f)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'trials.csv').open('x') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(headers[0]))
        writer.writeheader()
        writer.writerows(headers)
    np.savez_compressed(args.output/'trace.npz', trace=trace, dt=dt, object_initial=obj[ids,selected].cpu().numpy(),
                        env_origins=scene.env_origins.cpu().numpy(), poses=torch.stack(poses).cpu().numpy(),
                        plate=table.cpu().numpy())
    print("TRIALS_DONE", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    swap = parser.add_mutually_exclusive_group()
    swap.add_argument('--swap-pairs', action='store_true')
    swap.add_argument('--swap-mustard', action='store_true')
    swap.add_argument('--mustard-only', type=int, choices=(8,12,16,20,24,32),
                      help='Use one shape in identical palm offsets and yaw cases with corrected spawn height.')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False, skip_cleanup=True)
