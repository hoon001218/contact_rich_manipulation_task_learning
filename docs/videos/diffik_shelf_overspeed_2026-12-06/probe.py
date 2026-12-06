"""Paired DiffIK shelf-front, downward and unsupported-grasp press tests."""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

repository = Path.cwd()
sys.path[:0] = [str(repository / "src/contact_manipulation_diffik"),
               *(str(repository / "IsaacLab/source" / package) for package in
                 ("isaaclab", "isaaclab_tasks", "isaaclab_rl"))]
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--record", action="store_true")
parser.add_argument("--mode", choices=("all","bare","front","grasp"), default="all")
parser.add_argument("--calibration", type=Path, help="Reuse the numeric selection for recording.")
parser.add_argument("--record-repeats", type=int, default=1)
parser.add_argument("--down-results", type=Path, help="Reuse a validated downward sweep.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.record
app = AppLauncher(args).app


def run():
    import imageio.v2 as imageio
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.utils.math import compute_pose_error, quat_apply, quat_apply_inverse

    prefix = "contact_manipulation_diffik"
    scene = importlib.import_module(prefix + ".config.ur5e.scene")
    env_module = importlib.import_module(prefix + ".env_cfg")
    events = importlib.import_module(prefix + ".mdp.events")
    rewards = importlib.import_module(prefix + ".mdp.rewards")
    cfg = env_module.DiffIKEnvCfg()
    sim_cfg = cfg.sim.copy()
    sim_cfg.device, sim_cfg.render_interval = args.device, 2**31-1
    sim = sim_utils.SimulationContext(sim_cfg)
    dt = sim.get_physics_dt()
    assert dt == .01 and cfg.decimation == 2
    stage = sim_utils.get_current_stage()
    namespace = "/World/envs/env_0"
    sim_utils.create_prim(namespace, "Xform")
    robot_cfg = cfg.scene.robot.copy()
    robot_cfg.prim_path = namespace + "/Robot"
    robot = Articulation(robot_cfg)
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    shelf_cfg = cfg.scene.shelf.copy()
    shelf_cfg.prim_path = namespace + "/Shelf"

    shelf = RigidObject(shelf_cfg)
    fixtures = {"can": ("can_1", False)}
    names = tuple(fixtures)
    pool = scene.make_object_collection_cfg().rigid_objects
    objects = {}
    for i, name in enumerate(names):
        asset, fixed = fixtures[name]
        obj_cfg = pool[asset].copy()
        if fixed:
            obj_cfg.spawn.rigid_props.kinematic_enabled = True
        obj_cfg.prim_path = f"{namespace}/TestObject_{i}"
        obj_cfg.init_state.pos = (0., 3. + i, .20)
        obj_cfg.spawn.activate_contact_sensors = True
        objects[name] = RigidObject(obj_cfg)

    platform_cfg = RigidObjectCfg(
        prim_path="/World/AcquisitionSupport",
        spawn=sim_utils.CuboidCfg(size=(.080,.080,.030),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,3.,-4.)),
    )
    platform = RigidObject(platform_cfg)
    materials = cfg.scene.shared_geometry.spawn
    for category, paths in (("hand", [robot_cfg.prim_path+"/ROASRightHand"]),
                            ("shelf", [shelf_cfg.prim_path, platform.cfg.prim_path]),
                            ("object", [obj.cfg.prim_path for obj in objects.values()])):
        material_cfg = getattr(materials, f"{category}_contact_material")
        mat_path = f"/World/DiagnosticMaterials/{category}"
        material_cfg.func(mat_path, material_cfg)
        for path in paths:
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(
                UsdShade.Material(stage.GetPrimAtPath(mat_path)),
                bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
    light = sim_utils.DomeLightCfg(intensity=1700., color=(.93,.95,1.))
    light.func("/World/DiagnosticLight", light)
    camera = None
    if args.record:
        camera = Camera(CameraCfg(prim_path="/World/ComparisonCamera", width=640, height=480,
            data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                focal_length=24., horizontal_aperture=24., clipping_range=(.01,15.))))
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    rules = scene._shelf_rules(bounds, stage.GetPrimAtPath(shelf_cfg.prim_path), (0.,0.,0.), cfg.spawn_rules)
    panels = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(shelf_cfg.prim_path), Usd.TraverseInstanceProxies()):
        collision = UsdPhysics.CollisionAPI(prim)
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or collision.GetCollisionEnabledAttr().Get() is False:
            continue
        try:
            lo,hi=scene._range_bounds(bounds.ComputeWorldBound(prim))
        except ValueError:
            continue
        if hi[0]-lo[0] > .25 and hi[1]-lo[1] > .50 and 0 < hi[2]-lo[2] < .06:
            panels.append((lo,hi))
    slab_low, slab_high = min(panels, key=lambda face: abs(face[1][2] - rules.shelf_top))
    sim.reset()
    env = SimpleNamespace(scene={"robot": robot}, num_envs=1, device=sim.device, sim=sim, cfg=cfg)
    events.configure_hand_action_limits(env)
    arm = cfg.actions.arm_action.class_type(cfg.actions.arm_action.copy(), env)
    hand = cfg.actions.hand_action.class_type(cfg.actions.hand_action.copy(), env)
    arm_ids, arm_names = robot.find_joints(list(scene.ARM_JOINT_NAMES), preserve_order=True)
    initial_q = robot.data.default_joint_pos.clone()
    initial_q[:, robot.joint_names.index("wrist_3_joint")] += math.pi/2
    zeros_q = torch.zeros_like(initial_q)
    raw_hand = initial_q.new_full((1, 6), -1/cfg.actions.hand_action.scale)
    hand.process_actions(raw_hand)
    initial_q[:, list(hand._driven_joint_ids)] = hand._driven_targets
    default_root = robot.data.default_root_state.clone()
    sensor_id = robot.body_names.index(scene.FORCE_TORQUE_BODY_NAME)
    hand_paths = [str(path) for path in robot.root_physx_view.link_paths[0] if "/ROASRightHand/" in str(path)]
    hand_names = [path.rsplit("/",1)[-1] for path in hand_paths]
    assert len(hand_paths) > 17
    def pair(path):
        view = robot._physics_sim_view.create_rigid_contact_view(
            hand_paths, filter_patterns=[[str(path)]]*len(hand_paths), max_contact_data_count=0)
        assert list(view.sensor_paths) == hand_paths and view.filter_count == 1
        return view
    shelf_pair = pair(shelf.root_physx_view.prim_paths[0])
    object_pairs = {k:pair(v.root_physx_view.prim_paths[0]) for k,v in objects.items()}
    object = objects["can"]
    shelf_path = str(shelf.root_physx_view.prim_paths[0])
    object_path = str(object.root_physx_view.prim_paths[0])
    platform_path = str(platform.root_physx_view.prim_paths[0])
    object_shelf = robot._physics_sim_view.create_rigid_contact_view(
        [object_path], filter_patterns=[[shelf_path]], max_contact_data_count=0)
    object_platform = robot._physics_sim_view.create_rigid_contact_view(
        [object_path], filter_patterns=[[platform_path]], max_contact_data_count=0)
    assert object_shelf.filter_count == object_platform.filter_count == 1
    reference = stage.GetPrimAtPath(namespace)

    def source_points(body_path, upright=(1.,0.,0.,0.)):
        body=stage.GetPrimAtPath(str(body_path))
        colliders=[p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                   if p.HasAPI(UsdPhysics.CollisionAPI)
                   and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
        if not colliders:
            return None
        v,_=scene._object_support_vertices(body,colliders,upright, reference_frame=reference)
        return initial_q.new_tensor(v)
    hand_geometry={}
    for path in hand_paths:
        vertices=source_points(path)
        if vertices is not None:
            hand_geometry[robot.body_names.index(path.rsplit("/",1)[-1])]=vertices

    def place_robot(root):
        arm.reset()
        hand.reset()
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(initial_q, zeros_q)
        robot.set_joint_position_target(initial_q)
        robot.set_joint_velocity_target(zeros_q)
        robot.set_joint_effort_target(zeros_q)
        robot.reset()
        sim.forward()

    shelf_initial = shelf.data.default_root_state.clone()
    can_initial = object.data.default_root_state.clone()
    platform_initial = platform.data.default_root_state.clone()
    opened = raw_hand.clone()
    shelf_top = float(slab_high[2])
    print("SHELF", list(slab_low), list(slab_high), "mass", shelf.root_physx_view.get_masses().tolist(), flush=True)

    def set_body(body, state):
        body.write_root_state_to_sim(state)
        body.reset()

    def initial_bodies(use_shelf, can_pose=None, platform_xyz=None):
        shelf_state = shelf_initial.clone()
        if not use_shelf:
            shelf_state[:, 1] -= 2.6
        can_state = can_initial.clone()
        stand_state = platform_initial.clone()
        if can_pose is not None:
            can_state[0, :7] = can_pose
        if platform_xyz is not None:
            stand_state[0, :3] = platform_xyz
        for body, state in ((shelf, shelf_state), (object, can_state), (platform, stand_state)):
            state[:, 7:] = 0
            set_body(body, state)

    def hand_points():
        return torch.cat([
            robot.data.body_link_pos_w[0, body] + quat_apply(
                robot.data.body_link_quat_w[:, body].expand(len(verts), -1), verts
            ) for body, verts in hand_geometry.items()
        ])

    def bare_fixture(kind, gap, lateral):
        root = default_root.clone()
        place_robot(root)
        if kind == "front":
            palm, _ = rewards.tactile_pad_frames(env)
            midpoint = (slab_low[2] + slab_high[2]) / 2
            root[0, 1] += lateral - palm[0, 0, 1]
            root[0, 2] += midpoint - palm[0, 0, 2]
            place_robot(root)
            points = hand_points()
            hit_slice = (points[:,2] >= slab_low[2] - .002) & (points[:,2] <= slab_high[2] + .002)
            if not bool(hit_slice.any()):
                raise RuntimeError("No hand collider crosses the front face height.")
            root[0,0] += slab_high[0] + gap - points[hit_slice, 0].min()
            target = initial_q.new_tensor([slab_high[0], lateral, midpoint])
            direction = initial_q.new_tensor([[-1, 0, 0]])
        else:
            points = hand_points()
            center = (points.amin(0)+points.amax(0))*.5
            x = slab_high[0] - .090
            root[0,0] += x - center[0]
            root[0,1] += lateral - center[1]
            place_robot(root)
            points = hand_points()
            inside = (points[:,0] >= slab_low[0]) & (points[:,0] <= slab_high[0])
            root[0,2] += shelf_top + gap - points[inside,2].min()
            target = initial_q.new_tensor([x,lateral,shelf_top+.04])
            direction = initial_q.new_tensor([[0,0,-1]])
        return root, target, direction

    def grasp_fixture(offset, extra_z=.041):
        root = default_root.clone()
        # Measured half-closed, sideways can acquisition from the original hand
        # contact experiment. Translate both rigid initial frames together.
        reference_pose = initial_q.new_tensor(
            [-.584729671,-.039252810,1.431226850,-.12467487,0.,0.,-.99219769])
        shift = initial_q.new_tensor([-.075, .020, shelf_top + extra_z - 1.430226803])
        root[0,:3] += shift
        can_pose = reference_pose.clone()
        can_pose[:3] += shift
        can_pose[:3] += initial_q.new_tensor(offset)
        stand_xyz = can_pose[:3].clone()
        stand_xyz[2] = shelf_top + extra_z - .015
        return root, can_pose, stand_xyz

    def sensor_pose():
        return robot.data.body_link_pos_w[:, sensor_id].clone(), robot.data.body_link_quat_w[:, sensor_id].clone()

    def hold_command(target):
        pos, quat = sensor_pose()
        pos_error, rot_error = compute_pose_error(pos, quat, *target, rot_error_type="axis_angle")
        return torch.cat((quat_apply_inverse(quat, pos_error), quat_apply_inverse(quat, rot_error)), dim=-1)

    def process(command, fingers):
        arm.process_actions(command / cfg.actions.arm_action.scale)
        hand.process_actions(fingers)

    def advance():
        start_joint = robot.data.joint_pos[0, arm_ids].clone()
        arm.apply_actions()
        hand.apply_actions()
        goal = robot.data.joint_pos_target[0, arm_ids].clone()
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        shelf.update(dt)
        object.update(dt)
        return goal - start_joint, goal

    def read_forces():
        hand_shelf = shelf_pair.get_contact_force_matrix(dt=dt).reshape(-1, 3).norm(dim=-1)
        hand_object = object_pairs["can"].get_contact_force_matrix(dt=dt).reshape(-1,3).norm(dim=-1)
        can_support = object_shelf.get_contact_force_matrix(dt=dt).reshape(-1,3).norm(dim=-1).sum()
        can_stand = object_platform.get_contact_force_matrix(dt=dt).reshape(-1,3).norm(dim=-1).sum()
        return hand_shelf, hand_object, can_support, can_stand

    def start_camera(target, kind):
        eye = target + target.new_tensor([.37,-.27,.23] if kind=="front" else [.28,-.32,.24])
        camera.set_world_poses_from_view(eye[None], target[None])
        for _ in range(3):
            sim.render()

    def prepare_grasp(use_shelf, setup):
        offset, fingers = setup
        root, can_pose, stand_xyz = grasp_fixture(offset)
        initial_bodies(use_shelf, can_pose, stand_xyz)
        place_robot(root)
        target_pose = sensor_pose()
        grip_cmd = opened.new_tensor([fingers])
        thumb = opened.clone()
        thumb[0, 0] = grip_cmd[0, 0]
        for tick in range(125):
            if tick < 42:
                hand_command = torch.lerp(opened, thumb, tick / 41)
            else:
                hand_command = torch.lerp(thumb, grip_cmd, min(1., (tick-42) / 63))
            process(hold_command(target_pose), hand_command)
            for _ in range(2):
                advance()
        pos_before = object.data.root_pos_w[0].clone()
        set_body(platform, platform_initial)
        sim.forward()
        valid = []
        poses = []
        forces = []
        for _ in range(12):
            process(hold_command(target_pose), grip_cmd)
            for _ in range(2):
                advance()
            hand_shelf, hand_object, can_shelf, can_stand = read_forces()
            thumb_n = sum(float(f) for name, f in zip(hand_names, hand_object) if "thumb" in name)
            finger_n = sum(float(f) for name, f in zip(hand_names, hand_object)
                           if any(finger in name for finger in ("index","middle","ring","little")))
            poses.append(object.data.root_pos_w[0].clone())
            forces.append([thumb_n, finger_n, float(can_shelf), float(can_stand)])
            valid.append(thumb_n > .2 and finger_n > .2 and max(float(can_shelf),float(can_stand)) < .02)
        positions = torch.stack(poses)
        drift = float(torch.linalg.vector_norm(positions-pos_before, dim=-1).max())
        last = forces[-1]
        ok = all(valid[-8:]) and drift < .012
        print("GRIP", use_shelf, setup, "ok", ok, "drift", round(drift,5), "last", last, flush=True)
        return ok, grip_cmd, drift, forces

    snapshots = {}

    def restore_grasp(use_shelf, setup):
        key = tuple(tuple(part) for part in setup)
        if key not in snapshots:
            ok, fingers, drift, validation = prepare_grasp(True, setup)
            if not ok:
                return None
            snapshots[key] = {
                "robot": robot.data.root_state_w.clone(),
                "joints": robot.data.joint_pos.clone(),
                "joint_velocities": robot.data.joint_vel.clone(),
                "object": object.data.root_state_w.clone(),
                "fingers": fingers,
                "grip": {"certified": ok, "max_unsupported_drift_m": drift,
                         "support_validation": validation},
            }
        state = snapshots[key]
        initial_bodies(use_shelf)
        arm.reset()
        hand.reset()
        robot.write_root_state_to_sim(state["robot"].clone())
        robot.write_joint_state_to_sim(state["joints"].clone(),state["joint_velocities"].clone())
        robot.set_joint_position_target(state["joints"])
        zeros = torch.zeros_like(state["joints"])
        robot.set_joint_velocity_target(zeros)
        robot.set_joint_effort_target(zeros)
        robot.reset()
        set_body(object,state["object"].clone())
        sim.forward()
        return state

    def trial(kind, fixture, delta, use_shelf, *, setup=None, captures=None, replay=None):
        grip = None
        if kind == "grasp":
            state=restore_grasp(use_shelf,setup)
            if state is None:
                return None, None, None
            grip, fingers=state["grip"],state["fingers"]
            target = object.data.root_pos_w[0].clone()
            target[2] = shelf_top + .08
            direction = initial_q.new_tensor([[0,0,-1]])
        else:
            root, target, direction = fixture
            initial_bodies(use_shelf)
            place_robot(root)
            fingers = opened
        p0, orientation = sensor_pose()
        obj0 = object.data.root_pos_w[0].clone()
        sb = shelf.data.root_pos_w[0].clone()
        if captures is not None:
            captures.mkdir(parents=True, exist_ok=True)
            start_camera(target, kind)
        push = torch.cat((quat_apply_inverse(orientation,direction)*delta, initial_q.new_zeros((1,3))),1)
        zero = torch.zeros_like(push)
        commands = replay if replay is not None else [zero]*5 + [push]*24 + [zero]*8
        rows = []
        for i in range(len(commands)*2):
            if i%2==0:
                process(commands[i//2], fingers)
            correction, goal = advance()
            hand_shelf, hand_object, object_support, stand_support = read_forces()
            vector = torch.cat((
                robot.data.joint_vel[0, arm_ids], correction, goal,
                robot.data.body_link_pos_w[0, sensor_id]-p0[0],
                robot.data.body_link_lin_vel_w[0,sensor_id],
                object.data.root_pos_w[0]-obj0, arm.processed_actions[0],
                (shelf.data.root_pos_w[0]-sb).norm().reshape(1), hand_shelf, hand_object,
                object_support.reshape(1), stand_support.reshape(1),
            )).cpu().tolist()
            n = len(hand_paths)
            hs = vector[34:34+n]
            ho = vector[34+n:34+2*n]
            thumb_force = sum(f for name,f in zip(hand_names,ho) if "thumb" in name)
            finger_force = sum(f for name,f in zip(hand_names,ho)
                               if any(part in name for part in ("index","middle","ring","little")))
            rows.append({
                "qdot":vector[:6], "ik_delta_rad":vector[6:12], "joint_position_target_rad":vector[12:18],
                "eef_offset_m":vector[18:21], "eef_velocity_m_s":vector[21:24],
                "object_displacement_m":vector[24:27], "command":vector[27:33],
                "shelf_displacement_m":vector[33], "shelf_force_n":sum(hs), "object_force_n":sum(ho),
                "object_shelf_force_n":vector[-2],"object_stand_force_n":vector[-1],
                "hand_shelf_links":[name for name,f in zip(hand_names,hs) if f>.02],
                "hand_object_links":[name for name,f in zip(hand_names,ho) if f>.02],
                "grip_valid":(thumb_force>.2 and finger_force>.2) if kind=="grasp" else None,
                "contact_force_n":sum(hs)+vector[-2],
                "time_s":round((i+1)*dt, 4), "policy_sample":i%2==1,
                "phase":"hold" if i<10 else "press" if i<58 else "settle",
            })
            if captures is not None and i%2==1:
                sim.render()
                camera.update(dt,force_recompute=True)
                imageio.imwrite(captures / f"frame_{i:04d}.png",
                                camera.data.output["rgb"][0,:,:,:3].cpu().numpy())
        return rows, grip, commands

    def summarize(samples):
        def peak(policy):
            rows = [row for row in samples if not policy or row["policy_sample"]]
            sample = max(rows,key=lambda s:max(map(abs,s["qdot"])))
            joint = max(range(6),key=lambda j:abs(sample["qdot"][j]))
            return dict(speed=abs(sample["qdot"][joint]), joint=arm_names[joint],time_s=sample["time_s"])
        def first(fn):
            return next((s["time_s"] for s in samples if fn(s)), None)
        def at_time(t):
            return next((s for s in samples if s["time_s"]==t), None)
        first_shelf=first(lambda s:s["shelf_force_n"]>.02)
        first_object_shelf=first(lambda s:s["object_shelf_force_n"]>.02)
        first_over=first(lambda s:s["policy_sample"] and max(map(abs,s["qdot"]))>1)
        return {
            "physics":peak(False),"policy":peak(True),
            "first_hand_shelf_s":first_shelf,"first_object_shelf_s":first_object_shelf,
            "first_policy_overspeed_s":first_over,
            "first_hand_shelf_links": at_time(first_shelf)["hand_shelf_links"] if first_shelf else [],
            "gripped_at_object_contact":at_time(first_object_shelf)["grip_valid"] if first_object_shelf else None,
            "peak_hand_shelf_N":max(x["shelf_force_n"] for x in samples),
            "peak_object_shelf_N":max(x["object_shelf_force_n"] for x in samples),
            "peak_shelf_displacement_m":max(x["shelf_displacement_m"] for x in samples),
        }

    def paired(kind, fixture, delta, setup=None, captures=None):
        free, a, cmds = trial(kind, fixture, delta, False, setup=setup,
                              captures=captures/"free" if captures else None)
        if free is None:
            return None
        hit, b, _ = trial(kind, fixture, delta, True, setup=setup, replay=cmds,
                         captures=captures/"contact" if captures else None)
        if hit is None:
            return None
        free_stats, hit_stats = summarize(free), summarize(hit)
        first_h = hit_stats["first_hand_shelf_s"]
        first_o = hit_stats["first_object_shelf_s"]
        contact_time = min([x for x in (first_h,first_o) if x is not None], default=None)
        first_over = hit_stats["first_policy_overspeed_s"]
        prej = max([max(abs(x-y) for x,y in zip(a["qdot"],b["qdot"]))
                    for a,b in zip(free,hit) if contact_time is None or a["time_s"]<contact_time], default=0)
        clean = first_h is not None if kind!="grasp" else (
            first_o is not None and hit_stats["gripped_at_object_contact"] and
            (first_h is None or first_h>first_o))
        clean = (clean and contact_time>=.11 and prej<.02 and
                 free_stats["first_hand_shelf_s"] is None and free_stats["first_object_shelf_s"] is None)
        result = {"kind":kind,"delta_m":delta,"free":free_stats,"shelf":hit_stats,
                  "precontact_qdot_difference":prej,"first_contact_s":contact_time,"clean_pair":clean,
                  "hold_free":a,"hold_shelf":b}
        if kind == "grasp" and first_o is not None:
            through_object = [
                (max(map(abs,h["qdot"])), max(map(abs,f["qdot"])), h["time_s"])
                for f,h in zip(free,hit) if h["policy_sample"] and h["time_s"] >= first_o
                and (first_h is None or h["time_s"] < first_h)
            ]
            result["object_only_peak"] = max(through_object,default=None)
        if captures is not None:
            doc = {"title":kind,"physics_dt":dt,"velocity_limit_rad_s":1.0,"joint_names":arm_names,
                   "env_labels":["Shelf out of path","Production shelf"],"command_frame":"F/T sensor",
                   "summary":result,"samples":[{"physics_sample_index":i,"time_s":a["time_s"],
                       "policy_sample":a["policy_sample"],"envs":[a,b]} for i,(a,b) in enumerate(zip(free,hit))]}
            (captures/"measurements.json").write_text(json.dumps(doc))
        print("PAIR", kind, delta, clean, "free", round(free_stats["policy"]["speed"],3),
              "hit",round(hit_stats["policy"]["speed"],3), "contact", contact_time, "over", first_over,
              "shelf links",hit_stats["first_hand_shelf_links"],"pre",round(prej,5),flush=True)
        return result

    args.output.mkdir(parents=True,exist_ok=True)
    if args.calibration:
        report = json.loads(args.calibration.read_text())
    else:
        report = {"shelf_bounds":[slab_low,slab_high],"physics_dt":dt,"policy_dt":dt*2,"trials":[],"selected":{}}
        if args.mode in ("all","bare","front"):
            conditions = ("front",) if args.mode == "front" else ("front","down")
            for kind in conditions:
                if kind=="down" and args.down_results:
                    previous=json.loads(args.down_results.read_text())
                    report["trials"].extend(r for r in previous["trials"] if r["kind"]=="down")
                    report["selected"][kind]=previous["selected"][kind]
                    continue
                for gap,lateral in ((.010,0),(.014,.045)):
                    fixture=bare_fixture(kind,gap,lateral)
                    print("FIXTURE",kind,[float(v) for v in fixture[0][0,:7]],flush=True)
                    for delta in (.006,.010,.015,.020,.025,.030):
                        result=paired(kind,fixture,delta)
                        result.update(gap_m=gap,lateral_m=lateral)
                        report["trials"].append(result)
                eligible=[r for r in report["trials"] if r["kind"]==kind and r["clean_pair"]]
                if eligible:
                    report["selected"][kind]=max(eligible,key=lambda r:(
                        r["free"]["policy"]["speed"]<=1<r["shelf"]["policy"]["speed"] and
                        r["shelf"]["first_policy_overspeed_s"]>=r["first_contact_s"],
                        r["shelf"]["policy"]["speed"]-r["free"]["policy"]["speed"]))
                (args.output/"sweep.json").write_text(json.dumps(report,indent=2))
        if args.mode in ("all","grasp"):
            candidates=[
                ((0,0,0),[2,0,0,0,0,0]),
                ((0,0,0),[2,.4,.4,.4,.4,.4]),
                ((-.006,0,0),[2,.35,.35,.35,.35,.35]),
                ((0,.007,0),[2,.6,.6,.6,.6,.6]),
                ((0,-.004,0),[2,.3,.45,.35,.3,.2]),
                ((.007,.004,0),[2,.6,1.0,.8,.55,.3]),
            ]
            for setup in candidates:
                if restore_grasp(True,setup) is None:
                    continue
                for delta in (.008,.014,.020,.026,.032):
                    row=paired("grasp",None,delta,setup=setup)
                    if row:
                        row["setup"]=setup
                        report["trials"].append(row)
                eligible=[r for r in report["trials"] if r["kind"]=="grasp" and r["clean_pair"]]
                if eligible:
                    report["selected"]["grasp"]=max(eligible,key=lambda r:(
                        bool(r.get("object_only_peak")) and r["object_only_peak"][0]>1
                        and r["free"]["policy"]["speed"]<=1,
                        (r["object_only_peak"][0]-r["object_only_peak"][1]) if r.get("object_only_peak") else -1))
                    if any(r.get("object_only_peak") and r["object_only_peak"][0]>1
                           and r["free"]["policy"]["speed"]<=1 for r in eligible):
                        break
            (args.output/"sweep.json").write_text(json.dumps(report,indent=2))

    if args.record:
        for kind in ("front", "grasp", "down"):
            if kind not in report["selected"] or args.mode not in (
                "all", kind, "bare" if kind != "grasp" else "grasp",
            ):
                continue
            row = report["selected"][kind]
            if kind == "front":
                eligible = [r for r in report["trials"] if r["kind"] == kind and r["clean_pair"]
                            and r["shelf"]["first_policy_overspeed_s"] is not None]
                if eligible:
                    row = max(eligible, key=lambda r: r["shelf"]["policy"]["speed"])
            fixture = None if kind=="grasp" else bare_fixture(kind,row["gap_m"],row["lateral_m"])
            for attempt in range(args.record_repeats):
                captures = args.output / kind / f"attempt_{attempt+1}"
                result = paired(kind,fixture,row["delta_m"],setup=row.get("setup"),captures=captures)
                if result is None or not result["clean_pair"]:
                    continue
                if kind == "grasp" or result["shelf"]["first_policy_overspeed_s"] is not None:
                    break

try:
    run()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close(wait_for_replicator=False)
