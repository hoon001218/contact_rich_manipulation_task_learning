"""Measure the production DiffIK and UR5e drive without a learned policy.

Run from the repository root with Isaac Lab and pass --headless --device cuda:0.
The fixed test shelf, initial joint states and object fixtures are written only
between trials. Each sample uses ordinary PhysX actuation and contact.
"""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

repository = Path.cwd()
sys.path[:0] = [str(repository / "src/contact_manipulation_diffik"),
               *(str(repository / "IsaacLab/source" / package) for package in
                 ("isaaclab", "isaaclab_tasks", "isaaclab_rl"))]
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--record", action="store_true")
parser.add_argument("--summary", type=Path, help="Sweep JSON with selected cases to render.")
parser.add_argument("--reuse-pairs", type=Path, help="Reuse the on-shelf sweep from a prior validated run.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.record
app = AppLauncher(args).app


def run():
    import imageio.v2 as imageio
    import torch
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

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
    shelf_cfg.spawn.rigid_props.kinematic_enabled = True
    shelf = RigidObject(shelf_cfg)
    fixtures = {"can": ("can_1", False), "fixed_can": ("can_1", True),
                "box": ("ycb_004_sugar_box", False)}
    names = tuple(fixtures)
    catalog = {spec.name: spec for spec in scene.ASSET_SPECS}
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

    materials = cfg.scene.shared_geometry.spawn
    for category, paths in (("hand", [robot_cfg.prim_path+"/ROASRightHand"]),
                            ("shelf", [shelf_cfg.prim_path]),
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
    object_geometry={name:source_points(obj.root_physx_view.prim_paths[0],catalog[fixtures[name][0]].upright_quat)
                     for name,obj in objects.items()}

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

    def fixture(name, depth_m, side_m, gap_m):
        place_robot(default_root)
        points, normals = rewards.tactile_pad_frames(env)
        point, normal = points[0,0], normals[0,0].clone()
        normal[2] = 0.
        normal /= normal.norm()
        lateral=torch.cross(initial_q.new_tensor([0.,0.,1.]),normal,dim=-1)
        vertices=object_geometry[name]
        low,high=vertices.amin(0),vertices.amax(0)
        mid=(low+high)*.5
        center=point.new_tensor([rules.x_range[1]-.14,.090,0.])-mid
        center[2]=rules.shelf_top-low[2]+cfg.spawn_rules.spawn_height_offset
        palm=center+mid+normal*((vertices-mid)@normal).min()+side_m*lateral
        palm[2]=center[2]+high[2]-depth_m
        # Park the palm marginally away from all enabled hand shape bounds in
        # the object's height/projected width before starting dynamics.
        half_span=((vertices-mid)@lateral).abs().max()
        front=palm@normal
        for body_id,vertex in hand_geometry.items():
            xyz=robot.data.body_link_pos_w[0,body_id]+quat_apply(
                robot.data.body_link_quat_w[:,body_id].expand(len(vertex),-1),vertex)
            xyz=xyz+(palm-point)
            in_range=(((xyz-(center+mid))@lateral).abs()<=half_span+.001)
            in_range&=(xyz[:,2]>=rules.shelf_top)&(xyz[:,2]<=center[2]+high[2]+.002)
            if bool(in_range.any()): front=torch.maximum(front, (xyz[in_range]@normal).max())
        root=default_root.clone()
        root[0,:3]+=palm-point-normal*(gap_m+front-palm@normal)
        return root, normal, center, center+mid, float(front-palm@normal)

    def place_objects(name, center, present):
        for k,obj in objects.items():
            s=obj.data.default_root_state.clone()
            if present and k==name:
                s[0,:3]=center
                s[0,3:7]=s.new_tensor(catalog[fixtures[name][0]].upright_quat)
            s[:,7:]=0.
            obj.write_root_state_to_sim(s)
            obj.reset()
        sim.forward()

    def configure_camera(mid):
        target=mid+mid.new_tensor([.025,-.028,.043])
        eye=target+target.new_tensor([.33,-.23,.17])
        camera.set_world_poses_from_view(eye[None],target[None])
        for _ in range(3): sim.render()

    def peak(samples, policy_only=False):
        return max((max(map(abs, x["qdot"])) for x in samples
                    if not policy_only or x["policy_sample"]), default=0.0)

    def first_time(samples, predicate):
        return next((row["time_s"] for row in samples if predicate(row)), None)

    @torch.no_grad()
    def trial(name, fixture_data, commands, *, present=False, captures=None):
        root, normal, center, mid, _ = fixture_data
        place_objects(name, center, present)
        place_robot(root)
        p0 = robot.data.body_link_pos_w[0, sensor_id].clone()
        if captures is not None:
            captures.mkdir(parents=True, exist_ok=True)
            configure_camera(mid)
        data = []
        for step in range(len(commands) * cfg.decimation):
            if step % cfg.decimation == 0:
                latest = commands[step // cfg.decimation]
                arm.process_actions(latest / cfg.actions.arm_action.scale)
                hand.process_actions(raw_hand)
            q_before = robot.data.joint_pos[0, arm_ids].clone()
            arm.apply_actions()
            hand.apply_actions()
            goal = robot.data.joint_pos_target[0, arm_ids].clone()
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(dt)
            objects[name].update(dt)
            obj_force = object_pairs[name].get_contact_force_matrix(dt=dt).reshape(-1, 3).norm(dim=-1)
            shelf_force = shelf_pair.get_contact_force_matrix(dt=dt).reshape(-1, 3).norm(dim=-1)
            values = torch.cat((robot.data.joint_vel[0, arm_ids], goal - q_before, goal,
                                robot.data.body_link_pos_w[0, sensor_id] - p0,
                                robot.data.body_link_lin_vel_w[0, sensor_id],
                                objects[name].data.root_pos_w[0],
                                arm.processed_actions[0], obj_force, shelf_force)).cpu().tolist()
            object_values = values[33:33+len(hand_paths)]
            shelf_values = values[33+len(hand_paths):]
            data.append({
                "qdot": values[:6], "ik_delta_rad": values[6:12], "joint_position_target_rad": values[12:18],
                "eef_offset_m": values[18:21], "eef_velocity_m_s": values[21:24],
                "object_position_m": values[24:27], "command": values[27:33],
                "object_force_n": sum(object_values), "shelf_force_n": sum(shelf_values),
                "object_contact_links": [n for n, f in zip(hand_names, object_values) if f > .01],
                "contact_force_n": sum(object_values) + sum(shelf_values),
                "time_s": round((step+1)*dt, 4), "policy_sample": step % cfg.decimation == cfg.decimation - 1,
            })
            if captures is not None and step % 2 == 1:
                sim.render()
                camera.update(dt, force_recompute=True)
                imageio.imwrite(captures / f"frame_{step:04d}.png",
                                camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
        return data

    def summarize(data):
        max_row = max((x for x in data if x["policy_sample"]), key=lambda r: max(map(abs, r["qdot"])))
        joint = max(range(6), key=lambda i: abs(max_row["qdot"][i]))
        return {
            "physics_peak_rad_s": peak(data), "policy_peak_rad_s": peak(data, True),
            "peak_joint": arm_names[joint], "policy_peak_time_s": max_row["time_s"],
            "overspeed_s": first_time(data, lambda s: max(map(abs, s["qdot"])) > 1.0),
            "policy_overspeed_s": first_time(data, lambda s: s["policy_sample"] and max(map(abs, s["qdot"])) > 1.0),
            "object_contact_s": first_time(data, lambda s: bool(s["object_contact_links"])),
            "shelf_contact_s": first_time(data, lambda s: s["shelf_force_n"] > .01),
            "object_peak_N": max(s["object_force_n"] for s in data),
            "shelf_peak_N": max(s["shelf_force_n"] for s in data),
            "joint_abs_peaks_rad_s": [max(abs(row["qdot"][i]) for row in data) for i in range(6)],
        }

    def commands_for_push(fixture_data, delta, ticks=30):
        root, normal, *_ = fixture_data
        place_robot(root)
        q0 = robot.data.body_link_quat_w[:, sensor_id]
        sensor_direction = quat_apply_inverse(q0, normal[None])
        step = torch.cat((sensor_direction * delta, initial_q.new_zeros((1, 3))), dim=1)
        zero = torch.zeros_like(step)
        return [zero] * 5 + [step] * ticks + [zero] * 15

    def commands_for_pulse(axis, direction, magnitude, duration=4):
        zero = initial_q.new_zeros((1, 6))
        pulse = zero.clone()
        pulse[0, axis] = direction * magnitude
        return [zero] * 3 + [pulse] + [zero] * duration

    def pack_comparison(out, free, contact, labels):
        assert len(free) == len(contact)
        report = {"physics_dt": dt, "velocity_limit_rad_s": 1.0, "joint_names": arm_names,
                  "env_labels": labels, "command_frame": "F/T sensor",
                  "samples": [{"physics_sample_index": i, "time_s": a["time_s"],
                               "policy_sample": a["policy_sample"], "envs": [a, b]}
                              for i, (a, b) in enumerate(zip(free, contact))],
                  "summary": [summarize(free), summarize(contact)]}
        (out / "measurements.json").write_text(json.dumps(report))

    args.output.mkdir(parents=True, exist_ok=True)
    probe = fixture("can", .012, .0, .012)
    # Use the same local configuration outside the shelf for the signed,
    # contact-free command sweep. Translation of the fixed base preserves J.
    base, *rest = probe
    free_root = base.clone()
    clear_offset = free_root.new_tensor([0, 0, 1.5])
    free_root[0, :3] += clear_offset
    normal, center, mid, gap = rest
    free_probe = (free_root, normal, center, mid + clear_offset, gap)

    def render_cases(result):
        chosen = result["video_cases"]
        for case in chosen:
            out = args.output / case["title"]
            if case["title"] == "command":
                labels = ["Smaller pulse", "Larger pulse"]
                axis, sign = case["axis"], case["sign"]
                free = trial("can", free_probe, commands_for_pulse(axis, sign, case["low"], 32),
                             captures=out / "free")
                contact = trial("can", free_probe, commands_for_pulse(axis, sign, case["high"], 32),
                                captures=out / "contact")
            else:
                name, depth, side, gap, delta = case["parameters"]
                state = fixture(name, depth, side, gap)
                command = commands_for_push(state, delta)
                if name == "fixed_can":
                    # Limit this comparison to 0.64 s. The no-object robot reaches
                    # the shelf much later because it has no obstacle in its path.
                    command = command[:32]
                free = trial(name, state, command, captures=out / "free")
                contact = trial(name, state, command, present=True, captures=out / "contact")
                labels = ["No object", "Fixed can" if name == "fixed_can" else "Movable " + name]
            if any(s["shelf_force_n"] > .01 for s in free + contact):
                raise RuntimeError(f"Shelf contact in displayed comparison {case['title']}.")
            if case["title"] != "command" and not any(s["object_contact_links"] for s in contact):
                raise RuntimeError(f"Missing object contact in {case['title']}.")
            pack_comparison(out, free, contact, labels)
            print("VIDEO", case["title"], summarize(free), summarize(contact), flush=True)
    if args.summary:
        render_cases(json.loads(args.summary.read_text()))
        return

    axis_names = ("dx", "dy", "dz", "rx", "ry", "rz")
    axis_cases = []
    for axis, channel in enumerate(axis_names):
        for sign in (-1, 1):
            for magnitude in (.001, .0025, .005, .0075, .01, .0125, .015, .02, .025, .03,
                              .04, .06, .08, .125, .25, .50):
                values = trial("can", free_probe, commands_for_pulse(axis, sign, magnitude))
                if any(s["contact_force_n"] > .01 for s in values):
                    raise RuntimeError(f"Contact in free-axis trial: {channel}, {sign}, {magnitude}.")
                axis_cases.append(dict(axis=axis, channel=channel, sign=sign, command_si=magnitude,
                    raw=sign * magnitude / cfg.actions.arm_action.scale, **summarize(values),
                    command_policy_qdot=values[7]["qdot"], command_ik_delta_rad=values[6]["ik_delta_rad"]))
        print("AXIS", channel, [(sign, next((c["command_si"] for c in axis_cases
              if c["axis"] == axis and c["sign"] == sign and c["policy_peak_rad_s"] > 1), None))
              for sign in (-1, 1)], flush=True)
    if args.reuse_pairs:
        cases = json.loads(args.reuse_pairs.read_text())["paired_cases"]
    else:
        cases = []
        for name in names:
            for depth, side, gap in ((.012, .0, .009), (.025, .015, .012)):
                state = fixture(name, depth, side, gap)
                for delta in (.0015, .0025, .004, .006, .008, .011, .015, .020, .030):
                    command = commands_for_push(state, delta)
                    if name == "fixed_can":
                        # Limit this comparison to 0.64 s. The no-object robot reaches
                        # the shelf much later because it has no obstacle in its path.
                        command = command[:32]
                    free = trial(name, state, command)
                    contact = trial(name, state, command, present=True)
                    a, b = summarize(free), summarize(contact)
                    first = next((i for i, row in enumerate(contact) if row["object_contact_links"]), len(contact))
                    prior_delta = max((max(abs(x-y) for x,y in zip(u["qdot"],v["qdot"]))
                                       for u,v in zip(free[:first],contact[:first])), default=0)
                    case = {"parameters": [name, depth, side, gap, delta], "free": a, "contact": b,
                            "precontact_qdot_difference_rad_s": prior_delta}
                    cases.append(case)
                    print("PAIR", name, depth, delta, round(a["policy_peak_rad_s"],3),
                          round(b["policy_peak_rad_s"],3), b["object_contact_s"],
                          b["policy_overspeed_s"], b["shelf_contact_s"], round(prior_delta,4), flush=True)
    report = {"physics_dt": dt, "policy_dt": dt*cfg.decimation, "joint_names": arm_names,
              "scale": cfg.actions.arm_action.scale, "axis_cases": axis_cases, "paired_cases": cases,
              "initial_arm_q_rad": initial_q[0,arm_ids].cpu().tolist(),
              "hand_raw": raw_hand[0].cpu().tolist(),
              "free_arm_root_w": free_root[0,:7].cpu().tolist()}
    rz_positive = [x for x in axis_cases if x["axis"] == 5 and x["sign"] == 1]
    first_over = next(x for x in rz_positive if x["policy_peak_rad_s"] > 1.0)
    previous = next(x for x in reversed(rz_positive) if x["command_si"] < first_over["command_si"])
    report["video_cases"] = [
        {"title": "command", "axis": 5, "sign": 1, "low": previous["command_si"],
         "high": first_over["command_si"]},
        {"title": "movable", "parameters": ["box", .025, .015, .012, .004]},
        {"title": "fixed", "parameters": ["fixed_can", .012, .0, .009, .020]},
    ]
    (args.output / "sweep.json").write_text(json.dumps(report, indent=2))
    if args.record:
        render_cases(report)

try:
    run()
finally:
    app.close()
