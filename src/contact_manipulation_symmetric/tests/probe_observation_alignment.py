"""Check the actual Actor OBBs against viewport lines and a fresh PhysX-pose raycast."""
import argparse
import json
from pathlib import Path

from probe_independent_reset import AppLauncher


def run(args):
    import gymnasium as gym
    import numpy as np
    import torch
    from types import SimpleNamespace
    from isaaclab_tasks.utils import load_cfg_from_registry
    from contact_manipulation_symmetric.mdp import events
    from contact_manipulation_symmetric.mdp.curriculums import prepare_scene_layout
    from contact_manipulation_symmetric.placement.workers import close_reset_workers

    task = "Isaac-Contact-Manipulation-Symmetric-UR5e-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36), completed_iterations=args.iteration, training=True)
    wrapped = gym.make(task, cfg=cfg)
    env = wrapped.unwrapped
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    product = reader = None
    vis = None
    # Keep the exact poses used by the initial camera, before PhysX stores them.
    original_write = events._write_physical_reset
    written = torch.empty_like(env.scene["object_collection"].data.default_object_state[..., :7])

    def record_write(env, ids, object_state, joint_positions, active):
        written[ids] = object_state[..., :7]
        written[ids, :, :3] += env.scene.env_origins[ids, None]
        return original_write(env, ids, object_state, joint_positions, active)

    events._write_physical_reset = record_write
    try:
        obs, _ = env.reset()
        rt, data, state = env._episode_reset, env.task_scene_data, env._contact_mdp
        robot = env.scene["robot"].data
        collection = env.scene["object_collection"]
        (out / "checks.jsonl").write_text("")
        rows = torch.arange(env.num_envs, device=env.device)
        if args.enable_cameras:
            import omni.replicator.core as rep
            from PIL import Image
            from pxr import Gf, UsdGeom

            x, y, z = env.scene.env_origins[0].tolist()
            rules = env.spawn_rules
            x += sum(rules.x_range) / 2
            eye = Gf.Vec3d(x, y, z + rules.ceiling - .005)
            matrix = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(x, y, z + rules.shelf_top), Gf.Vec3d(-1, 0, 0))
            camera = UsdGeom.Camera.Define(env.sim.stage, "/World/ObbAuditCamera")
            camera.AddTransformOp().Set(matrix.GetInverse())
            camera.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
            camera.CreateHorizontalApertureAttr(10.)
            camera.CreateVerticalApertureAttr(5.)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.0001, rules.ceiling-rules.shelf_top+.06))
            product = rep.create.render_product("/World/ObbAuditCamera", (1000, 500))
            reader = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            reader.attach([product.path])
            vis = getattr(env, "_role_obb_visualizer", None)
            if vis is None:
                # Offscreen rendering usually skips the interactive visualizer.
                vis = env._role_obb_visualizer = events.RoleObbVisualizer(env)
        else:
            vis = events.RoleObbVisualizer.__new__(events.RoleObbVisualizer)
            vis._env = env
            vis._bits = torch.tensor([(i >> 2 & 1, i >> 1 & 1, i & 1) for i in range(8)], device=env.device)

        def capture(label):
            env.sim.render()
            image = np.asarray(reader.get_data())
            if image.size and label:
                Image.fromarray(image[..., :3]).save(out / (label + ".png"))

        def check(label, ids):
            valid = state.geometry_valid
            corners = vis._observation_corners(state)
            # Reconstruct world points from the policy input using the live frame.
            frame = (torch.cat((robot.root_pos_w, robot.root_quat_w), dim=-1)
                     if state.scene_frame == "base" else robot.body_link_pose_w[:, state.bindings.tcp_id])
            policy = obs["policy"][:, :valid.shape[1]*10].reshape(*valid.shape, 10)
            assert torch.equal(obs["policy"], obs["critic"])
            assert torch.equal(policy[..., 7:].gt(0).all(-1), valid)
            boxes = policy[valid]
            local = (vis._bits - .5) * boxes[:, None, 7:]
            points = boxes[:, None, :3] + events.quat_apply(boxes[:, None, 3:7], local)
            poses = frame[:, None].expand(-1, valid.shape[1], -1)[valid]
            world = poses[:, None, :3] + events.quat_apply(poses[:, None, 3:7], points)
            error = (world - corners).norm(dim=-1)
            # Re-fit after committing the new poses, including padding and permutations.
            roles = torch.stack((data.target_id, data.blocker_id), -1)
            pool = data.object_ids[ids]
            active = torch.where(pool < 0, 9999, pool).sort(dim=-1).values
            active[active == 9999] = -1
            raw = collection.reshape_view_to_data(collection.root_physx_view.get_transforms())[ids]
            physical = raw[..., [0, 1, 2, 6, 3, 4, 5]]
            fresh, mask, actual = rt.vision.observe_tensors(
                ids, active, roles[ids], rt.camera_pose[ids], object_poses=physical)
            selected = data.object_ids[ids].gather(1, state.critic_source_indices[ids].clamp_min(0))
            mismatches = (mask | valid[ids]) & ~(valid[ids] & mask & (actual == selected))
            # Proximity ranking can swap two neighbors. Compare by physical ID.
            pairs = (selected[..., None] == actual[:, None, :]) & valid[ids, :, None] & mask[:, None, :]
            good = pairs.any(-1)
            paired = fresh.gather(1, pairs.long().argmax(-1)[..., None].expand(-1, -1, 10))
            fit_diff = (paired[..., :3] - state.geometry_b[ids, :, :3]).norm(dim=-1)
            before = written[ids]
            committed = (before[..., :3] - physical[..., :3]).norm(dim=-1)
            slot = active.clamp_min(0)
            position_mm = 1000 * committed.gather(1, slot)[active >= 0]
            anomalous = (((fit_diff > .001) & good) | mismatches).any(-1)
            diagnostics = []
            for k in anomalous.nonzero().flatten().tolist():
                origin = env.scene.env_origins[ids[k]]
                camera = rt.camera_pose[ids[k]]
                poses = torch.stack((before[k], physical[k]))
                poses[..., :3] -= origin
                depth, hit = rt.vision._trace(
                    poses, active[k].int().repeat(2, 1), (camera[:3] - origin).repeat(2, 1),
                    camera[3:].repeat(2, 1), roles[ids[k]].int().repeat(2, 1), observation_only=True)
                outlier = (fit_diff[k] > .001) & good[k]
                diagnostics.append(dict(env=int(ids[k]), ray_label_changes=int((hit[0] != hit[1]).sum()),
                    ray_depth_changes_1mm=int(((depth[0]-depth[1]).abs() > .001).sum()),
                    ids=selected[k, outlier].tolist(), offsets_mm=(fit_diff[k, outlier]*1000).tolist()))
            lower, upper = data.lower[selected], data.upper[selected]
            pose = physical[torch.arange(len(ids), device=env.device)[:, None], selected]
            center = (lower + upper) * .5
            rotation = events.quat_mul(pose[..., 3:7], events.quat_conjugate(data.upright[selected]))
            phys_center = pose[..., :3] + events.quat_apply(rotation, center)
            obs_center = robot.root_pos_w[ids, None] + events.quat_apply(robot.root_quat_w[ids, None],
                                                                       state.geometry_b[ids, :, :3])
            delta = events.quat_apply(events.quat_conjugate(rotation), obs_center - phys_center)
            offset = (1000 * delta.norm(dim=-1))[valid[ids]]
            outside = (delta.abs() - (upper-lower)*.5).amax(dim=-1)[valid[ids]]
            report = dict(phase=label, checked_rows=len(ids), boxes=len(offset), capacity=rt.vision.capacity,
                          actor_gui_corner_max_mm=float(error.max()*1000),
                          refit_id_or_mask_mismatches=int(mismatches.sum()),
                          refit_unmatched_ids=int((valid[ids] & ~good).sum() + (mask & ~pairs.any(1)).sum()),
                          max_body_translation_error_mm=float(position_mm.max()),
                          ray_checks=diagnostics,
                          refit_mismatch_envs=ids[mismatches.any(-1)].tolist(),
                          refit_centers_over_1mm=int((fit_diff[good] > .001).sum()),
                          refit_center_max_mm=float(1000*fit_diff[good].max()),
                          center_to_full_mm=torch.quantile(offset, offset.new_tensor([.5,.95,1.])).tolist(),
                          centers_outside_full_1mm=int((outside > .001).sum()),
                          env0_seed=int(rt.episode_seeds[0]))
            print("OBB", json.dumps(report), flush=True)
            with (out / "checks.jsonl").open("a") as stream:
                stream.write(json.dumps(report) + "\n")
            np.savez_compressed(out / (label + ".npz"), ids=ids.cpu().numpy(), pool=selected.cpu().numpy(),
                 valid=valid[ids].cpu().numpy(), observed=obs_center.cpu().numpy(), center=phys_center.cpu().numpy(),
                 refit=fresh.cpu().numpy(), refit_ids=actual.cpu().numpy(), refit_valid=mask.cpu().numpy(),
                 origin=env.scene.env_origins[ids].cpu().numpy(), extent=(upper-lower).cpu().numpy(),
                 rotation=rotation.cpu().numpy(), geometry=state.geometry_b[ids].cpu().numpy(),
                 corners=corners.cpu().numpy(), masks=valid.cpu().numpy())

        check("initial", rows)
        if reader is not None:
            for _ in range(14):
                capture(None)
            capture("initial")
        for i in range(args.resets):
            batch = rows[::2].flip(0) if i % 2 == 0 else rows.flip(0)
            obs, _ = env.reset(env_ids=batch)
            label = f"reset_{i}"
            check(label, batch)
            if reader is not None:
                for j in range(4):
                    capture(f"{label}_frame_{j+1}")
        actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        for step in range(3):
            env.episode_length_buf[::2] = env.max_episode_length-1
            obs, _, done, timeout, _ = env.step(actions)
            check(f"auto_{step}", (done | timeout).nonzero().flatten())
            if reader is not None:
                for j in range(2):
                    capture(f"auto_{step}_frame_{j+1}")
    finally:
        events._write_physical_reset = original_write
        close_reset_workers(env)
        try:
            if reader is not None:
                reader.detach([product.path])
            if product is not None:
                product.destroy()
            if vis is not None and hasattr(vis, "_draw"):
                vis.close()
        finally:
            wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--resets", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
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
        app.close(wait_for_replicator=False, skip_cleanup=True)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)
