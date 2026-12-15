"""Native reset isolation and throughput probe. No trainer or checkpoint required."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
LAB = Path(os.environ.get("ISAACLAB_PATH", ROOT / "IsaacLab")).resolve()
sys.path[:0] = [str(ROOT / "src/contact_manipulation_symmetric"),
                *(str(LAB / "source" / name) for name in ("isaaclab", "isaaclab_tasks", "isaaclab_rl"))]
from isaaclab.app import AppLauncher


def run(args):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    import contact_manipulation_symmetric  # noqa: F401
    from contact_manipulation_symmetric.mdp.curriculums import prepare_scene_layout

    task = "Isaac-Contact-Manipulation-Symmetric-UR5e-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    n = cfg.scene.num_envs = args.num_envs
    cfg.seed, cfg.sim.device, cfg.sim.render_interval = args.seed, args.device, 2**31 - 1
    cfg.independent_scene_resets = not args.shared
    if args.layout_workers is not None:
        cfg.layout_workers = args.layout_workers
    prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36),
                         completed_iterations=args.iteration, training=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False

    def clock():
        torch.cuda.synchronize()
        return time.perf_counter()

    def log(**items):
        print("PROBE", json.dumps(items), flush=True)
        with args.output.open("a") as f:
            f.write(json.dumps(items) + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    log(device=torch.cuda.get_device_name(), num_envs=n, shared=args.shared, seed=args.seed,
        iteration=args.iteration, physics_dt=cfg.sim.dt, decimation=cfg.decimation)
    t0 = clock()
    wrapped = gym.make(task, cfg=cfg)
    env = wrapped.unwrapped
    try:
        t1 = clock()
        free, total = torch.cuda.mem_get_info()
        log(creation_s=t1-t0, before_reset_mib=(total-free)/2**20)
        obs, _ = env.reset()
        t2 = clock()
        rt, data, state = env._episode_reset, env.task_scene_data, env._contact_mdp
        objs = env.scene["object_collection"]
        device = env.device
        def check_layouts():
            key = torch.cat((data.access_region, data.object_ids.float(), data.geometry_b.flatten(1)), 1)
            unique = torch.unique(key, dim=0).shape[0]
            if args.shared:
                assert unique == 1
            else:
                assert unique == n and rt.episode_seeds.unique().numel() == n
                assert (state.initial_blocker_overlap > 0).all()
                assert (state.relocation_valid.sum(1) > 0).all()
                assert torch.equal(data.object_ids.clamp_min(0), state.bindings.object_ids)
                assert torch.equal(data.object_ids >= 0, state.active)
                assert torch.equal(~objs.parked_mask, (data.object_ids[..., None] ==
                    torch.arange(objs.num_objects, device=device)).any(1))
                assert torch.equal(state.blocker, data.object_ids == data.blocker_id[:, None])
                assert torch.equal(state.target, data.object_ids == data.target_id[:, None])
            return unique

        log(initial_reset_s=t2-t1, unique_layouts=check_layouts(),
            distinct_blockers=data.blocker_id.unique().numel(), policy_shape=list(obs["policy"].shape),
            active_range=[int(state.active.sum(1).min()), int(state.active.sum(1).max())])
        assert torch.equal(obs["policy"], obs["critic"]) and torch.isfinite(obs["policy"]).all()
        if not args.shared:
            sensor = env.scene["tactile_contact"]
            views = sensor._blocker_filter_views
            lookup = sensor._blocker_columns.tolist()
            slots = sorted((k for k, column in enumerate(lookup) if column >= 0), key=lookup.__getitem__)
            paths = sensor._blocker_filter_paths[1]
            for rows, view in views:
                for index, filters in enumerate(view.filter_paths):
                    row = rows.start + index // sensor._num_bodies
                    assert list(filters) == [paths[slot*n+row] for slot in slots], (row, filters)
            free, total = torch.cuda.mem_get_info()
            log(workers=len(rt.workers._workers) if rt.workers else 0,
                filter_views=len(views), filter_columns=views[0][1].filter_count,
                first_filter=str(views[0][1].filter_paths[0])[:220], after_reset_mib=(total-free)/2**20)
        population = torch.arange(n, device=device)
        rows = population[::max(2, n // min(10, n))][:10].flip(0)
        others = population[~torch.isin(population, rows)]
        watched = [rt.reset_counts, rt.episode_seeds, data.object_ids, data.blocker_id, data.access_region,
                   data.geometry_b, data.spaces_b, data.relocation_regions, state.initial_center, state.history,
                   objs.parked_mask, env._blocker_contact_hold.previous_contact]
        before = [x.clone() for x in watched]
        env.reset(env_ids=rows)
        for index, (x, old) in enumerate(zip(watched, before)):
            assert torch.equal(x[others], old[others]), f"Non-reset rows changed at field {index}"
        assert torch.equal(rt.reset_counts[rows], before[0][rows] + 1)
        if not args.shared:
            assert (rt.episode_seeds[rows] != before[1][rows]).all()
            assert (state.initial_center[rows] != before[8][rows]).flatten(1).any(1).all()
            check_layouts()
        log(isolated_rows=len(rows))
        actions = torch.zeros((n, env.action_manager.total_action_dim), device=device)
        for _ in range(args.warmup):
            env.step(actions)
        free, total = torch.cuda.mem_get_info()
        log(after_warmup_mib=(total-free)/2**20)
        torch.cuda.reset_peak_memory_stats()
        for count in sorted(set([1, min(10, n), min(32, n)])):
            times = []
            for i in range(args.repeats + 1):
                rows = (population[:count] + i * count) % n
                start = clock()
                env.reset(env_ids=rows)
                times.append((clock()-start)*1000)
            free, total = torch.cuda.mem_get_info()
            log(reset_rows=count, used_mib=(total-free)/2**20, first_ms=times[0], median_ms=statistics.median(times[1:]),
                mean_ms=statistics.mean(times[1:]), measured_resets=args.repeats)
        observed = rt.reset_counts.clone()
        memory = []
        start = clock()
        for i in range(args.steps):
            if args.forced:
                env.episode_length_buf[(population[:args.forced] + i * args.forced) % n] = env.max_episode_length - 1
            obs, reward, terminated, timeout, _ = env.step(actions)
            if (i + 1) % 12 == 0:
                free, total = torch.cuda.mem_get_info()
                memory.append((total-free)/2**20)
        dt = clock()-start
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert torch.equal(obs["policy"], obs["critic"])
        free, total = torch.cuda.mem_get_info()
        log(steps=args.steps, forced_per_step=args.forced, actual_resets=int((rt.reset_counts-observed).sum()),
            elapsed_s=dt, env_steps_s=n*args.steps/dt, step_ms=dt*1000/args.steps,
            torch_peak_mib=torch.cuda.max_memory_allocated()/2**20, torch_reserved_mib=torch.cuda.memory_reserved()/2**20,
            device_used_mib=(total-free)/2**20, used_mib_per_12_steps=memory, final_unique=check_layouts())
    finally:
        if not args.shared:
            from contact_manipulation_symmetric.placement.workers import close_reset_workers
            close_reset_workers(env)
        wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--layout_workers", type=int)
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--forced", type=int, default=0, help="Force this many timeouts per step.")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(args.steps, args.repeats) <= 0 or args.num_envs < 2 or not 0 <= args.forced <= args.num_envs:
        parser.error("Invalid steps, repeats, environment count or forced timeouts.")
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        app.close(wait_for_replicator=False, skip_cleanup=False)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)
