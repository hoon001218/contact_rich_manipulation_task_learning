"""Compare full independent Isaac Lab resets with identical draws, without PPO.

Example: python src/contact_manipulation_symmetric/tests/probe_space_resets.py \
    --headless --device cuda:0 --num_envs 2048 --counts 1 20 50 256 1850 \
    --variants cpu:32 auto:32 --repeat-reference --repeats 3 --output outputs/space_resets.jsonl

Only this probe rewinds episode counters and random states. Every reset still
generates layouts, observations, IK and physical state from scratch.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

from probe_independent_reset import AppLauncher


def snapshot(env, ids, obs):
    """Gather independent copies outside the timed section, including native poses."""
    import torch

    data, rt = env.task_scene_data, env._episode_reset
    objects = env.scene["object_collection"]
    poses = objects.reshape_view_to_data(objects.root_physx_view.get_transforms())
    fields = ("object_ids", "blocker_id", "target_id", "access_region", "observed_ids",
              "geometry_valid", "geometry_b", "spaces_b")
    values = {name: getattr(data, name)[ids] for name in fields}
    values.update(seeds=rt.episode_seeds[ids], poses=poses[ids], camera=rt.camera_pose[ids],
                  joints=env.scene["robot"].data.joint_pos[ids], policy=obs["policy"][ids])
    if not torch.equal(values["policy"], obs["critic"][ids]):
        raise AssertionError("Actor and critic differ after reset.")
    return values


def compare(reference, other, ids):
    import torch

    errors, differences, variation = {}, {}, {}
    for name, base in reference.items():
        value = other[name]
        if base.is_floating_point():
            delta = (value - base).abs()
            errors[name] = delta.max().item()
            # The visible OBB PCA uses CUDA atomic sums before either space
            # backend runs. Report its repeatability separately, including
            # the resulting policy values. All space nodes must match exactly.
            atomic_fit = name in ("geometry_b", "policy")
            if atomic_fit:
                variation[name] = int((delta > 1e-6).reshape(len(ids), -1).any(dim=1).sum())
            mismatch = ~torch.isfinite(delta) | (delta > (1e-5 if atomic_fit else 0.))
        else:
            mismatch = value != base
        bad = mismatch.reshape(len(ids), -1).any(dim=1)
        if bad.any():
            differences[name] = dict(count=int(bad.sum()), first_env_ids=ids[bad][:5].tolist())
    return dict(max_abs_error=errors, mismatches=differences, rows_above_1e_minus_6=variation)


def check_same_inputs(env, ids):
    """Repeat the reference and compare both paths with *identical* depth and OBB."""
    import torch

    sensor = env._episode_reset.vision
    original = sensor._initial_spaces_batch
    rows = 0

    def checked(*args, **kwargs):
        nonlocal rows
        result = original(*args, **kwargs)
        with patch.object(sensor.cfg, "space_backend", "cuda"):
            candidate = original(*args, **kwargs)
        torch.testing.assert_close(candidate, result, atol=0., rtol=0.)
        rows += len(result)
        return result

    with patch.object(sensor, "_initial_spaces_batch", checked):
        obs, _ = env.reset(env_ids=ids)
    if rows != len(ids):
        raise AssertionError(f"Compared {rows} space draws for {len(ids)} resets.")
    return snapshot(env, ids, obs)


def benchmark(env, args, log):
    import torch

    rt = env._episode_reset
    if not env.cfg.independent_scene_resets or not env.cfg.max_spaces or not rt.workers:
        raise RuntimeError("This probe requires independent layouts, space nodes and CPU layout workers.")
    log(device=torch.cuda.get_device_name(env.device), num_envs=env.num_envs, seed=args.seed,
        iteration=args.iteration, workers=len(rt.workers._workers), variants=args.variants,
        dt=env.cfg.sim.dt, decimation=env.cfg.decimation, max_spaces=env.cfg.max_spaces)
    population = torch.arange(env.num_envs, device=env.device)
    failed = False
    for count in args.counts:
        timings = {name: [] for name in args.variants}
        # One unmeasured warmup per batch size and variant. Rotate which
        # implementation gets the first reset on a new draw across trials.
        for trial in range(args.repeats + 1):
            ids = (population[:count] + trial * count) % env.num_envs
            counters = rt.reset_counts[ids]
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(env.device)
            results, times = {}, {}
            shift = trial % len(args.variants)
            order = args.variants[shift:] + args.variants[:shift]
            for name in order:
                backend, size = name.split(":")
                rt.vision.cfg.space_backend = backend
                rt.vision.capacity = rt.vision.cfg.ray_batch_size = int(size)
                rt.reset_counts[ids] = counters
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, env.device)
                torch.cuda.synchronize(env.device)
                start = time.perf_counter()
                obs, _ = env.reset(env_ids=ids)
                torch.cuda.synchronize(env.device)
                times[name] = (time.perf_counter() - start) * 1000
                if not torch.equal(rt.reset_counts[ids], counters + 1):
                    raise AssertionError("Unexpected number of resets.")
                results[name] = snapshot(env, ids, obs)
                if trial:
                    timings[name].append(times[name])
            first = args.variants[0]
            checks = {name: compare(results[first], results[name], ids) for name in args.variants[1:]}
            if args.repeat_reference:
                rt.vision.cfg.space_backend = "cpu"
                rt.vision.capacity = rt.vision.cfg.ray_batch_size = int(first.split(":")[1])
                rt.reset_counts[ids] = counters
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, env.device)
                checks["cpu_repeat"] = compare(results[first], check_same_inputs(env, ids), ids)
            failed |= any(c["mismatches"] for c in checks.values())
            log(count=count, trial=trial, warmup=trial == 0, order=order, ms=times, checks=checks)
        medians = {name: statistics.median(values) for name, values in timings.items()}
        log(count=count, repeats=args.repeats, median_ms=medians,
            speedup={name: medians[first] / value for name, value in medians.items()})
    if failed:
        raise AssertionError("Reset comparison exceeded tolerance. See mismatches in the JSONL.")


def run(args, benchmark_fn=benchmark):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from contact_manipulation_symmetric.mdp.curriculums import prepare_scene_layout
    from contact_manipulation_symmetric.placement.workers import close_reset_workers

    task = "Isaac-Contact-Manipulation-Symmetric-UR5e-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    cfg.sim.render_interval = 2**31 - 1
    cfg.layout_workers = args.layout_workers
    cfg.initial_vision.space_backend, size = args.variants[0].split(":")
    cfg.initial_vision.ray_batch_size = int(size)
    prepare_scene_layout(cfg, SimpleNamespace(num_steps_per_env=36), completed_iterations=args.iteration, training=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        def log(**items):
            line = json.dumps(items)
            print("SPACE_RESET", line, flush=True)
            print(line, file=output, flush=True)

        wrapped = gym.make(task, cfg=cfg)
        env = wrapped.unwrapped
        try:
            env.reset()
            benchmark_fn(env, args, log)
        finally:
            close_reset_workers(env)
            wrapped.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 20, 50, 256, 1850])
    parser.add_argument("--variants", nargs="+", default=["cpu:32", "auto:32"],
                        help="Backend:ray_batch_size pairs, reference first.")
    parser.add_argument("--layout_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--repeat-reference", action="store_true",
                        help="Outside timing, repeat the CPU path and check both backends on identical inputs.")
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.repeats < 1 or not all(1 <= n <= args.num_envs for n in args.counts):
        parser.error("Check repeats and counts against num_envs.")
    if len(args.variants) < 2 or len(set(args.variants)) != len(args.variants):
        parser.error("Specify at least two distinct variants.")
    if args.repeat_reference and not args.variants[0].startswith("cpu:"):
        parser.error("Use CPU as the first variant to repeat it.")
    for variant in args.variants:
        mode, _, size = variant.partition(":")
        if mode not in ("cpu", "cuda", "auto") or not size.isdecimal() or int(size) < 1:
            parser.error(f"Expected cpu, cuda or auto and a positive size. Got {variant}.")
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        app.close(wait_for_replicator=False, skip_cleanup=False)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)
