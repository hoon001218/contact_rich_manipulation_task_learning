"""Matched full-reset timing across CPU worker counts and initial-vision chunk sizes.

Example: python src/contact_manipulation_symmetric/tests/probe_reset_scaling.py \
  --headless --device cuda:0 --output outputs/space_compute/scaling.jsonl
"""
import argparse
from pathlib import Path
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch

from probe_space_resets import AppLauncher, compare, run, snapshot


def obb_errors(base, other, ids):
    """Physical errors on matched visible OBBs, excluding padding and mismatched IDs."""
    import torch

    valid = base["geometry_valid"] & other["geometry_valid"] & (base["observed_ids"] == other["observed_ids"])
    a, b = (x["geometry_b"].double() for x in (base, other))
    delta = (a - b).abs()
    maxima = delta.amax(-1)
    # Normalize in float64. The smaller of q1 +/- q2 gives a stable rotation
    # angle even when rounded float32 dot products would produce exactly 1.
    qa, qb = (torch.nn.functional.normalize(x[..., 3:7], dim=-1) for x in (a, b))
    plus, minus = (torch.linalg.vector_norm(q, dim=-1) for q in (qa + qb, qa - qb))
    angle = torch.rad2deg(4 * torch.atan2(torch.minimum(plus, minus), torch.maximum(plus, minus)))
    physical = torch.stack((torch.linalg.vector_norm(delta[..., :3], dim=-1) * 1000,
                            delta[..., 7:].amax(-1) * 1000, angle, maxima), dim=-1)
    physical = torch.where(valid[..., None], physical, 0.)
    worst = int(physical[..., -1].reshape(-1).argmax())
    row, slot = divmod(worst, valid.shape[1])
    key = ("center_mm", "extent_mm", "rotation_deg", "raw")
    result = dict(zip(key, physical.amax((0, 1)).tolist()))
    result.update(env=int(ids[row]), slot=slot, component=int(delta[row, slot].argmax()),
                  seed=int(base["seeds"][row]), valid_boxes=int(valid.sum()))
    return result


def benchmark(env, args, log):
    import torch

    rt = env._episode_reset
    pool = rt.workers
    channels = pool._workers
    if len(channels) != max(args.workers):
        raise ValueError(f"Expected {max(args.workers)} workers but got {len(channels)}.")
    if not env.cfg.independent_scene_resets or not env.cfg.max_spaces:
        raise ValueError("Use independent reset mode and space observations.")
    options = {f"{w}x{b}": (w, b) for w in args.workers for b in args.batches}
    first = next(iter(options))
    options["repeat"] = options[first]
    log(device=torch.cuda.get_device_name(env.device), num_envs=env.num_envs, seed=args.seed,
        iteration=args.iteration, variants=options, dt=env.cfg.sim.dt, decimation=env.cfg.decimation,
        repeats=args.repeats, counts=args.counts, baseline=first)
    order_rng = random.Random(args.seed)
    population = torch.arange(env.num_envs, device=env.device)
    layouts = pool.layouts
    layout_ms = 0.

    def timed_layouts(requests):
        nonlocal layout_ms
        start = perf_counter()
        result = layouts(requests)
        layout_ms += (perf_counter() - start) * 1000
        return result

    failures = 0
    for count in args.counts:
        timings = {name: [] for name in options}
        for trial in range(args.repeats + 1):
            ids = (population[:count] + trial * count) % env.num_envs
            counters = rt.reset_counts[ids]
            rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(env.device)
            results, ms, dispatch = {}, {}, {}
            order = list(options)
            order_rng.shuffle(order)
            for name in order:
                workers, capacity = options[name]
                rt.vision.cfg.ray_batch_size = rt.vision.capacity = capacity
                rt.reset_counts[ids] = counters
                torch.set_rng_state(rng)
                torch.cuda.set_rng_state(cuda_rng, env.device)
                # The finalizer owns all channels. Restore that list after each
                # variant, leaving idle workers blocked in recv during timing.
                with patch.object(pool, "_workers", channels[:workers]), patch.object(pool, "layouts", timed_layouts):
                    torch.cuda.synchronize(env.device)
                    layout_ms = 0.
                    start = perf_counter()
                    obs, _ = env.reset(env_ids=ids)
                    torch.cuda.synchronize(env.device)
                    ms[name] = (perf_counter() - start) * 1000
                    dispatch[name] = layout_ms
                if not torch.equal(rt.reset_counts[ids], counters + 1) or (count > 1 and not layout_ms):
                    raise AssertionError("Unexpected reset count or CPU dispatch.")
                results[name] = snapshot(env, ids, obs)
                if trial:
                    timings[name].append(ms[name])
            checks = {}
            for name, other in results.items():
                if name == first:
                    continue
                check = compare(results[first], other, ids)
                check["obb"] = obb_errors(results[first], other, ids)
                checks[name] = check
                failures += bool(check["mismatches"])
            log(count=count, trial=trial, order=order, ms=ms, dispatch_ms=dispatch, checks=checks)
            # Earlier 128-view run exceeded the OBB tolerance once at this draw.
            if count == 1850 and trial == 2 and env.num_envs == 2048:
                row = int((ids == 686).nonzero().item())
                log(replay_env=686, reset_count=int(counters[row]), seed=int(results[first]["seeds"][row]),
                    observed=results[first]["observed_ids"][row].tolist(),
                    boxes={name: state["geometry_b"][row].tolist() for name, state in results.items()})
            del results
        log(count=count, median_ms={key: median(values) for key, values in timings.items()})
    log(completed=True, comparisons_above_tolerance=failures)
    if failures:
        raise AssertionError("See checks in output, including the repeated baseline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 20, 50, 256, 1850])
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if (min(args.counts) < 1 or max(args.counts) > args.num_envs or args.repeats < 1 or
            min(args.workers) < 2 or min(args.batches) < 1):
        parser.error("Check reset counts, repeats, workers and batches.")
    args.layout_workers = max(args.workers)
    args.variants = [f"cuda:{args.batches[0]}"]
    app = AppLauncher(args).app
    try:
        import torch
        with torch.inference_mode():
            run(args, benchmark)
    except BaseException:
        import traceback
        traceback.print_exc()
        app.close(wait_for_replicator=False, skip_cleanup=False)
        raise
    else:
        app.close(wait_for_replicator=False, skip_cleanup=True)
