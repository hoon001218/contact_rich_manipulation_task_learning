"""Check and time initial space nodes from archived first-return depth views.

Launch in the Isaac Lab Python environment. No simulator or training process
is started. Both paths receive an already packed CUDA tensor and return CUDA
nodes, so the CPU timings include its production transfers and worker calls.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_manipulation_symmetric.initial_free_space import (
    ShelfGrid, _camera_axes, detect_free_space, space_nodes_from_views,
)
from contact_manipulation_symmetric.placement.workers import ResetWorkers


ARCHIVE = Path(__file__).resolve().parents[3] / "docs/figures/initial_free_space"
GRID = ShelfGrid()
CALIBRATION = ((*GRID.x_range, *GRID.y_range), GRID.top)
CAPACITY = 6
IMAGE_SHAPE = (48, 64)


def packed_views():
    """Reconstruct the visible Blocker fit from the same rays as the partition study."""
    rows, names = [], []
    for seed, directory in ((42, ARCHIVE), (7078, ARCHIVE / "partition/comparison")):
        for group in ("sparse", "dense"):
            with np.load(directory / f"{group}_vision.npz") as archive:
                k = archive["intrinsics"].astype(float)
                for scene, pose, role, depth in zip(
                    archive["scene"], archive["camera_pose"].astype(float), archive["role_mask"],
                    archive["depth"], strict=True,
                ):
                    r, c = np.where(role == 2)
                    if depth.shape != IMAGE_SHAPE or len(r) < 3:
                        raise ValueError(f"Unexpected camera or Blocker visibility in {seed}/{group}/{scene}")
                    rays = np.column_stack((c + .5, r + .5, np.ones_like(r))) @ np.linalg.inv(k).T
                    points = ((rays * depth[r, c, None]) @ _camera_axes(pose).T + pose[:3])[:, :2]
                    mean = points.mean(0)
                    centered = points - mean
                    axes = np.linalg.eigh(centered.T @ centered)[1]
                    local = centered @ axes
                    center = mean + .5 * (local.min(0) + local.max(0)) @ axes.T
                    size = np.maximum(np.ptp(local, axis=0), .004)
                    rows.append(np.concatenate((center, size, pose, k.ravel(), depth.ravel())))
                    names.append(f"{seed}_{group}_{scene:04d}")
    order = np.random.default_rng(42).permutation(len(rows))
    return np.array(rows, dtype=np.float32)[order], [names[i] for i in order]


def verify(host, names):
    from contact_manipulation_symmetric.initial_free_space_cuda import free_mask_cuda, space_nodes_cuda

    expected_mask = np.stack([
        detect_free_space(row[20:].reshape(IMAGE_SHAPE), row[11:20].reshape(3, 3), row[4:11], grid=GRID).free
        for row in host
    ])
    expected = space_nodes_from_views(host, [CALIBRATION] * len(host), CAPACITY, IMAGE_SHAPE)
    packed = torch.from_numpy(host).cuda()
    mask = free_mask_cuda(packed, GRID, IMAGE_SHAPE).cpu().numpy()
    actual = space_nodes_cuda(packed, GRID, CAPACITY, IMAGE_SHAPE).cpu().numpy()
    if mask.shape != expected_mask.shape or actual.shape != expected.shape:
        raise AssertionError(f"Unexpected output shapes {mask.shape}, {actual.shape}")
    bad_mask = (mask != expected_mask).sum(axis=(1, 2))
    bad_nodes = (~np.isclose(actual, expected, rtol=0, atol=1e-7)).any(axis=(1, 2))
    failures = [names[i] for i in np.flatnonzero((bad_mask > 0) | bad_nodes)]
    summary = dict(views=len(host), cells=mask.size, different_cells=int(bad_mask.sum()),
                   node_sets_exact=int((actual == expected).all(axis=(1, 2)).sum()),
                   max_node_error_m=float(np.max(np.abs(actual - expected))), failed_views=failures)
    print(json.dumps(summary), flush=True)
    if failures:
        raise AssertionError("Archived depth views failed the mask or node comparison")
    return summary


def benchmark(host, workers, count, repeats):
    from contact_manipulation_symmetric.initial_free_space_cuda import space_nodes_cuda

    # Larger batches repeat the recorded inputs, never precomputed results.
    packed = torch.from_numpy(host[np.arange(count) % len(host)]).cuda()
    calibration = [CALIBRATION] * count
    compute = workers.spaces if workers and count > 1 else space_nodes_from_views

    def cpu():
        nodes = compute(packed.cpu().numpy(), calibration, CAPACITY, IMAGE_SHAPE)
        return torch.as_tensor(nodes, device=packed.device)

    def gpu():
        return space_nodes_cuda(packed, GRID, CAPACITY, IMAGE_SHAPE)

    # Exclude first-use compilation and worker startup, check every tested shape.
    torch.testing.assert_close(cpu(), gpu(), rtol=0, atol=1e-7)
    samples = {"cpu": [], "gpu": []}
    methods = (("cpu", cpu), ("gpu", gpu))
    for trial in range(repeats):
        order = methods if trial % 2 == 0 else reversed(methods)
        for name, compute_nodes in order:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = compute_nodes()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
            del result
    cpu_ms, gpu_ms = (float(np.median(samples[key])) for key in ("cpu", "gpu"))
    result = dict(batch=count, repeats=repeats, cpu_ms=cpu_ms, gpu_ms=gpu_ms, speedup=cpu_ms / gpu_ms)
    print(json.dumps(result), flush=True)
    return dict(**result, samples_ms=samples)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 10, 32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, help="Override the adaptive trial count for each size")
    parser.add_argument("--workers", type=int, default=4, help="CPU processes (0 for serial)")
    parser.add_argument("--output", type=Path, help="Save checks, medians, and individual timings as JSON")
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.workers < 0 or (args.repeats is not None and args.repeats < 1):
        parser.error("Batch sizes and repetitions must be positive and worker count nonnegative.")
    if not torch.cuda.is_available():
        parser.error("Requires CUDA to measure device-to-device latency.")
    torch.set_num_threads(1)
    host, names = packed_views()
    report = dict(device=torch.cuda.get_device_name(), workers=args.workers, checks=verify(host, names))
    workers = ResetWorkers(None, args.workers) if args.workers > 1 else None
    try:
        report["timings"] = [benchmark(host, workers, n, args.repeats or min(15, max(3, 512 // n)))
                             for n in args.sizes]
    finally:
        if workers:
            workers.close()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
