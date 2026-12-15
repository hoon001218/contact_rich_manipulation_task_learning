"""Synchronous CPU work for the rows in one reset. No scene queue or CUDA fork."""
from __future__ import annotations

from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback
import weakref

from .layout_generator import LayoutGeometryCache
from .sampling import sample_sequential_scene


def worker_count(requested, num_envs):
    if type(requested) is not int or requested < 0:
        raise ValueError("layout_workers must be a nonnegative integer.")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    # Avoid extra processes for single-view play and small probes.
    return min(requested, num_envs, cpus // 2) if num_envs >= 32 and os.name == "posix" else 0


def close_reset_workers(env):
    runtime = getattr(env.unwrapped, "_episode_reset", None)
    workers = getattr(runtime, "workers", None)
    if workers is not None:
        workers.close()


def _sample_job(catalog, cache, job):
    rules, seed, target, blocker, kwargs = job
    try:
        return sample_sequential_scene(catalog, rules, seed=seed, target_id=target,
                                       blocker_id=blocker, geometry_cache=cache, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"Scene generation failed for seed {seed}, layout {kwargs.get('layout')}") from exc


def _serve(channel):
    # Each process owns a read-only catalog and a bounded static geometry
    # cache. All scene seeds and curriculum parameters come from the parent.
    catalog = channel.recv()
    cache = LayoutGeometryCache()
    while True:
        try:
            operation, arguments = channel.recv()
        except EOFError:
            return
        try:
            if operation == "layouts":
                result = [_sample_job(catalog, cache, job) for job in arguments]
            elif operation == "spaces":
                from ..initial_free_space import space_nodes_from_views
                result = space_nodes_from_views(*arguments)
            else:
                raise ValueError(f"Unknown reset operation {operation}.")
        except Exception:
            channel.send((False, traceback.format_exc()))
            return
        channel.send((True, result))
        del arguments, result


def _close(workers):
    for channel, _ in workers:
        channel.close()
    for _, proc in workers:
        try:
            proc.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    workers.clear()


class ResetWorkers:
    """Persistent CPU children. The only in-flight work belongs to the current reset."""

    def __init__(self, catalog, count):
        # A clean Python entry point avoids re-importing the trainer, Kit,
        # PyTorch or the parent CUDA context. Each pipe is local and private.
        self._workers = []
        self.close = weakref.finalize(self, _close, self._workers)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        try:
            for _ in range(count):
                parent, child = socket.socketpair()
                with parent, child:
                    proc = subprocess.Popen(
                        [sys.executable, "-m", __name__, str(child.fileno())],
                        pass_fds=(child.fileno(),), env=env, cwd=Path(__file__).resolve().parents[2],
                        stdin=subprocess.DEVNULL,
                    )
                    self._workers.append((Connection(parent.detach()), proc))
            for channel, _ in self._workers:
                channel.send(catalog)
        except BaseException:
            self.close()
            raise

    def _compute(self, operation, size, batch):
        # Consecutive chunks and ordered receives preserve the supplied ID order.
        count = min(size, len(self._workers))
        if not count:
            raise RuntimeError("CPU reset workers are unavailable.")
        try:
            for i, (channel, _) in enumerate(self._workers[:count]):
                channel.send((operation, batch(slice(i * size // count, (i + 1) * size // count))))
            for channel, _ in self._workers[:count]:
                ok, result = channel.recv()
                if not ok:
                    raise RuntimeError(f"CPU reset worker failed in {operation}\n{result}")
                yield result
        except BaseException:
            self.close()
            raise

    def layouts(self, requests):
        return [s for chunk in self._compute("layouts", len(requests), requests.__getitem__) for s in chunk]

    def spaces(self, packed, calibration, capacity, image_shape):
        import numpy as np

        def batch(rows):
            return packed[rows], calibration[rows], capacity, image_shape

        return np.concatenate(list(self._compute("spaces", len(packed), batch)))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as connection:
        _serve(connection)
