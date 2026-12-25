"""Opt-in, synchronous indexing diagnostics for the MDP reset event."""

from contextlib import contextmanager
import json
from pathlib import Path
import traceback

import torch


def _save_failure(env, report, error, filename):
    """Never query the GPU after a failed launch."""
    log_dir = getattr(env.cfg, "log_dir", None)
    if not log_dir:
        return
    path = Path(log_dir) / filename
    try:
        report["traceback"] = traceback.format_exc()
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        error.add_note(f"Reset diagnostic at step {report['step']}: {path}")
    except (OSError, TypeError, ValueError) as io_error:
        error.add_note(f"Could not save reset diagnostic: {io_error}")


class _RobotStartTrace:
    """Keep the previous phase named until all its device work has finished."""

    def __init__(self, env):
        self.device = torch.device(env.device)
        self.report = dict(step=env.common_step_counter, seed=env.cfg.seed, phase="entry")

    def begin(self, phase, **details):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.report.update(last_completed=self.report["phase"], phase=phase, **details)

    def check_selection(self, chosen, width, q, actual, heights):
        self.begin("check_indices")
        indices = chosen.tolist()
        sizes = [len(q), actual.numel() // 3, len(heights)]
        self.report.update(chosen=indices, source_rows=sizes)
        if (sizes != [len(indices) * width] * 3 or
                any(index // width != row for row, index in enumerate(indices))):
            raise IndexError("Robot start candidate outside its source row.")
        self.begin("gather")


@contextmanager
def trace_robot_starts(env, runtime):
    trace = _RobotStartTrace(env)
    try:
        trace.begin("layout")
        yield trace
        trace.begin("exit")
    except Exception as error:
        snapshot = getattr(runtime, "reset_trace_snapshot", None)
        if snapshot is not None and snapshot[0] == trace.report["step"]:
            trace.report.update(layout_ids=snapshot[1], episode_seeds=snapshot[2])
        _save_failure(env, trace.report, error, "robot_start_failure.json")
        raise


class _ResetIndexTrace(torch.overrides.TorchFunctionMode):
    """Fence indexed operations so the exception traceback retains their call site."""

    def __init__(self, ids, report):
        self.ids = ids
        self.report = report

    def sync(self, phase):
        self.report["phase"] = phase
        if self.ids.is_cuda:
            torch.cuda.synchronize(self.ids.device)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.__name__
        if name not in ("__getitem__", "__setitem__", "gather", "index_select") or len(args) < 2:
            return func(*args, **kwargs)
        index = args[1] if name.startswith("__") else kwargs.get("index", args[-1])
        if isinstance(index, tuple):
            index = next((v for v in index if isinstance(v, torch.Tensor)), None)
        if not isinstance(index, torch.Tensor):
            return func(*args, **kwargs)

        self.report.update(operation=name, tensor_shape=list(args[0].shape), index_shape=list(index.shape),
                           ids_before_index=None, index_range=None)
        self.sync("before_index")
        if index is self.ids:
            # Check again immediately before each access, including in-range changes.
            self.report["ids_before_index"] = index.tolist()
            if self.report["ids_before_index"] != self.report["entry_ids"]:
                raise RuntimeError("Environment IDs changed during reset_task.")
        elif index.numel() and index.dtype in (torch.int32, torch.int64):
            # Preserve the range of other indices (e.g. object slots) before launch.
            self.report["index_range"] = [int(x) for x in torch.aminmax(index)]
        self.report["phase"] = "index"
        result = func(*args, **kwargs)
        self.sync("after_index")
        self.report["phase"] = "between_indices"
        return result


@contextmanager
def trace_reset_indices(env, env_ids):
    """Only read host values when reporting a failed CUDA context."""
    step = env.common_step_counter
    report = dict(step=step, seed=getattr(env.cfg, "seed", None), num_envs=env.num_envs, phase="entry")
    snapshot = getattr(getattr(env, "_episode_reset", None), "reset_trace_snapshot", None)
    if snapshot is not None and snapshot[0] == step:
        report.update(layout_ids=snapshot[1], episode_seeds=snapshot[2])
    try:
        ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None
               else torch.as_tensor(env_ids, device=env.device, dtype=torch.long))
        trace = _ResetIndexTrace(ids, report)
        trace.sync("entry")
        report["entry_ids"] = ids.tolist()
        if "layout_ids" in report and report["layout_ids"] != report["entry_ids"]:
            raise RuntimeError("Environment IDs changed between layout generation and reset_task.")
        with trace:
            yield
        trace.sync("exit")
    except Exception as error:
        _save_failure(env, report, error, "reset_index_failure.json")
        raise
