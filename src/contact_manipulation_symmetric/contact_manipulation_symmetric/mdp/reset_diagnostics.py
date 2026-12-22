"""Opt-in, synchronous indexing diagnostics for the MDP reset event."""

from contextlib import contextmanager
import json
from pathlib import Path
import traceback

import torch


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
        report["traceback"] = traceback.format_exc()
        log_dir = getattr(env.cfg, "log_dir", None)
        if log_dir:
            path = Path(log_dir) / "reset_index_failure.json"
            try:
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                error.add_note(f"Reset diagnostic at step {step}: {path}")
            except OSError as io_error:
                error.add_note(f"Could not save reset diagnostic: {io_error}")
        raise
