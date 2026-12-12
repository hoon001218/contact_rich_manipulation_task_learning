"""Replay identical float32 inputs on the historical and current clearance kernels.

Use hull_validation_data.py, prepare_hull_archive.py and prepare_hull_layouts.py
to prepare the corresponding NPZ inputs. No training, scene or checkpoint is needed.
"""

import argparse
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import warp as wp

from hull_validation_data import DEFAULT_OUTPUT, oracle
from test_mdp import task


BASE = "a906821d2fc6bc1b36dd8207566b29c28924701d"
ROOT = Path(__file__).resolve().parents[3]
GATE = 1.e-5  # m², area condition only


def load_baseline(work):
    """Only import the original geometry functions, without importing the old task."""
    path = Path(task.__file__).resolve().relative_to(ROOT)
    source = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT, text=True)
    module = Path(work) / "hull_baseline_a906821.py"
    module.write_text("import torch\nimport warp as wp\n" + source[source.index("def _cross2("):source.index("def object_geometry(")])
    spec = importlib.util.spec_from_file_location(module.stem, module)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[module.stem] = baseline
    spec.loader.exec_module(baseline)
    return baseline


def measure(mod, corners, region, device):
    parts = []
    for i in range(0, len(corners), 8192):
        c = torch.from_numpy(corners[i:i+8192]).to(device)[:, None]
        r = torch.from_numpy(region[i:i+8192]).to(device)
        valid = torch.ones(c.shape[:2], dtype=torch.bool, device=device)
        area, overlap = mod.projected_areas(c, valid, r)
        parts.append(torch.stack((area[:, 0], overlap[:, 0]), dim=-1).cpu().numpy())
    return np.concatenate(parts).astype(float).T


def summary(name, group, method, reference, observed, area_error=None):
    err = np.abs(observed - reference) * 1.e6
    passed = (observed >= 0) & (observed <= GATE)
    expected = reference <= GATE
    return dict(dataset=name, group=group, method=method, count=len(err),
                nonfinite=int((~np.isfinite(err)).sum()), mae_mm2=err.mean(), p99_mm2=np.quantile(err, .99),
                max_error_mm2=err.max(), over_0_01_mm2=int((err > .01).sum()),
                over_0_1_mm2=int((err > .1).sum()), over_1_mm2=int((err > 1.).sum()),
                over_10pct_for_ref_ge_1mm2=int(((reference >= 1.e-6) & (err > .1 * reference * 1.e6)).sum()),
                area_false_pass=int((passed & ~expected).sum()), area_false_reject=int((~passed & expected).sum()),
                max_footprint_error_mm2=np.max(area_error) if area_error is not None else None)


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def gpu_timing(old, corners, regions, rounds=40, repeats=50):
    """Time 1,024 environments with 25 slots and one active Blocker per row."""
    c = torch.from_numpy(corners[:1024]).cuda()[:, None].expand(-1, 25, -1, -1).contiguous()
    r = torch.from_numpy(regions[:1024]).cuda()
    role = torch.zeros((1024, 25), dtype=torch.bool, device="cuda")
    role[:, 1] = True
    initial = torch.full((1024,), .005, device="cuda")

    def old_step():
        clean = torch.nan_to_num(c, nan=0., posinf=0., neginf=0.)
        _, overlap = old.projected_areas(clean, role, r)
        valid = (torch.isfinite(c).all((-2, -1)) | ~role).all(-1)
        return torch.where(valid, overlap.sum(-1), float("nan"))

    calls = dict(old_projection=lambda: old.projected_areas(c, role, r),
                 new_projection=lambda: task.projected_areas(c, role, r),
                 old_checked=old_step, new_checked=lambda: task._blocker_access_overlap(c, role, r, initial))
    torch.cuda.synchronize()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        graphs = {}
        for key, call in calls.items():
            for _ in range(10):
                call()
            graphs[key] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[key], stream=torch.cuda.current_stream()):
                for _ in range(repeats):
                    call()
            graphs[key].replay()
        for i in range(rounds):
            row = dict(round=i)
            for key in (list(calls) if i % 2 == 0 else list(reversed(calls))):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[key].replay()
                end.record()
                end.synchronize()
                row[key + "_us"] = start.elapsed_time(end) * 1000 / repeats
            rows.append(row)
    return rows


def compare(args, old):
    devices = ["cpu", "cuda"] if args.cuda else ["cpu"]
    summaries, failures = [], []
    for name in args.datasets:
        print("Reading", name, flush=True)
        with np.load(args.directory / f"{name}.npz") as f:
            data = dict(f)
        c, r, groups = data["corners"], data["region"], data["group"]
        area, ref = (data["areas"], data["overlaps"]) if "areas" in data else oracle(c, r)
        values = dict(group=groups, reference_mm2=ref * 1.e6, footprint_mm2=area * 1.e6)
        for col in ("seed", "scene", "frame", "recording", "logged_overlap_mm2", "logged_inferred_mm2"):
            if col in data:
                values[col] = data[col]
        if name == "archive":
            for group, key in (("archive_motion", "logged_overlap_mm2"), ("archive_reset", "logged_inferred_mm2")):
                mask = groups == group
                summaries.append(summary(name, group, key, ref[mask], data[key][mask] * 1.e-6))
        for device in devices:
            for label, mod in (("old", old), ("new", task)):
                method = f"{device}_{label}"
                observed_area, observed = measure(mod, c, r, device)
                area_error = np.abs(area - observed_area) * 1.e6
                values[method + "_mm2"] = observed * 1.e6
                for group in [*np.unique(groups), "all"]:
                    mask = groups == group if group != "all" else slice(None)
                    rec = summary(name, group, method, ref[mask], observed[mask], area_error[mask])
                    summaries.append(rec)
                print(name, method, rec, flush=True)
                if label == "new" and (not np.isfinite(observed_area).all() or rec["nonfinite"] or
                                       rec["over_0_01_mm2"] or rec["max_footprint_error_mm2"] > .01 or
                                       rec["area_false_pass"] or rec["area_false_reject"]):
                    failures.append((name, method))
        if name == "archive":
            mask = (groups != "archive_motion") | (np.abs(values["logged_overlap_mm2"] - values["reference_mm2"]) > .1)
            save(args.directory / "archive_audit.csv", [
                {k: v[i] for k, v in values.items()} for i in np.flatnonzero(mask)])
        np.savez_compressed(args.directory / (name + "_results.npz"), **values)
        if args.cuda and name == "synthetic":
            idx = np.random.default_rng(42).permutation(len(c))[:1024]
            timing = gpu_timing(old, c[idx], r[idx])
            save(args.directory / "timings.csv", timing)
            print(torch.cuda.get_device_name(), "median us", {
                k: np.median([row[k] for row in timing]) for k in timing[0] if k.endswith("_us")}, flush=True)
    save(args.directory / "summary.csv", summaries)
    if failures:
        raise AssertionError(f"Check reference differences for {failures}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUTPUT.parent)
    parser.add_argument("--datasets", nargs="+", choices=["synthetic", "archive", "layouts", "sensitivity"],
                        default=["synthetic", "archive", "layouts"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cuda:
        wp.init()
    with tempfile.TemporaryDirectory() as work:
        compare(args, load_baseline(work))
