"""Offline check of proposed settling criteria, using only the original one-window data."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "outputs/first_exit_8700_20261226/round1"
RESULTS = HERE / "results_8700"
LAYOUTS = HERE.parent / "ablation_scene_plan_20261224/v1/layouts.h5"


def inside(xy, rects):
    patches = np.asarray(rects)
    return ((xy[:, None] >= patches[:, ::2]) & (xy[:, None] <= patches[:, 1::2])).all(2).any(1)


def stable_start(pos, valid, steps=5, radius_mm=5):
    """First full window within radius of the first point. Six samples span 100 ms."""
    if len(valid) <= steps:
        return None
    ok = np.lib.stride_tricks.sliding_window_view(valid, steps + 1).all(-1)
    for k in np.flatnonzero(ok):
        delta = pos[k:k + steps + 1] - pos[k]
        if (np.linalg.norm(delta, axis=-1) * 1000 <= radius_mm).all():
            return int(k)
    return None


def score(path, scene_map):
    with np.load(path) as z:
        assert np.isclose(z["dt"], 0.02) and z["valid"].all()
        xy = z["centers"][:, :, 1, :2].astype(float)
        done, clear, goal = z["done"], z["overlap"] == 0, z["goal"]
        height, gate, pads = z["height"], z["gate"], z["pads"]
        ids = z["scene_id"]
    for j, sid in enumerate(ids):
        hits = np.flatnonzero(clear[:, j])
        if not hits.size:
            continue
        t = int(hits[0])
        ends = np.flatnonzero(done[t:, j])
        last = min(t + 50, t + int(ends[0]) if ends.size else len(done) - 1)
        segment = slice(t, last + 1)
        pos = xy[segment, j]
        layout = scene_map[sid]
        pocket = inside(pos, layout["pockets"])
        route = pocket | inside(pos, layout["pocket_front_corridors"])
        valid = clear[segment, j] & goal[segment, j]
        first = stable_start(pos, valid)
        out = dict(scene_id=sid, exit_step=t+1, observed_ms=(last-t)*20,
                   gate_at_exit=int(gate[t,j]), native_at_exit=int(valid[0]),
                   above_10mm_at_exit=int(height[t,j] > 0.010),
                   pocket_at_exit=int(pocket[0]), route_at_exit=int(route[0]),
                   xy_peak_100ms_mm=np.linalg.norm(pos[:6]-pos[0],axis=-1).max()*1000 if len(pos)>=6 else None,
                   valid_seen=int(valid.any()), valid_pocket_seen=int((valid & pocket).any()),
                   valid_route_seen=int((valid & route).any()),
                   valid_100ms=int(stable_start(pos,valid,radius_mm=np.inf) is not None),
                   stable_100ms=int(first is not None),
                   stable_pocket_100ms=int(stable_start(pos,valid & pocket) is not None),
                   stable_route_100ms=int(stable_start(pos,valid & route) is not None),
                   stable_delay_ms=(first+5)*20 if first is not None else None,
                   pads_on_confirmation=int(pads[t+first+5,j]) if first is not None else None,
                   xy_shift_on_confirmation_mm=1000*np.linalg.norm(pos[first+5]-pos[0]) if first is not None else None)
        yield out


if __name__ == "__main__":
    with h5py.File(LAYOUTS, "r") as f:
        layouts = dict(zip(f["scene_id"].asstr()[:], map(json.loads, f["sample_json"][:])))
    rows = [r for path in sorted(DATA.glob("batch_*.npz")) for r in score(path, layouts)]
    with (RESULTS / "after_exit_1s.csv").open() as f:
        expected = {s["scene_id"]:int(s["exit_step"]) for s in csv.DictReader(f)}
    assert len(rows) == len(expected) and {r["scene_id"]:r["exit_step"] for r in rows} == expected
    with (RESULTS / "settling_checks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
