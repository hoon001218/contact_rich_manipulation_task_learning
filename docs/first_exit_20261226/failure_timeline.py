"""Build an offline timeline for the closest approach in each unsuccessful layout."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from summarize import DT, STEPS


def traces(raw, source):
    records = {}
    with source.open(newline="", encoding="utf-8") as f:
        rows = {r["scene_id"]:r for r in csv.DictReader(f)}
    wanted = defaultdict(set)
    for key,row in rows.items():
        wanted[int(row["peak_round"])].add(key)
    for period, need in wanted.items():
        for file in sorted((raw / f"round{period}").glob("batch_*.npz")):
            with np.load(file, allow_pickle=False) as z:
                ids = z["scene_id"].astype(str)
                matches = [(j,k) for j,k in enumerate(ids) if k in need]
                if not matches:
                    continue
                region, done, area = z["region"], z["done"], z["overlap"]
                initial = z["initial_overlap"]
                gate, pads = z["gate"], z["pads"]
                center = z["centers"][:,:,1,:2]
                for i,k in matches:
                    row = rows[k]
                    peak = int(row["peak_step"])-1
                    prior = np.flatnonzero(done[:peak,i])
                    start = int(prior[-1]+1) if len(prior) else 0
                    stop = peak + int(row["peak_to_end_steps"])
                    assert stop < STEPS and not done[start:stop,i].any()
                    assert bool(done[stop,i]) == (row["peak_episode_end"] != "window_end")
                    lo, hi = region[i,::2], region[i,1::2]
                    xy = center[start:stop+1,i]
                    gap = np.maximum(lo-xy, xy-hi).max(axis=1)*1000
                    offset = peak-start
                    reentry = np.flatnonzero(gap[offset:]<0)
                    delay = int(reentry[0]) if gap[offset]>=0 and len(reentry) else None
                    assert (str(delay) if delay is not None else "") == row["peak_return_steps"]
                    if delay is not None:
                        assert gate[peak:peak+delay+1,i].all()==int(row["peak_return_gate_held"])
                    # Rank by relative improvement, as in the evaluator. The
                    # absolute minimum can be in another window (especially on
                    # zero-gain ties with small offsets in the initial overlap).
                    gain = 100 * max(0., 1. - float(area[peak,i]) / float(initial[i]))
                    assert np.isclose(gain, float(row["peak_pct"]), atol=1e-9, rtol=0)
                    assert peak == np.argmin(area[:,i])
                    records[k] = dict(blocker=row["blocker"], level=row["difficulty"], rd=period,
                        step=peak+1, best=offset, pct=float(row["peak_pct"]), delay=delay, end=row["peak_episode_end"],
                        gate=gate[start:stop+1,i].astype(int).tolist(), pads=pads[start:stop+1,i].tolist(),
                        gap=np.round(gap.astype(float),3).tolist(),
                        area=np.round(area[start:stop+1,i].astype(float)*1e6,7).tolist())
    assert records.keys()==rows.keys()
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args=parser.parse_args()
    folder = args.results / "failures"
    data = traces(args.raw, folder / "per_scene.csv")
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = html.replace("__STEP__", str(DT)).replace("__DATA__", json.dumps(data, separators=(",",":")).replace("<", r"\u003c"))
    (folder/"timeline.html").write_text(page,encoding="utf-8")
    print("Checked peak and termination sequence of",len(data),"scenes.")
