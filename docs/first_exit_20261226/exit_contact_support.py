"""Compare exit contact and native success in the original model_8700 replay."""
from pathlib import Path
import csv

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "outputs/first_exit_8700_20261226/round1"
OUT = HERE / "results_8700"


def measure(path, followup):
    with np.load(path) as z:
        clear = z["overlap"] == 0
        contact = z["pads"] > 0
        goal, done, height = z["goal"], z["done"], z["height"]
        fail = z["term"][..., z["term_names"] != "time_out"].any(-1)
        ids = z["scene_id"]
        assert z["valid"].all() and np.isclose(z["dt"], .02)
    for j, sid in enumerate(ids):
        if not clear[:, j].any():
            assert sid not in followup
            continue
        t = int(clear[:, j].argmax())
        ref = followup[sid]
        assert t + 1 == int(ref["exit_step"])
        three = t >= 2 and not done[t-2:t, j].any() and contact[t-2:t+1, j].all()
        # Observe only the first uninterrupted exit. Exclude the failure step
        # since the native alive cost is already zero at failure.
        outside = clear[t:t+51, j] & ~fail[t:t+51, j]
        outside[1:] &= ~np.logical_or.accumulate(done[t:t+len(outside)-1, j])
        end = t + (int((~outside).argmax()) if not outside.all() else len(outside))
        full = end == t + 51
        assert full == (ref["outcome"] == "clear_1s")
        held = np.logical_and.accumulate(contact[t:end, j])
        supported_goal = goal[t:end, j]
        yield dict(scene_id=sid, exit_step=t+1, contact_three=int(three),
                   failure_at_exit=int(fail[t, j]), native_at_exit=int(goal[t, j]),
                   clear_alive_samples=end-t, native_samples=int(supported_goal.sum()),
                   native_and_contact_first_100ms=int(len(held) >= 6 and held[5] and supported_goal[:6].all()),
                   clear_1s=int(full), continuous_contact_1s=int(held[-1]) if full else None,
                   native_at_1s=int(supported_goal[-1]) if full else None,
                   obb_bottom_over_10mm_at_1s=int(height[end-1, j] > .010) if full else None)


if __name__ == "__main__":
    with (OUT / "after_exit_1s.csv").open() as f:
        followup = {r["scene_id"]: r for r in csv.DictReader(f)}
    rows = [r for path in sorted(RAW.glob("batch_*.npz")) for r in measure(path, followup)]
    assert len(rows) == len(followup) and {r["scene_id"] for r in rows} == set(followup)
    with (OUT / "exit_contact_support.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
