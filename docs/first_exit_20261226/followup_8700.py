"""Follow first exits until the first terminal frame, never crossing a reset."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "outputs/first_exit_8700_20261226"
OUT = HERE / "results_8700"


def analyze(src, scores):
    with np.load(src) as z:
        ids, names = z["scene_id"], z["term_names"]
        area, done, term = z["overlap"], z["done"], z["term"]
        goal, pads, height = z["goal"], z["pads"], z["height"]
        ctr, reg = z["centers"][:, :, 1, :2], z["region"]
        assert area.shape[0] == 400 and np.isclose(z["dt"], 0.02)
        assert z["valid"].all() and np.array_equal(done, term.any(-1))
    for i, sid in enumerate(ids):
        row = scores[sid]
        hit = np.flatnonzero(area[:, i] == 0)
        assert bool(len(hit)) == bool(int(row["success"]))
        if not len(hit):
            continue
        h = hit[0]
        assert h + 1 == int(row["cutoff_step"]) and goal[h, i] == int(row["native_success_at_exit"])
        stops = np.flatnonzero(done[h:, i])
        last = h + stops[0] if len(stops) else len(area) - 1
        stop = min(h + 50, last)
        a = area[h:stop + 1, i]
        xy = ctr[h:stop + 1, i]
        inside = ((xy > reg[i, ::2]) & (xy < reg[i, 1::2])).all(-1)
        native = goal[h:stop + 1, i]
        causes = names[term[stop, i]]
        fail = (causes != "time_out").any()
        observed = stop == h + 50
        if (a > 0).any():
            outcome = "reentered"
        elif fail:
            outcome = "failure_while_clear"
        elif not observed:
            outcome = "censored"
        else:
            outcome = "clear_1s"
        yield dict(scene_id=sid, blocker=row["blocker"], exit_side=row["exit_side"],
                   exit_step=h + 1, end_step=stop + 1, outcome=outcome,
                   term_within_1s="|".join(causes), failure_within_1s=int(fail),
                   center_return=int(inside.any()), native_at_exit=int(native[0]),
                   native_seen_within_1s=int(native.any()),
                   native_at_1s=int(native[-1]) if observed else None,
                   contact_at_1s=int(pads[stop, i] > 0) if observed else None,
                   continuous_contact_1s=int((pads[h:stop + 1, i] > 0).all()) if observed else None,
                   pads_at_1s=int(pads[stop, i]) if observed else None,
                   height_mm_at_1s=1000 * float(height[stop, i]) if observed else None,
                   native_continuous_1s=int(native.all()) if observed else None,
                   clear_and_native_at_1s=int(outcome == "clear_1s" and native[-1]),
                   native_seen_same_attempt=int(goal[h:last + 1, i].any()),
                   native_at_timeout=int(goal[last, i] and "time_out" in names[term[last, i]]))


if __name__ == "__main__":
    with (OUT / "per_scene.csv").open() as f:
        scores = {r["scene_id"]: r for r in csv.DictReader(f)}
    rows = [r for src in sorted((DATA / "round1").glob("batch_*.npz")) for r in analyze(src, scores)]
    assert len(rows) == len({r["scene_id"] for r in rows}) == sum(int(r["success"]) for r in scores.values())
    with (OUT / "after_exit_1s.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
