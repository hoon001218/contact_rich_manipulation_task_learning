"""Counterfactual time waiver at the first full exit in each model_8700 recording."""

import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "outputs/first_exit_8700_20261226/round1"
OUT = HERE / "results_8700"
GAMMA = 0.95


def scores(path):
    with np.load(path) as z:
        overlap, initial = z["overlap"], z["initial_overlap"]
        thumb, pads, gate = z["thumb"] > 0, z["pads"], z["gate"]
        done, names, ids = z["done"], z["term_names"], z["scene_id"]
        failure = z["term"][..., names != "time_out"].any(-1)
        assert z["valid"].all() and (initial > 0).all() and np.isclose(z["dt"], .02)
        assert not (gate & ~thumb).any()
        assert not (gate[1:] & (~thumb[:-1] | done[:-1])).any()
    for j, sid in enumerate(ids):
        exits = np.flatnonzero(overlap[:, j] == 0)
        if not exits.size:
            continue
        t = int(exits[0])
        resets = np.flatnonzero(done[:t, j])
        start = int(resets[-1]) + 1 if resets.size else 0
        episode = slice(start, t + 1)
        consecutive = t >= start + 2 and (pads[t-2:t+1, j] > 0).all()
        # The three samples can use different pads. Keep the same precondition
        # for every alternative. A later exit is a separate waiver decision.
        if not consecutive:
            continue
        # Gate activation does not require an actual improvement. Reconstruct
        # how much first-time clearance progress coincides with an open gate.
        clear = 1 - overlap[episode, j] / initial[j]
        best = np.maximum.accumulate(np.r_[np.float32(0), clear])
        gains = np.diff(best) * gate[episode, j]
        # Count savings only until re-entry, failure, timeout or recording end.
        live = (overlap[t:, j] == 0) & ~failure[t:, j]
        live[1:] &= ~done[t:-1, j]
        steps = int(np.logical_and.accumulate(live).sum())
        # gate[t-1] and gate[t] represent the two intervals within the three samples.
        yield dict(scene_id=sid, start_step=start+1, exit_step=t+1,
                   thumb_ever=int(thumb[episode, j].any()), thumb_at_exit=int(thumb[t, j]),
                   thumb_last_three=int(thumb[t-2:t+1, j].all()),
                   gate_ever=int(gate[episode, j].any()), gate_at_exit=int(gate[t, j]),
                   gate_in_three_samples=int(gate[t-1:t+1, j].any()),
                   gated_clearance_fraction=float(gains.sum()),
                   clearance_reward=float((gains * pads[episode, j]).sum()) * 30 * .02,
                   saved_steps=steps,
                   discounted_saving_early=.001 * (1-GAMMA**steps) / (1-GAMMA))


if __name__ == "__main__":
    rows = [r for path in sorted(RAW.glob("batch_*.npz")) for r in scores(path)]
    assert len(rows) == 2378 and len({r["scene_id"] for r in rows}) == len(rows)
    with (OUT / "thumb_waiver.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for k in ("thumb_ever", "thumb_at_exit", "thumb_last_three", "gate_ever", "gate_at_exit", "gate_in_three_samples"):
        print(f"{k}: {sum(r[k] for r in rows)} / {len(rows)}")
