"""Compare exit speed and two hold reward triggers on saved trajectories only."""
from pathlib import Path
import csv

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "outputs/first_exit_8700_20261226/round1"
RESULTS = HERE / "results_8700"


def score(path, checks):
    with np.load(path) as data:
        xy = data["centers"][:, :, 1, :2].astype(float)
        done, clear, goal = data["done"], data["overlap"] == 0, data["goal"]
        ids, gate = data["scene_id"], data["gate"]
        assert data["valid"].all() and np.isclose(data["dt"], .02)
    for j, sid in enumerate(ids):
        hits = np.flatnonzero(clear[:, j])
        if not hits.size:
            continue
        t = int(hits[0])
        assert t > 0 and not done[t - 1, j] and int(checks[sid]["exit_step"]) == t + 1
        ends = np.flatnonzero(done[t:, j])
        last = min(t + 50, t + int(ends[0]) if ends.size else len(done) - 1)
        window = slice(t, last + 1)
        pos = xy[window, j]
        valid = goal[window, j] & clear[window, j]
        eligible = np.flatnonzero(valid)
        row = dict(scene_id=sid, gate_at_exit=int(gate[t, j]), native_at_exit=int(valid[0]),
                   exit_speed_m_s=np.linalg.norm(xy[t, j] - xy[t - 1, j]) / .02,
                   observed_ms=(last - t) * 20, stable_100ms=int(checks[sid]["stable_100ms"]),
                   first_valid_ms=None, valid_pair_at_start=0, drift_first_20ms_mm=None,
                   valid_100ms_from_first=0, stable_100ms_from_first=0)
        for radius in (5, 10, 20):
            row[f"half_score_{radius}mm"] = 0
            row[f"reward_{radius}mm"] = 0.
        if eligible.size:
            start = eligible[0]
            row["first_valid_ms"] = int(start) * 20
            dist = np.linalg.norm(pos[start:] - pos[start], axis=1) * 1000
            # Reference is retained through lapses. No credit at the anchor sample.
            paid = valid[start + 1:] & valid[start:-1]
            if paid.size and paid[0]:
                row["valid_pair_at_start"] = 1
                row["drift_first_20ms_mm"] = dist[1]
            if dist.size >= 6 and paid[:5].all():
                row["valid_100ms_from_first"] = 1
                row["stable_100ms_from_first"] = int(dist[:6].max() <= 5)
            for radius in (5, 10, 20):
                row[f"half_score_{radius}mm"] = int((dist[1:][paid] <= radius).any())
                row[f"reward_{radius}mm"] = float(.02 * 6 * np.exp2(-(dist[1:][paid] / radius)**2).sum())
        yield row


if __name__ == "__main__":
    with (RESULTS / "settling_checks.csv").open() as f:
        checks = {r["scene_id"]: r for r in csv.DictReader(f)}
    rows = [r for path in sorted(DATA.glob("batch_*.npz")) for r in score(path, checks)]
    assert len(rows) == len(checks) and {r["scene_id"] for r in rows} == set(checks)
    with (RESULTS / "hold_trigger.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
