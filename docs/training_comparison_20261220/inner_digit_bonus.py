"""Rescore two alternative rewards using old rollouts, with no simulator or GPU."""
import json

import h5py
import numpy as np

from assess_wrap import HERE, ROOT, read, save


def inner_count(previous, current):
    # A pad must persist, and each digit can add at most one unit.
    held = previous & current
    return sum(held[:, a:b].any(1).astype(int) for a, b in
               [(1, 4), (5, 7), (8, 10), (11, 13), (14, 16)])


def windows():
    source = read(HERE / "wrap_scenes.csv")
    info = read(HERE.parent / "training_comparison_20261218/grasp_avoidance.csv")
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    for rec in sorted({k[0] for k in source}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        terms = meta["telemetry"]["reward_term_names"]
        cols = [terms.index(t) for t in ("clearance", "blocker_relocation", "blocker_contact_hold")]
        assert meta["step_dt_s"] == .02 and meta["iteration"] == 88700
        names = meta["telemetry"]["tactile_pad_names"]
        assert [i for i, n in enumerate(names) if n.endswith("_4" if "thumb" in n else "_3")] == [4,7,10,13,16]
        with h5py.File(ROOT/rec/"telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for k, old in source.items():
                if k[0] != rec or not int(old["eligible"]):
                    continue
                i = (int(k[1])-origin)*meta["steps_per_scene"] + round(float(stages[k]["first_contact_s"])/.02)-1
                sl = slice(i-1, i+10)
                assert (f["episode_index"][sl] == f["episode_index"][i]).all()
                assert f["tactile_blocker_valid"][sl].all()
                pads = f["tactile_blocker_contact"][sl].astype(bool)
                assert not pads[0].any() and pads[1].any()
                n = pads[1:].sum(1)
                h = inner_count(pads[:-1], pads[1:])
                assert (h <= n).all() and not h[0]
                c, r, contact = f["reward_contributions"][i:i+10][:,cols].astype(float).T
                np.testing.assert_allclose(contact, .03*(n + (pads[:-1] & pads[1:]).sum(1)), atol=1e-6)
                progress = c+r
                assert np.isclose(progress.sum(), float(old["progress"]))
                assert (progress >= 0).all() and not progress[n == 0].any()
                hold_add = .02 * 1.5 * h
                move_add = progress * .5 * h / np.maximum(1,n)
                assert np.all(move_add <= .5 * progress + 1.e-10)
                def onset(s):
                    return 20*int(np.flatnonzero(s > 0)[0]) if s.any() else ""
                yield dict(recording=rec, scene=k[1], seed=stages[k]["seed"], asset=info[k]["asset"],
                           early_mm=old["early_mm"], arrived=old["arrived"], arrival_mm=old["arrival_mm"],
                           pre100_action=info[k]["pre100_action"], peak_n=n.max(), peak_held_digits=h.max(),
                           base_hold=contact.sum(), base_progress=progress.sum(),
                           hold_add=hold_add.sum(), move_add=move_add.sum(),
                           hold_add_without_progress=hold_add[progress == 0].sum(),
                           first_hold_ms=onset(hold_add), first_move_ms=onset(move_add),
                           hold_steps=(h>0).sum(), move_steps=(move_add>0).sum())


def summarize(rows):
    arrived = np.array([int(row["arrived"]) for row in rows], dtype=bool)
    kept = arrived & np.array([float(row["arrival_mm"] or "inf") < 10 for row in rows])
    large = np.array([float(row["early_mm"]) >= 50 for row in rows])
    assert kept.sum() == 33
    for key in ("base_hold", "base_progress", "hold_add", "move_add", "base_progress+move_add"):
        values = np.array([sum(row[item] for item in key.split("+")) for row in rows])
        yield dict(score=key, scenes=len(rows), positive=int((values>0).sum()), total=values.sum(),
                   positive_median=np.median(values[values>0]),
                   arrival_share_pct=100*values[arrived].sum()/values.sum(),
                   early_displaced_50_share_pct=100*values[large].sum()/values.sum(),
                   kept_arrival_share_pct=100*values[kept].sum()/values.sum())


if __name__ == "__main__":
    rows = list(windows())
    assert len(rows) == 180
    save("inner_digit_scenes.csv", rows)
    summary = list(summarize(rows))
    save("inner_digit_summary.csv", summary)
    for line in summary:
        print(line)
    for key in ("hold_steps", "move_steps", "hold_add_without_progress"):
        print(key, sum(r[key] for r in rows))
    for command in (-2, "mixed", 2):
        part = [r for r in rows if (float(r["pre100_action"]) == command if command != "mixed"
                                     else abs(float(r["pre100_action"])) != 2)]
        print(command,len(part),sum(r["hold_add"] > 0 for r in part),sum(r["move_add"] > 0 for r in part))
