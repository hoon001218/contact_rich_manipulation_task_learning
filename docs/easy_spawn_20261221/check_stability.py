"""Compare archived Blocker tilt costs and pad contact. No simulator or policy is run."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "training_comparison_20261220"))
from assess_wrap import HERE, ROOT, read
from pad_weight_replay import NAMES, WEIGHTS


def up(q):
    """World direction of local +Z for a wxyz quaternion."""
    w, x, y, z = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)], axis=-1)


def collect():
    # The two cohorts overlap. Summarize them separately.
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    wins = read(ROOT / "evaluation_discussion/displacement_phase_scenes.csv")
    early = read(OUT.parent / "training_comparison_20261218/grasp_avoidance.csv")
    with (HERE / "first_pad.csv").open() as file:
        pads = {(r["scope"], r["recording"], r["scene"]): r for r in csv.DictReader(file)}
    for rec in sorted({key[0] for key in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        assert meta["telemetry"]["tactile_pad_names"] == NAMES
        names = meta["telemetry"]["reward_term_names"]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for scope, table in (("first200", early), ("winning", wins)):
                for key, src in table.items():
                    if key[0] != rec:
                        continue
                    k = int(key[1])
                    base = (k - origin) * meta["steps_per_scene"]
                    if scope == "first200":
                        touch = base + round(float(stages[key]["first_contact_s"]) / .02) - 1
                        start, end = touch - int(src["pre_samples"]), touch + 10
                    else:
                        start = base + int(src["episode_start_frame"])
                        touch = start + int(src["contact_step"])
                        end = base + int(src["arrival_frame"]) + 1
                    sl = slice(start, end)
                    pre = touch - start
                    assert base <= start < touch < end and f["episode_step"][start] == 1
                    assert (f["scene_generation"][sl] == k).all()
                    assert (f["episode_index"][sl] == f["episode_index"][touch]).all()
                    assert f["tactile_blocker_valid"][sl].all()
                    mask = f["tactile_blocker_contact"][sl].astype(bool)
                    assert not mask[:pre].any() and mask[pre].any()
                    b, = np.flatnonzero(f["object_blocker"][touch])
                    assert f["object_obb_valid"][sl, b].all()
                    block = up(f["object_obb_rotation_w"][sl, b].astype(float))
                    shelf = up(f["shelf_pose_w"][sl, 3:7].astype(float))
                    angle = np.degrees(np.arccos(np.clip((block*shelf).sum(-1), -1, 1)))
                    predicted = .01 * (1 - 2**(-np.maximum(angle - 5, 0)/45))
                    rewards = f["reward_contributions"][sl].astype(float)
                    cost = -rewards[:, names.index("object_stability")]
                    np.testing.assert_allclose(cost, predicted, atol=1e-7)
                    curr = mask[pre:]
                    held = curr & mask[pre-1:-1]
                    hold = rewards[pre:, names.index("blocker_contact_hold")]
                    np.testing.assert_allclose(hold, .03*(curr.sum(1) + held.sum(1)), atol=1e-6)
                    weighted = .03 * ((curr.astype(float) + held) @ WEIGHTS)
                    p = pads[(scope, *key)]
                    assert int(p["peak"]) == curr.sum(1).max()
                    after = cost[pre:]
                    yield dict(recording=rec, scene=k, seed=p["seed"], scope=scope, asset=p["asset"],
                               group=src.get("group", ""), pre100_command=p["pre100_command"],
                               inner_seen=int(p["inner_seen"]), inner_held=int(p["inner_held"]),
                               peak=int(p["peak"]), pre_steps=pre, steps=len(curr),
                               pre_cost=cost[:pre].sum(), initial_cost=after[0],
                               cost_steps=int((after > 0).sum()), cost=after.sum(),
                               no_contact_cost=after[~curr.any(1)].sum(),
                               peak_deg=angle[pre:].max(), hold=hold.sum(), hold_b=weighted.sum())


def scene_costs(paired):
    """Include short attempts and retries. Stop at first success or the scene end."""
    stages = read(ROOT / "evaluation_discussion/stage_scene_comparisons.csv")
    for rec in sorted({key[0] for key in stages}):
        meta = json.loads((ROOT / rec / "metadata.json").read_text())
        assert meta["iteration"] == 88700 and meta["step_dt_s"] == .02
        steps = meta["steps_per_scene"]
        names = meta["telemetry"]["reward_term_names"]
        with h5py.File(ROOT / rec / "telemetry.h5", "r") as f:
            origin = int(f["scene_generation"][0])
            for (record, scene), row in stages.items():
                if record != rec:
                    continue
                start = (int(scene) - origin) * steps
                n = int(row["arrival_frame"]) + 1 if row["arrival_frame"] else steps
                sl = slice(start, start + n)
                assert (f["scene_generation"][sl] == int(scene)).all()
                assert f["tactile_blocker_valid"][sl].all()
                episode = f["episode_index"][sl]
                contact = f["tactile_blocker_contact"][sl].any(axis=1)
                commands = f["accepted_action"][sl, 8:12]
                cost = -f["reward_contributions"][sl, names.index("object_stability")].astype(float)
                hold = f["reward_contributions"][sl, names.index("blocker_contact_hold")].astype(float)
                assert np.isfinite(cost).all() and (cost >= 0).all()
                bounds = np.r_[0, np.flatnonzero(np.diff(episode)) + 1, n]
                strategies = defaultdict(list)
                # Each phase restarts with the episode's first measured Blocker contact.
                phase = np.full(n, "untouched", dtype="U10")
                for a, b in zip(bounds[:-1], bounds[1:]):
                    hits = np.flatnonzero(contact[a:b])
                    if hits.size:
                        t = a + hits[0]
                        phase[a:t] = "before"
                        phase[t:min(t + 10, b)] = "initial"
                        phase[t+10:b] = "later"
                        # Compare commands for the same layout. Use the logged rewards, including
                        # terminal values. These discounted sums do not reconstruct PPO advantages.
                        if t - a >= 5:
                            cmd = commands[t-5]
                            mode = "flex" if (cmd == 2).all() else "extend" if (cmd == -2).all() else "mixed"
                            discount = .95 ** np.arange(b - t + 5)
                            c = cost[t-5:b]
                            strategies[mode].append((c.sum(), c @ discount, hold[t-5:b] @ discount))
                if "flex" in strategies and "extend" in strategies:
                    pair = dict(recording=rec, scene=scene, seed=row["seed"], asset=row["object"])
                    for mode in ("flex", "extend"):
                        pair[mode + "_attempts"] = len(strategies[mode])
                        means = np.mean(strategies[mode], axis=0)
                        for col, val in zip(("total_cost", "discounted_cost", "discounted_hold"), means):
                            pair[mode + "_" + col] = val
                    paired.append(pair)
                result = dict(recording=rec, scene=scene, seed=row["seed"], success=row["success"],
                              episodes=len(bounds)-1, steps=n, cost=cost.sum(),
                              hold=hold.sum())
                for name in ("untouched", "before", "initial", "later"):
                    result[name + "_steps"] = (phase == name).sum()
                    result[name + "_cost"] = cost[phase == name].sum()
                yield result


def summarize(rows, label, group):
    cases = len(group)
    cost = sum(r["cost"] for r in group)
    hold_b = sum(r["hold_b"] for r in group)
    rows.append(dict(scope=group[0]["scope"], subset=label, n=cases,
                     pre_any=sum(r["pre_cost"] > 0 for r in group),
                     first_any=sum(r["initial_cost"] > 0 for r in group),
                     any_cost=sum(r["cost"] > 0 for r in group),
                     steps=sum(r["steps"] for r in group),
                     cost_steps=sum(r["cost_steps"] for r in group),
                     mean_peak_deg=np.mean([r["peak_deg"] for r in group]),
                     median_peak_deg=np.median([r["peak_deg"] for r in group]),
                     mean_cost=cost/cases, mean_hold_b=hold_b/cases,
                     cost_pct_hold_b=100*cost/hold_b,
                     cost_pct_hold_logged=100*cost/sum(r["hold"] for r in group),
                     max_cost=max(r["cost"] for r in group)))


if __name__ == "__main__":
    rows = list(collect())
    report = []
    for scope, count in (("first200", 187), ("winning", 210)):
        sample = [r for r in rows if r["scope"] == scope]
        assert len(sample) == count
        summarize(report, "all", sample)
        if scope == "first200":
            for value in (0, 1):
                summarize(report, f"pre_cost=0 inner_seen={value}",
                          [r for r in sample if r["pre_cost"] == 0 and r["inner_seen"] == value])
        for key in ["inner_seen", "group", "pre100_command"]:
            for value in sorted({r[key] for r in sample} - {""}):
                summarize(report, f"{key}={value}", [r for r in sample if r[key] == value])
    paired = []
    scenes = list(scene_costs(paired))
    assert len(scenes) == 324 and len(paired) == 25
    for field in ("total_cost", "discounted_cost", "discounted_hold"):
        flex, extend = np.array([[r[f"{cmd}_{field}"] for r in paired] for cmd in ("flex", "extend")])
        print(field, "flex, extend, both zero, flex greater, extend greater:",
              flex.mean(), extend.mean(), ((flex == 0) & (extend == 0)).sum(),
              (flex > extend).sum(), (extend > flex).sum())
    print({k: sum(r[k] for r in scenes) for k in list(scenes[0])[4:]})
    for stem, data in (("archived_stability", rows), ("stability_summary", report),
                       ("stability_by_scene", scenes), ("stability_paired", paired)):
        with (OUT / f"{stem}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print((OUT / "stability_summary.csv").read_text())
