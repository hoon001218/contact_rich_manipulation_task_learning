"""Separate how a scene moved from how its simulator episodes ended (CPU only)."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from summarize import DT, STEPS, write_csv


TERMS = ("hand_velocity", "time_out", "object_drop", "shelf_displacement", "target_displacement")
ENDS = ("hand_velocity", "target_displacement", "object_drop", "shelf_displacement", "time_out",
        "multiple", "window_end")
STAGES = ("no_touch", "touch_no_gate", "gate_no_cross", "cross_no_return", "cross_return")
DIRECTIONS = ("left", "right", "front", "rear", "corner")
STAGE_COLS = ("touch_seen", "gate_seen", "center_exited", "center_reentries")


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def stage(touched, gated, crossed, returned):
    for value, label in zip((returned, crossed, gated, touched), reversed(STAGES)):
        if value:
            return label
    return STAGES[0]


def most_common(counts, names):
    n = max(counts[k] for k in names)
    winners = [k for k in names if counts[k] == n]
    return "none" if n == 0 else winners[0] if len(winners) == 1 else "tie"


def classify_ends(mask):
    codes = np.full(len(mask), ENDS.index("window_end"), int)
    for i, label in enumerate(TERMS):
        codes[mask[:, i]] = ENDS.index(label)
    codes[mask.sum(axis=1) > 1] = ENDS.index("multiple")
    return codes


def episode_stats(z, indices, keys, period, counts, phases, combos, best):
    """Split the evaluation window at every real termination, keeping the terminal frame."""
    assert tuple(z["term_names"]) == TERMS
    def get(name):
        return z[name][:, indices].swapaxes(0, 1).copy()
    done, flags = get("done"), get("term")
    assert np.array_equal(flags.any(axis=2), done)
    gate, pads = get("gate"), get("pads")
    area, initial = get("overlap"), z["initial_overlap"][indices]
    assert done.shape == (len(keys), STEPS) and (area > 0).all() and (initial > 0).all()
    xy = z["centers"][:, indices, 1, :2].swapaxes(0, 1)
    x, y = xy.transpose(2, 0, 1)
    xmin, xmax, ymin, ymax = z["region"][indices].T[:, :, None]
    sides = np.stack((y <= ymin, y >= ymax, x >= xmax, x <= xmin), axis=-1)
    outside = sides.any(axis=-1)
    back = np.zeros_like(done)
    back[:, 1:] = outside[:, :-1] & ~outside[:, 1:] & ~done[:, :-1]
    endmask = done.copy()
    endmask[:, -1] = True
    rows, stops = np.where(endmask)
    ends = rows * STEPS + stops
    starts = np.r_[0, ends[:-1]+1]
    reasons = flags[rows, stops]
    codes = classify_ends(reasons)
    overspeed = codes == ENDS.index("hand_velocity")
    # The artificial window boundary has no active termination flag.
    def ever(mask):
        return np.logical_or.reduceat(mask.ravel(), starts)
    touched, gated, crossed, returned = (ever(mask) for mask in (pads > 0, gate, outside, back))
    stages = np.select((returned, crossed, gated, touched), (4, 3, 2, 1), default=0)
    encoded = stages * len(ENDS) + codes
    grid = np.bincount(rows * len(STAGES)*len(ENDS) + encoded,
                       minlength=len(keys)*len(STAGES)*len(ENDS)).reshape(len(keys),len(STAGES),len(ENDS))
    phases += grid.sum(axis=0)
    combos.update(Counter((reasons @ (1 << np.arange(len(TERMS)))).tolist()))
    # For each episode, ask what happened immediately after its first center crossing.
    frames = np.arange(done.size)
    def first(mask):
        return np.minimum.reduceat(np.where(mask.ravel(), frames, done.size), starts)
    cross, ret = first(outside), first(back)
    assert np.array_equal(returned, ret < done.size)
    first_end = np.where(returned, ret, ends)
    inactive = np.r_[0, np.cumsum(~gate.ravel())]
    gate_held = inactive[first_end+1] == inactive[np.minimum(cross, ends)]
    quick = returned & (ret-cross <= round(0.2/DT))
    active_at_cross = crossed & gate.ravel()[np.minimum(cross, ends)]
    events = dict(touch=touched, gate=gated, crossed=crossed, returned=returned,
                  rapid=quick, rapid_gate=quick & gate_held, first_cross_gate=active_at_cross,
                  return_before_end=returned & (ret < ends), return_with_end=returned & (ret == ends) & done[rows, stops],
                  overspeed_touched=overspeed & touched, overspeed_gated=overspeed & gated)
    amounts = {label:np.bincount(rows[mask], minlength=len(keys)) for label,mask in events.items()}
    totals = np.add.reduceat(reasons.astype(int), np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]), axis=0)
    # Select the smallest overlap per window, then compare the normalized gains.
    best_frame = area.argmin(axis=1)
    best_pct = np.maximum(0., 100*(1.-area.min(axis=1).astype(float)/initial.astype(float)))
    episode = np.searchsorted(ends, np.arange(len(keys))*STEPS+best_frame)
    for j,k in enumerate(keys):
        c = counts[k]
        for name, value in amounts.items():
            c[name+"_attempts"] += int(value[j])
        for name, value in zip(TERMS, totals[j]):
            c[name+"_flags"] += int(value)
        for name, value in zip(ENDS, grid[j].sum(axis=0)):
            c[name] += int(value)
        for name, value in zip(STAGES, grid[j].sum(axis=1)):
            c[name] += int(value)
        if k in best and best[k]["peak_pct"] >= best_pct[j]:
            continue
        a = episode[j]
        f, end = int(best_frame[j]), int(stops[a])
        term = ENDS[codes[a]]
        reentry = np.flatnonzero(~outside[j,f:end+1])
        outcome = "inside_at_peak"
        direction, delay, continuous = "", "", ""
        if outside[j,f]:
            d = np.flatnonzero(sides[j,f])
            direction = DIRECTIONS[d[0]] if len(d) == 1 else "corner"
            if len(reentry):
                delay = int(reentry[0])
                continuous = int(gate[j,f:f+delay+1].all())
                outcome = "returned" if f+delay < end or not done[j,end] else "returned_on_termination"
            else:
                outcome = term
        best[k] = dict(peak_pct=best_pct[j], peak_round=period, peak_step=f+1,
                       peak_gate=int(gate[j,f]), peak_pads=int(pads[j,f]), peak_side=direction,
                       peak_outcome=outcome, peak_return_steps=delay, peak_return_gate_held=continuous,
                       peak_episode_end=term, peak_to_end_steps=end-f)

def summaries(out, detail, all_rows):
    """Summaries with different units of analysis. Never pool layouts with attempts."""
    attempts = sum(r["attempts"] for r in detail)
    ends = []
    for name in ENDS:
        n = sum(r[name] for r in detail)
        ends.append(dict(end=name, attempts=n, pct_attempts=100*n/attempts,
                         mean_scene_pct=100*np.mean([r[name]/r["attempts"] for r in detail]),
                         flag_count_including_joint=sum(r[name+"_flags"] for r in detail) if name in TERMS else ""))
    write_csv(out/"attempt_ends.csv", ends)

    groups = {"all": detail, "ge90": [r for r in detail if r["peak_pct"]>=90],
              "ge99": [r for r in detail if r["peak_pct"]>=99]}
    outcomes = []
    for name, cohort in groups.items():
        for key, count in Counter(r["peak_outcome"] for r in cohort).most_common():
            subset = [r for r in cohort if r["peak_outcome"]==key]
            rapid = [r for r in subset if r["peak_return_steps"]!="" and r["peak_return_steps"]*DT<=0.2]
            outcomes.append(dict(group=name, scenes=len(cohort), next_event=key, count=count,
                                 pct=100*count/len(cohort), returned_within_200ms=len(rapid),
                                 rapid_gate_held=sum(r["peak_return_gate_held"] for r in rapid)))
    write_csv(out/"after_best.csv", outcomes)
    layout = defaultdict(list)
    for r in all_rows.values():
        for difficulty in ("all",r["difficulty"]):
            for blocker in ("all",r["blocker"]):
                layout[difficulty,blocker,r["near_side"]].append(r)
    rows = []
    for (difficulty,blocker,side), cohort in sorted(layout.items()):
        failed = [r for r in cohort if r["success"]=="0"]
        rows.append(dict(difficulty=difficulty, blocker=blocker, near_side=side,
                         total=len(cohort), failed=len(failed), failure_pct=100*len(failed)/len(cohort),
                         never_crossed=sum(r["center_exited"]=="0" for r in failed),
                         never_gated=sum(r["gate_seen"]=="0" for r in failed),
                         target_displacement_flags=sum(int(r["target_displacement_events"]) for r in failed)))
    write_csv(out/"layout.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args=parser.parse_args()
    root = args.results
    source = list(read(root/"per_scene.csv"))
    all_rows = {r["scene_id"]: r for r in source}
    assert len(all_rows)==len(source)==3240 and all(r["success"] in ("0","1") for r in all_rows.values())
    failures = {k:r for k,r in all_rows.items() if r["success"]=="0"}
    rounds, = {int(r["rounds_observed"]) for r in failures.values()}
    counts = defaultdict(Counter)
    phases = np.zeros((len(STAGES),len(ENDS)),dtype=np.int64)
    combos, best = Counter(), {}
    for period in range(1, rounds+1):
        seen = set()
        for path in sorted((args.raw / f"round{period}").glob("batch_*.npz")):
            with np.load(path, allow_pickle=False) as z:
                ids = z["scene_id"].astype(str)
                idx = [i for i,k in enumerate(ids) if k in failures]
                if not idx:
                    continue
                keys = ids[idx].tolist()
                assert not (seen & set(keys)) and len(keys)==len(set(keys))
                seen.update(keys)
                episode_stats(z, idx, keys, period, counts, phases, combos, best)
        assert seen == failures.keys()
        if period % 25 == 0:
            print("Checked", period, "rounds", flush=True)
    controls = defaultdict(Counter)
    for r in read(root/"per_round_scene.csv"):
        k = r["scene_id"]
        outcome = r["first_cross_outcome"]
        rapid = outcome=="returned" and float(r["first_return_delay_s"]) <= 0.2
        if r["round"]=="1" and r["success"]=="0":
            category = ("return_within_200ms" if rapid else "return_later") if outcome=="returned" else outcome or "no_cross"
            controls[category]["initial_failures"] += 1
            controls[category]["eventual_exits"] += int(all_rows[k]["success"])
        if k not in failures:
            continue
        c=counts[k]
        c["cross_windows"] += int(r["center_exited"])
        c["return_windows"] += int(outcome=="returned")
        c["rapid_windows"] += int(rapid)
        c["rapid_gate_windows"] += int(rapid and r["first_return_gate_continuous"]=="1")
        c["terminated_outside_windows"] += int(outcome=="termination")
        c["censored_outside_windows"] += int(outcome=="window_end")
    detail=[]
    for k,r in failures.items():
        c=counts[k]
        attempts=sum(c[x] for x in ENDS)
        assert attempts==int(r["resets_before_cutoff"])+1
        assert (c["cross_windows"]==c["return_windows"]+c["terminated_outside_windows"]+c["censored_outside_windows"])
        assert all(c[name+"_flags"]==int(r[name+"_events"]) for name in TERMS if name!="time_out")
        assert np.isclose(best[k]["peak_pct"],float(r["best_clearance_pct"]),atol=1e-9,rtol=0)
        assert all(bool(c[x])==bool(int(r[y])) for x,y in zip(
            ("touch_attempts", "gate_attempts","crossed_attempts","returned_attempts"), STAGE_COLS))
        fields=("scene_id","difficulty","blocker","near_side","available_exits","object_count",
                *STAGE_COLS,"first_cross_outcome","native_success_seen","min_overlap_mm2")
        detail.append(dict(**{x:r[x] for x in fields},stage=stage(*(int(r[x]) for x in STAGE_COLS)),
                          attempts=attempts,dominant_failure_flag=most_common(c, [t+"_flags" for t in TERMS if t!="time_out"]),
                          **c,**best[k]))
    assert phases.sum()==sum(combos.values())==sum(r["attempts"] for r in detail)
    out = root/"failures"
    out.mkdir(exist_ok=True)
    write_csv(out/"per_scene.csv",detail)
    summaries(out, detail, all_rows)
    write_csv(out/"stages_by_end.csv",[
        dict(stage=s,attempts=int(row.sum()),**dict(zip(ENDS,row))) for s,row in zip(STAGES,phases)])
    write_csv(out/"end_flags.csv",[
        dict(flags="|".join(t for i,t in enumerate(TERMS) if code & (1<<i)) or "window_end",count=n)
        for code,n in combos.most_common()])
    write_csv(out/"first_window.csv",[
        dict(first_cross_outcome=key,**c,conversion_pct=100*c["eventual_exits"]/c["initial_failures"])
        for key,c in sorted(controls.items())])
    print("Scenes",len(detail),"attempts",phases.sum(),"windows",len(detail)*rounds)
    for field in ("stage","dominant_failure_flag","peak_outcome","peak_side"):
        print(field,Counter(r[field] for r in detail))


if __name__=="__main__":
    main()
