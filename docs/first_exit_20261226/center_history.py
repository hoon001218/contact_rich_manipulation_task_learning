"""Compare later full exits using only center history known at the earlier cutoff."""
import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path

from summarize import write_csv


def scenes(folder):
    with (folder / "per_scene.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["scene_id"]: r for r in rows}
    if len(by_id) != len(rows) or len(rows) != 3240 or any(r["success"] not in {"0","1"} for r in rows):
        raise ValueError("Expected 3240 unique, fully evaluated scenes")
    return by_id


def compare(baseline, final):
    before, after = scenes(baseline), scenes(final)
    failed = {k for k, r in before.items() if r["success"] == "0"}
    if before.keys() != after.keys() or any(before[k] != after[k] for k in before.keys() - failed):
        raise ValueError("Earlier successes or scene IDs changed")
    start = max(int(r["rounds_observed"]) for r in before.values())
    end = max(int(r["rounds_observed"]) for r in after.values())
    converted = {k for k in failed if after[k]["success"] == "1"}
    if end <= start or any(int(before[k]["rounds_observed"]) != start for k in failed):
        raise ValueError("Inconsistent retry window")
    if any(not start < int(after[k]["hit_round"]) <= end for k in converted):
        raise ValueError("Invalid first exit time")
    if any(int(after[k]["rounds_observed"]) != end for k in failed - converted):
        raise ValueError("Missing retries")
    crossed = {k for k in failed if before[k]["center_exited"] == "1"}
    returned = {k for k in crossed if int(before[k]["center_reentries"]) > 0}
    groups = [("all", failed), ("center_out", crossed), ("center_never_out", failed - crossed),
              ("out_and_returned", returned), ("out_no_return", crossed - returned)]
    for low, high in ((0, 90), (90, 99), (99, 100), (90, 100)):
        group = {k for k in crossed if low <= float(before[k]["best_clearance_pct"]) < high}
        groups.append((f"out_ge{low}_lt{high}", group))
    results = []
    for name, ids in groups:
        hits = ids & converted
        counts = {f"exited_{i}_{min(i+4, end)}": sum(i <= int(after[k]["hit_round"]) < i+5 for k in hits)
                  for i in range(start+1, end+1, 5)}
        results.append(dict(group=name, baseline_round=start, final_round=end, eligible=len(ids), **counts,
                            converted=len(hits), conversion_pct=100*len(hits)/len(ids) if ids else None,
                            remaining=len(ids)-len(hits), hard=sum(before[k]["difficulty"] == "hard" for k in ids),
                            native_at_exit=sum(int(after[k]["native_success_at_exit"]) for k in hits)))
    write_csv(final / "center_history.csv", results)

    # Conditional on the number of exits per stratum, allocation to the two
    # history groups under exchangeability is hypergeometric. At the extreme
    # of zero successes in the never-out group, the one-sided tail is exact.
    strata = defaultdict(set)
    for k in failed:
        strata[before[k]["difficulty"], before[k]["blocker"]].add(k)
    rows = []
    p = 1.0
    for (difficulty, blocker), ids in sorted(strata.items()):
        n = len(ids & crossed)
        hits = ids & converted
        probability = comb(n, len(hits)) / comb(len(ids), len(hits))
        p *= probability
        rows.append(dict(difficulty=difficulty, blocker=blocker, center_out=n, never_out=len(ids)-n,
                         converted_out=len(hits & crossed), converted_never=len(hits - crossed),
                         null_probability_all_converted_in_out=probability))
    write_csv(final / "center_by_difficulty_blocker.csv", rows)
    if converted and not converted - crossed:
        print(f"One-sided conditional probability of no conversions in the never-out group: {p:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--final", required=True, type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.final)
