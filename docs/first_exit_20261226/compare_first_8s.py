"""Compare the first 400 control steps of both Base policies on the same layouts."""
import csv
import json
from pathlib import Path

import numpy as np

from summarize import GROUPS, write_csv

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "outputs"
OUT = HERE / "results_8700"
REF = HERE / "results"


def first_window(folder):
    with (folder / "per_round_scene.csv").open(newline="", encoding="utf-8") as f:
        records = [r for r in csv.DictReader(f) if r["round"] == "1"]
    by_id = {r["scene_id"]: r for r in records}
    assert len(by_id) == len(records) == 3240
    return by_id


def check_pair():
    raw_a = RAW / "first_exit_20261226"
    raw_b = RAW / "first_exit_8700_20261226"
    a, b = [json.loads((d / "run.json").read_text()) for d in (raw_a, raw_b)]
    for key in ("layouts_sha256", "num_envs", "seed", "steps", "dt"):
        assert a[key] == b[key], key
    assert a["steps"] == 400 and a["dt"] == .02
    assert a["checkpoint"].endswith("model_17600.pt") and b["checkpoint"].endswith("model_8700.pt")
    assert "hand_velocity" in a["terms"] and "hand_velocity" not in b["terms"]
    assert not any(raw_b.glob("round[2-9]*/batch_*.npz"))
    errors = {}
    for path in sorted((raw_b / "round1").glob("batch_*.npz")):
        with np.load(raw_a / "round1" / path.name) as old, np.load(path) as new:
            for label in ("scene_id", "active", "ids"):
                np.testing.assert_array_equal(old[label], new[label])
            for label in ("region", "camera", "initial", "joints"):
                diff = np.abs(old[label] - new[label])
                if label == "initial":
                    diff = np.where(old["active"][..., None], diff, 0)
                errors[label] = max(float(diff.max()), errors.get(label, 0))
    print("Max first-frame difference", errors)
    return errors


def main():
    errors = check_pair()
    base, trial = first_window(REF), first_window(OUT)
    assert base.keys() == trial.keys()
    rows = []
    for key, r in trial.items():
        a = base[key]
        assert all(r[k] == a[k] for k in (*GROUPS, "target"))
        row = {k: r[k] for k in ("scene_id", *GROUPS, "target")}
        for label, item in (("8700", r), ("17600", a)):
            for m in ("success", "center_exited", "exit_side", "first_exit_s", "first_cross_outcome",
                      "center_reentries", "gate_at_exit", "native_success_at_exit", "height_at_exit_mm",
                      "neighbors_ge50mm", "neighbor_mean_net_mm", "target_net_mm", "resets_before_cutoff"):
                row[f"{m}_{label}"] = item[m]
        rows.append(row)
    write_csv(OUT / "paired_scenes.csv", rows)
    stats = []
    for group in ("overall", *GROUPS):
        for value in sorted({r.get(group, "all") for r in rows}):
            sub = [r for r in rows if r.get(group,"all") == value]
            n = len(sub)
            a = sum(int(r["success_8700"]) for r in sub)
            b = sum(int(r["success_17600"]) for r in sub)
            both = sum(r["success_8700"] == r["success_17600"] == "1" for r in sub)
            stats.append(dict(group=group, value=value, n=n, exits_8700=a, exits_17600=b,
                              pct_8700=100*a/n, pct_17600=100*b/n, difference_pp=100*(a-b)/n,
                              both=both, only_8700=a-both, only_17600=b-both, neither=n-a-b+both))
    write_csv(OUT / "paired_summary.csv", stats)
    print(stats[0])
    (OUT / "initial_differences.json").write_text(json.dumps(errors, indent=2)+"\n")
    for label, data in (("8700", trial), ("17600", base)):
        ok = [r for r in data.values() if r["success"] == "1"]
        reached = [r for r in data.values() if r["center_exited"] == "1"]
        print(label, "center outcomes", {key: sum(r["first_cross_outcome"] == key for r in reached)
                    for key in ("returned","full_exit","termination","window_end")})
        print("Success", len(ok), "gate", sum(int(r["gate_at_exit"]) for r in ok),
              "native", sum(int(r["native_success_at_exit"]) for r in ok),
              "lifted > 10mm", sum(float(r["height_at_exit_mm"])>10 for r in ok),
              "neighbor displacement >= 50mm", sum(int(r["neighbors_ge50mm"])>0 for r in ok))
        for key in ("first_exit_s", "height_at_exit_mm", "neighbor_mean_net_mm", "target_net_mm"):
            print(label, key, "median", np.median([float(r[key]) for r in ok]))


if __name__=="__main__":
    main()
