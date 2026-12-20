"""Compare redistribution of relocation rewards for fixed model_88700 trajectories.

The uniform increase matches the *total* resulting from the retained-pad
bonus within each sample set. This does not estimate a trained policy.
"""
import csv
from pathlib import Path
from statistics import fmean
ROOT = Path(__file__).resolve().parent

def read(file):
    with file.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))

def key(row):
    return row["recording"], row["scene"]

def main():
    source = read(ROOT.parent / "training_comparison_20261216/multi_contact_scenes.csv")
    early = {key(s): s for s in read(ROOT.parent / "training_comparison_20261216/progress_scale_first200.csv")}
    outcome = {key(s): s for s in read(ROOT.parent / "training_comparison_20261218/grasp_avoidance.csv")}
    result = []
    for scope in ("first200", "to_arrival"):
        cases = []
        for row in source:
            if row["scope"] != scope:
                continue
            ratio = float((early[key(row)] if scope == "first200" else row)["initial_ratio"])
            if not 0.9 <= ratio <= 1.1:
                continue
            # Dec 16 already multiplied the progress increment by the bonus factor.
            # Both relocation columns there are scaled to 75. Use 30 for both here.
            c, r = float(row["clearance"]), float(row["relocation"])*30/75
            bonus = float(row["same20_relocation"])*30/75
            case = dict(c=c, r=r, bonus=bonus, hold=float(row["hold"]), recording=row["recording"])
            if scope == "first200":
                assert abs(float(early[key(row)]["R"]) - float(row["relocation"])) < 1.e-5
                o = outcome[key(row)]
                case.update(arrived=int(o["arrival_same_attempt"]), group=o["group"])
            else:
                case.update(nearer=float(row["distance_change_mm"]) < 0, side=row["reserved_side"],
                            exit=row["exit_side"])
            cases.append(case)
        assert len(cases) == {"first200": 180, "to_arrival": 202}[scope]
        # Omit each recording in turn to check sensitivity to any one scene batch.
        for limit in ["all", *sorted({x["recording"] for x in cases})]:
            rows = [x for x in cases if x["recording"] != limit]
            base = sum(x["r"] for x in rows)
            added = sum(x["bonus"] for x in rows)
            scale = added / base
            groups = {"all": rows}
            if scope == "first200":
                groups.update({g: [x for x in rows if x["group"] == g]
                               for g in ("one_two", "multi_opposed", "other")})
                groups.update({f"arrived_{v}": [x for x in rows if x["arrived"] == v] for v in (0, 1)})
                groups.update({f"multi_opposed_arrived_{v}": [x for x in rows if
                               x["group"] == "multi_opposed" and x["arrived"] == v] for v in (0, 1)})
            else:
                groups.update({f"nearer_{v}": [x for x in rows if x["nearer"] == v] for v in (True,False)})
                groups["right_only_exit_left"] = [x for x in rows if x["side"]=="right" and x["exit"]=="left"]
                groups["left_only_exit_left"] = [x for x in rows if x["side"]=="left" and x["exit"]=="left"]
            for name, part in groups.items():
                if not part:
                    continue
                total = sum(x["r"] for x in part)
                extra = sum(x["bonus"] for x in part)
                old_p = sum(x["c"] + x["r"] for x in part)
                result.append(dict(scope=scope, omitted_recording=limit if limit != "all" else "", group=name, n=len(part),
                    positive_r=sum(x["r"]>0 for x in part), bonus_paid=sum(x["bonus"]>0 for x in part),
                    matched_weight=30*(1+scale), uniform_share_pct=100*total/base,
                    retained_share_pct=100*extra/added, uniform_extra=scale*total, retained_extra=extra,
                    uniform_gain_vs_progress_pct=100*scale*total/old_p if old_p else None,
                    retained_gain_vs_progress_pct=100*extra/old_p if old_p else None,
                    total_variation_within_sample_pct=50*sum(abs(x["bonus"]/added-x["r"]/base) for x in part),
                    mean_hold=fmean(x["hold"] for x in part)))
    with (ROOT / "relocation_bonus.csv").open("w",encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
if __name__ == "__main__":
    main()
