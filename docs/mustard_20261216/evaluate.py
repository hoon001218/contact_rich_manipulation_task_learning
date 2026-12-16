"""Summarize the paired headless probes from the repository root."""
from pathlib import Path
from collections import Counter
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RAW = Path("outputs/mustard_1216")


def read(path):
    with path.open() as h:
        return list(csv.DictReader(h))


def save(name, records):
    if records:
        with (HERE / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def check_scene(path):
    with np.load(RAW/"shelf32.initial.npz") as ref, np.load(path) as actual:
        for key in ("slots", "roles", "seeds"):
            np.testing.assert_array_equal(actual[key], ref[key])
        for key in ("access", "poses"):
            np.testing.assert_allclose(actual[key], ref[key], atol=1e-6, rtol=0)


def shelf():
    stats, slots = [], []
    for f in sorted(RAW.glob("shelf*.settle.csv")):
        name = f.name.split(".")[0]
        logs = list(map(json.loads, (RAW/(name+".jsonl")).read_text().splitlines()))
        summary = next((r for r in logs if r["test"]=="mustard_settle"),None)
        if summary is None:
            continue
        check_scene(RAW/(name+".initial.npz"))
        meta = next(r for r in logs if r["test"]=="config")
        objects = read(RAW/(name+".active.csv"))
        bottles = read(f)
        assert len(objects)==summary["all_active"] and len(bottles)==summary["bottles"]
        dips = [r for r in objects if r["below_1_m"]=="True"]
        assert len(dips)==summary["all_below_1_m"]
        def vals(key):
            return np.array([float(r[key]) for r in bottles])
        assert np.allclose(vals("initial_mesh_gap_mm"), 2.7080402, rtol=0, atol=.001)
        summary = dict(summary)
        causes = summary.pop("first_causes")
        stats.append(dict(run=name, local_floor=meta["local_floor"], bits=meta.get("env_bits",""),
                          first_ticks=" ".join(sorted({r["first_termination_tick"] for r in dips})),
                          below_1_m_s=" ".join(sorted({r["first_below_1_s"] for r in dips})),
                          median_end_z_m=np.median([float(r["final_z_m"]) for r in dips]) if dips else None,
                          **summary, **causes, initial_mesh_gap_mm=np.median(vals("initial_mesh_gap_mm")),
                          p95_tilt_deg=np.percentile(vals("peak_tilt_deg"),95),
                          p95_xy_mm=np.percentile(vals("peak_xy_mm"),95),
                          median_final_dz_mm=np.median(vals("final_dz_mm")),
                          below_target=sum(r["role"]=="target" for r in dips),
                          below_blocker=sum(r["role"]=="blocker" for r in dips)))
        for cond in (True,False):
            subset=[r for r in objects if (int(r["env"])%16==0)==cond]
            count=Counter((r["asset"],int(r["slot"])) for r in subset)
            lost=Counter((r["asset"],int(r["slot"])) for r in subset if r["below_1_m"]=="True")
            slots.extend(dict(run=name, id_multiple_of_16=cond, slot=k[1], asset=k[0],
                              active=count[k], below_1_m=lost[k]) for k in sorted(count))
        print(name, len(dips), causes, "max tilt", summary["peak_tilt_deg"])
    save("shelf.csv",stats)
    save("slots.csv",slots)


def contact():
    trials, stats, examples = [], [], []
    with np.load(RAW/"grasp32/trace.npz") as src:
        ref = {k:src[k] for k in ("env_origins","object_initial","plate","dt")}
    for path in sorted(RAW.glob("grasp*/trace.npz")):
        with np.load(path) as src:
            data = dict(src)
        run = path.parent.name
        for k in ("env_origins","object_initial","plate","dt"):
            np.testing.assert_allclose(ref[k], data[k], atol=1.e-6, rtol=0)
        dt = float(data["dt"])
        for info in read(path.parent/"trials.csv"):
            i = int(info["row"])
            grasp = info["mode"]=="grasp"
            end = round((10.3 if grasp else 5.6)/dt)
            d = data["trace"][:end,i]
            pose = data["poses"][:end,i].astype(float)
            tilt = np.degrees(np.arccos(np.clip(
                Rotation.from_quat(pose[:,[4,5,6,3]]).apply([0.,-1.,0.])[:,2], -1, 1)))
            # Do not count a rotation during free fall as tipping on the plate.
            outside = (np.abs(pose[:,:2]-data['plate'][i,:2]).max(axis=1) > .200) | (d[:,5] < -100.)
            cut = int(np.argmax(outside)) if outside.any() else end
            assert cut > 0
            if i in (13, 19):
                examples.extend(dict(run=run, row=i, time_s=round((j+1)*dt, 5), tilt_deg=tilt[j])
                                for j in range(1, cut, 2))
            def first(mask):
                return round((int(np.argmax(mask))+1)*dt,5) if mask.any() else None
            contact_mask = d[:cut,0] > .01
            t = first(tilt[:cut] >= 80.)
            hold = d[round(6/dt):min(cut,round(8/dt)),2]
            trials.append(dict(run=run, **info, contact_s=first(contact_mask), tip_s=t,
                               tip=int(t is not None), exit_s=first(outside), exit=int(outside.any()),
                               tip_or_exit=int(t is not None or outside.any()),
                               max_tilt_deg=tilt[:cut].max(), peak_hand_depth_mm=d[:cut,1].max(),
                               hold_pads=hold.mean() if len(hold) else None,
                               early_tilt_deg=tilt[:min(cut,round(.5/dt))].max()))
    base = {r["row"]:r for r in trials if r["run"]=="grasp32"}
    for r in trials:
        b=base[r["row"]]
        assert all(b[k]==r[k] for k in ["mode","along_mm","yaw_deg","mass_kg","offset_mm"])
        for k in ("tip","exit","tip_or_exit"):
            r["new_"+k]=int(r[k] and not b[k])
            r["avoided_"+k]=int(b[k] and not r[k])
        r["tip_after_good_ref"]=int(r["tip"] and not b["tip_or_exit"])
        r["tip_after_below_30"]=int(r["tip"] and not b["exit"] and b["max_tilt_deg"] < 30.)
    for name in sorted({r["run"] for r in trials}):
        for mode in ("grasp","push"):
            rows=[r for r in trials if r["run"]==name and r["mode"]==mode]
            assert len(rows)==42
            h=rows[0]["hulls"]
            sums={k:sum(r[k] for r in rows) for k in (
                "tip","exit","tip_or_exit","new_tip","avoided_tip","new_exit","avoided_exit",
                "new_tip_or_exit","avoided_tip_or_exit")}
            stats.append(dict(run=name, hulls=h, mode=mode, cases=len(rows),
                              contacts=sum(r["contact_s"] is not None for r in rows), **sums,
                              tip_after_good_ref=sum(r["tip_after_good_ref"] for r in rows),
                              tip_after_below_30=sum(r["tip_after_below_30"] for r in rows),
                              max_early_tilt_deg=max(r["early_tilt_deg"] for r in rows),
                              peak_depth_mm=max(r["peak_hand_depth_mm"] for r in rows),
                              median_depth_mm=np.median([r["peak_hand_depth_mm"] for r in rows])))
            print(name,mode,sums)
    save("contact_trials.csv",trials)
    save("contact.csv",stats)
    save("examples.csv",examples)
    if "grasp32repeat" in {r["run"] for r in trials}:
        repeat = {r["row"]:r for r in trials if r["run"]=="grasp32repeat"}
        stable = {i for i,b in base.items() if not (b["tip_or_exit"] or repeat[i]["tip_or_exit"])}
        paired = []
        for name in sorted({r["run"] for r in trials}):
            rows = [r for r in trials if r["run"]==name and r["row"] in stable]
            new = [r for r in rows if r["tip"]]
            paired.append(dict(run=name, stable_refs=len(stable), tip=len(new),
                               grasp=sum(r["mode"]=="grasp" for r in new),
                               push=sum(r["mode"]=="push" for r in new),
                               exit_only=sum(r["exit"] and not r["tip"] for r in rows),
                               tip_rows=" ".join(r["row"] for r in new)))
        save("paired.csv", paired)


def speeds():
    stats, detailed = [], []
    for f in sorted(RAW.glob("*.jsonl")):
        logs=list(map(json.loads,f.read_text().splitlines()))
        timing=[r for r in logs if r["test"] in ("profile","run")]
        if not timing or logs[-1]["test"]!="pulse":
            continue
        check_scene(f.with_suffix(".initial.npz"))
        meta=next(r for r in logs if r["test"]=="config")
        mask=next(r for r in logs if r["test"]=="masks_after_resets")
        offset=next(r for r in logs if r["test"]=="offset")
        checks=[r for r in logs if r["test"]=="warmup"]
        stats_row=dict(run=f.stem, hulls=offset["shape_counts"][-1], local_floor=meta["local_floor"],
                       env_bits=meta.get("env_bits",""), warmup_resets=sum(r["total_resets"] for r in checks),
                       measured_resets=sum(r["total_resets"] for r in timing if r["test"]=="run"),
                       expected_resets=sum(r["forced"]*r["steps"] for r in timing if r["test"]=="run"),
                       device_mib=mask["used_mib"])
        stats_row["matched_for_speed"] = (
            meta["local_floor"] and meta.get("env_bits") == 8 and stats_row["warmup_resets"] == 0
            and all(r["active_below_m"] == 0 for r in checks + timing)
            and all(r["total_resets"] == r["forced"] * r["steps"] for r in timing if r["test"]=="run")
        )
        for item in timing:
            detailed.append(dict(run=f.stem,**item))
        for k,forced,field in [("control_ms",0,"control_ms"), ("reset_ms",13,"control_ms"),
                               ("phys_ms",None,"physics_ms"),("pairs",None,"nb_discrete_contact_pairs_total")]:
            vals=[r[field] for r in timing if r.get("forced")==forced]
            assert len(vals)==6
            stats_row[k],stats_row[k+"_sd"]=np.mean(vals),np.std(vals,ddof=1)
        stats.append(stats_row)
    if detailed:
        keys=list(dict.fromkeys(k for r in detailed for k in r))
        save("blocks.csv",[{k:r.get(k) for k in keys} for r in detailed])
    save("speed.csv",stats)


if __name__=="__main__":
    shelf()
    contact()
    speeds()
