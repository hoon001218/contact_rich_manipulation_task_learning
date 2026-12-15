"""Join native reset timing trials to the separately rendered top views."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median

import numpy as np
from PIL import Image

# Every measured interval occurs in one group. layout, vision and mdp are
# exclusive remainders, since the probe accounts for nested calls separately.
GROUPS = {
    "placement": "routes background layout",
    "perception": "rays obb vision",
    "spaces": "free_space space_cpu",
    "robot": "anchor_ik random_ik fk",
    "simulation": "commit friction write forward",
    "task": "mdp validation geometry snapshot state overlap",
    "other": "packing relocation scene_other obs managers",
}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(plain, timed):
    values = [float(x["total_ms"]) for x in plain]
    costs = {k: mean(float(x[k]) for x in timed) for k in timed[0] if k.endswith("_ms")}
    groups = {key+"_ms": sum(costs[k+"_ms"] for k in fields.split()) for key, fields in GROUPS.items()}
    assert math.isclose(sum(groups.values()), costs["total_ms"], abs_tol=1e-5)
    return dict(reset_median_ms=median(values), reset_mean_ms=mean(values), min_ms=min(values),
                max_ms=max(values), reset_trials=len(values), profile_trials=len(timed),
                profile_mean_ms=costs.pop("total_ms"), **groups, **costs)


def make_sheet(directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = 5
    nrows = math.ceil(len(rows)/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 2.3*nrows+.65), squeeze=False)
    fig.subplots_adjust(left=.015, right=.985, bottom=.01, top=1-.82/fig.get_figheight(),
                        hspace=.29, wspace=.045)
    fig.text(.016, 1-.42/fig.get_figheight(), "Shelf layouts", fontsize=21, weight="bold", color="#173453")
    fig.text(.984, 1-.42/fig.get_figheight(), "Scene   /   Difficulty   /   Objects   /   Median reset time",
             ha="right", fontsize=12, color="#3b5369")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        img = Image.open(directory / row["image"])
        ax.imshow(img)
        ax.text(0, 1.045, f"{row['scene']:02}   {row['difficulty'].title()}   ·   {row['objects']} objects",
                transform=ax.transAxes, weight="bold", fontsize=11, color="#173453")
        ax.text(1, 1.045, f"{row['reset_median_ms']:.2f} ms", transform=ax.transAxes, ha="right",
                fontsize=11, color="#097566", weight="bold")
    fig.savefig(directory/"overview.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--render", type=Path)
    parser.add_argument("--extra-baseline", type=Path)
    args = parser.parse_args()
    src, out, render = args.measurements, args.output, args.render or args.measurements
    (out/"top").mkdir(parents=True, exist_ok=True)
    runs = ([args.extra_baseline] if args.extra_baseline else []) + [src]
    raw = []
    truth = json.loads((src/"timing.json").read_text())
    measured = json.loads((src/"timing_config.json").read_text())
    for number, run in enumerate(runs, 1):
        assert json.loads((run/"timing.json").read_text()) == truth
        config = json.loads((run/"timing_config.json").read_text())
        assert all(config[k] == measured[k] for k in ("envs","seed","count","iteration","workers","device"))
        raw.extend(dict(run=number, **r) for r in read(run/"raw.csv"))
        shutil.copyfile(run/"timing_config.json", out/f"timing_config_{number}.json")
    save(out/"trials.csv", raw)
    timed = read(src/"stages.csv")
    for r in timed:
        assert all(float(r[k]) >= 0 for k in r if k.endswith("_ms"))
        if r["mode"] == "batch":
            # CPU subphases run in separate workers. Their sum is measured
            # on the parent, so do not present either child time as zero.
            assert r["routes_ms"] == r["background_ms"] == "0.0"
    save(out/"profile_trials.csv", timed)
    layouts = read(src/"layouts.csv")
    captures = json.loads((render/"render.json").read_text())
    assert len(captures) == len(truth) == len(layouts) == measured["count"]
    for source, name in ((src, "timing.json"), (render, "render.json"), (render, "render_config.json")):
        shutil.copyfile(source/name, out/name)

    rows = []
    for desc, exact, captured in zip(layouts, truth, captures):
        assert all(exact[k] == captured[k] for k in ("scene","env","seed","ids","role_ids","target","blocker"))
        assert int(desc["scene"]) == exact["scene"] and int(desc["objects"]) == len(exact["ids"])
        diff = np.subtract(captured["poses"], exact["poses"])
        miss = np.linalg.norm(diff[:, :3], axis=1).max()*1000
        assert miss < .01 and np.allclose(diff[:, 3:], 0, atol=2e-6)
        image = f"top/scene_{exact['scene']:02}.png"
        with Image.open(render/image) as picture:
            assert picture.size == (1440,720)
            picture.verify()
        shutil.copyfile(render/image, out/image)
        costs = summarize(*[[r for r in records if r["scene"] == desc["scene"]] for records in (raw, timed)])
        rows.append(dict(scene=exact["scene"], env=exact["env"], seed=exact["seed"],
                         target=exact["target"], blocker=exact["blocker"], image=image,
                         **{k:v for k,v in desc.items() if k!="scene"}, **costs,
                         render_position_max_error_mm=miss))
    save(out/"scenes.csv", rows)
    summary = []
    for mode in ("single", "batch", "serial_batch"):
        costs = summarize(*[[r for r in records if r["mode"] == mode] for records in (raw, timed)])
        if mode == "batch":
            costs["routes_ms"] = costs["background_ms"] = ""
        summary.append(dict(mode=mode, **costs))
    save(out/"summary.csv", summary)
    make_sheet(out, rows)


if __name__ == "__main__":
    main()
