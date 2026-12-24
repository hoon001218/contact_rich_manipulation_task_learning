"""Plot measured shelf layouts from the test split, using the scene manifest alone."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


LEVELS = ("easy", "medium", "hard")
COLORS = ("#147D75", "#436599", "#D0692C")
INK, GRAY, GRID = "#162D42", "#4B6376", "#DEE6EA"
ASSETS = {
    "bottle_1": "Bottle",
    "cup_1": "Cup 1",
    "cup_2": "Cup 2",
    "mug_1": "Mug 1",
    "mug_2": "Mug 2",
    "can_1": "Can",
    "ycb_003_cracker_box": "Cracker Box",
    "ycb_004_sugar_box": "Sugar Box",
    "ycb_005_tomato_soup_can": "Tomato Soup Can",
    "ycb_006_mustard_bottle": "Mustard Bottle",
}


def canvas(title, subtitle):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.subplots_adjust(left=.085, right=.968, bottom=.085, top=.812, wspace=.34, hspace=.56)
    fig.text(.047, .944, title, fontsize=21, weight="bold", va="center")
    fig.text(.047, .892, subtitle, fontsize=11.2, color=GRAY, va="center")
    fig.legend(handles=[Patch(color=c, label=d.title()) for d, c in zip(LEVELS, COLORS)],
               ncol=3, loc="center right", bbox_to_anchor=(.977, .943), frameon=False,
               handlelength=1.15, handletextpad=.6, columnspacing=1.6, fontsize=11)
    return fig, axes.ravel()


def panel(ax, title, grid="y"):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=13)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=.8)


def save(fig, output, name):
    for fmt in ("pdf", "png"):
        fig.savefig(output / f"{name}.{fmt}", dpi=220, facecolor="white")
    plt.close(fig)


def matrix(ax, rows, fields, categories, labels, xlabel, ylabel, sides=False):
    counts = Counter((r[fields[0]], r[fields[1]], r["near_side"]) for r in rows)
    values = np.array([[[counts[y, x, side] for side in ("left", "right")]
                        for x in categories[1]] for y in categories[0]])
    totals = values.sum(axis=2)
    cmap = LinearSegmentedColormap.from_list("cells", ["#F3F6F8", "#A4C1D8", "#305684"])
    ax.imshow(totals, aspect="auto", cmap=cmap, vmin=0, vmax=totals.max())
    for i, j in np.ndindex(totals.shape):
        n = totals[i, j]
        color = "white" if n > .69 * totals.max() else INK
        ax.text(j, i - (.13 if sides and n else 0), f"{n:,}", ha="center", va="center",
                color=color, weight="bold", fontsize=14)
        if sides and n:
            left, right = values[i, j]
            ax.text(j, i + .18, f"L {left}   R {right}", ha="center", va="center",
                    color=color, fontsize=9)
    for v in (.5, 1.5):
        ax.axvline(v, color="white", lw=2)
        ax.axhline(v, color="white", lw=2)
    ax.set_xticks(range(3), labels[1])
    ax.set_yticks(range(3), labels[0])
    ax.set(xlabel=xlabel, ylabel=ylabel)


def allocation(rows, output):
    counts = Counter((int(r["object_count"]), r["difficulty"]) for r in rows)
    fig, (a, b, c, d) = canvas(
        "Scene allocation",
        f"Test set   /   {len(rows):,} scenes     ·     Object counts include the target and the blocker."
        "     ·     Left and right are viewed from the shelf front.",
    )
    panel(a, "(a)  Object count by difficulty")
    x = np.array(sorted({n for n, _ in counts}))
    bottom = np.zeros_like(x)
    for level, color in zip(LEVELS, COLORS):
        heights = np.array([counts[n, level] for n in x])
        a.bar(x, heights, bottom=bottom, width=.72, color=color, edgecolor="white", linewidth=.7)
        bottom += heights
    a.set_xticks(x)
    a.set(xlabel="Objects on shelf", ylabel="Scenes", ylim=(0, bottom.max() * 1.04))
    if len(set(counts.values())) == 1:
        a.set_yticks(np.arange(4) * next(iter(counts.values())))

    panel(b, "(b)  Object roles", "x")
    target = Counter(r["target"] for r in rows)
    blocker = Counter(r["blocker"] for r in rows)
    y = np.arange(len(ASSETS))
    b.barh(y, [blocker[k] for k in ASSETS], color="#A9C4DA", height=.65, label="Blocker")
    b.scatter([target[k] for k in ASSETS], y, color=INK, s=31, label="Target", zorder=3)
    b.set_yticks(y, list(ASSETS.values()), fontsize=9.8)
    b.tick_params(axis="y", pad=4)
    b.set(xlabel="Scenes", xlim=(0, max(*target.values(), *blocker.values()) * 1.05),
          ylim=(len(ASSETS)-.5, -.5))
    b.legend(loc="lower right", bbox_to_anchor=(1, 1.055), frameon=False, borderaxespad=0,
             ncol=2, handlelength=1.25, handletextpad=.55, columnspacing=1.15, borderpad=0)

    panel(c, "(c)  Available exits", None)
    matrix(c, rows, ("difficulty", "available_exits"), (LEVELS, ("left", "both", "right")),
           (("Easy", "Medium", "Hard"), ("Left only", "Both", "Right only")),
           "Exit in the initial layout", "Difficulty")
    panel(d, "(d)  Routes by nearer side (L / R)", None)
    modes = ("direct", "front", "blocked")
    labels = ("Direct", "Front detour", "Blocked")
    matrix(d, rows, ("near_status", "far_status"), (modes, modes), (labels, labels),
           "Route on the opposite side", "Route on the nearer side", sides=True)
    save(fig, output, "allocation")


def crowding(rows, output):
    fig, axes = canvas(
        "Initial shelf geometry",
        f"Test set   /   {len(rows):,} scenes     ·     Panels (a), (b) and (d) show medians and interquartile ranges.",
    )
    x = np.array(sorted({int(r["object_count"]) for r in rows}))
    for ax, (key, title, ylabel) in zip(axes, [
        ("shelf_occupancy_pct", "(a)  Shelf occupancy", "Shelf area occupied (%)"),
        ("nearest_neighbor_mm", "(b)  Nearest neighbor", "Gap to blocker (mm)"),
        ("access_overlap_pct", "(c)  Blocker fully inside the access region", "Share of scenes (%)"),
        ("guard_count", "(d)  Objects constraining the routes", "Route obstacles"),
    ]):
        panel(ax, title)
        for index, (level, color) in enumerate(zip(LEVELS, COLORS)):
            groups = [[float(r[key]) for r in rows if r["difficulty"] == level and int(r["object_count"]) == n]
                      for n in x]
            if key == "access_overlap_pct":
                mid = np.array([100 * np.mean(np.array(v) >= 99.9999) for v in groups])
                lo = hi = mid
            else:
                lo, mid, hi = np.array([np.percentile(v, [25, 50, 75]) for v in groups]).T
            ax.errorbar(x + .21 * (index - 1), mid, yerr=[mid - lo, hi - mid],
                        fmt=("o", "s", "^")[index], ms=5.4, markeredgecolor="white",
                        markeredgewidth=.55, ecolor=color, color=color, elinewidth=1.5)
        ax.set_xticks(x)
        ax.set(xlabel="Objects on shelf", ylabel=ylabel, xlim=(x.min()-.6, x.max()+.6))
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.04)
        if key == "guard_count":
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if key == "access_overlap_pct":
            ax.set_ylim(0, 100)
    save(fig, output, "crowding")


def orientation(rows, output):
    fig, axes = canvas(
        "Blocker orientation on the shelf",
        "Test set   /   Each curve is the cumulative distribution of the footprint dimensions."
        "     ·     Positive values indicate greater front-to-back depth.",
    )
    names = ("ycb_003_cracker_box", "ycb_004_sugar_box", "mug_1", "mug_2")
    for letter, ax, name in zip("abcd", axes, names):
        selected = [r for r in rows if r["blocker"] == name]
        panel(ax, f"({letter})  {ASSETS[name]}    (n = {len(selected)})")
        ax.axvline(0, lw=1.1, color=GRAY, ls=":")
        for level, color, style in zip(LEVELS, COLORS, ("solid", "dashed", "dashdot")):
            delta = sorted(float(r["blocker_depth_mm"]) - float(r["blocker_width_mm"])
                           for r in selected if r["difficulty"] == level)
            ax.step([delta[0], *delta], np.linspace(0, 100, len(delta)+1), where="post",
                    color=color, linestyle=style, lw=1.8)
        ax.set(xlabel="Footprint depth − width (mm)", ylabel="Cumulative share (%)", ylim=(-2, 102))
        ax.set_yticks([0, 25, 50, 75, 100])
    save(fig, output, "orientation")


def pose_balance(rows, output):
    fig, axes = canvas(
        "Box alignment and mug handle direction",
        "Test set   /   108 scenes per difficulty and asset     ·     Positions are relative to the shelf, with the robot at the front.",
    )
    for letter, ax, name in zip("abcd", axes, ["ycb_003_cracker_box", "ycb_004_sugar_box", "mug_1", "mug_2"]):
        panel(ax, f"({letter})  {ASSETS[name]}")
        mug = name.startswith("mug")
        labels = ["Right", "Front", "Left", "Rear"] if mug else ["Wider than deep", "Deeper than wide"]
        x = np.arange(len(labels))
        for j, (level, color) in enumerate(zip(LEVELS, COLORS)):
            select = [r for r in rows if r["blocker"] == name and r["difficulty"] == level]
            groups = Counter(int((float(r["handle_deg"])+45)%360//90) if mug else
                             int(float(r["blocker_depth_mm"]) > float(r["blocker_width_mm"])) for r in select)
            bars = ax.bar(x + (j-1)*.24, [groups[k] for k in x], color=color, width=.226)
            ax.bar_label(bars, padding=3, fontsize=10)
        ax.set_xticks(x, labels)
        ax.set(ylabel="Scenes", xlabel="Handle direction" if mug else "Footprint orientation",
               ylim=(0, 36 if mug else 65))
    save(fig, output, "pose_balance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "test"]
    if not rows or len({r["scene_id"] for r in rows}) != len(rows):
        raise ValueError("Expected one row per test scene in manifest.csv.")
    output = root / "plots"
    output.mkdir(exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelpad": 8,
        "xtick.color": GRAY, "ytick.color": GRAY,
        **{f"axes.spines.{side}": False for side in ("left", "right", "bottom", "top")},
    }):
        allocation(rows, output)
        crowding(rows, output)
        orientation(rows, output)
        pose_balance(rows, output)


if __name__ == "__main__":
    main()
