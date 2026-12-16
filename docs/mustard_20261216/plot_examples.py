"""Plot paired contact trials from examples.csv. No simulator required."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
with (here / "examples.csv").open() as f:
    rows = list(csv.DictReader(f))

ink = "#173450"
styles = [(32, ink, "-"), (24, "#008075", "-"), (16, "#D85624", "-"), (8, "#8656AC", "--")]
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#CBD6E1",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
fig.subplots_adjust(left=.073, right=.97, top=.73, bottom=.16, wspace=.10)
fig.text(.073, .90, "Mustard bottle   /   Tilt during hand contact and release",
         weight="bold", fontsize=16)
for ax, index, title, duration, span, text in (
    (axes[0], "13", "Push    /    75 mm, 0°", 5.6, (.6, 3.8), "Push command advances"),
    (axes[1], "19", "Grasp and release    /    70 mm, −15°", 10.3, (8., 9.5), "Open"),
):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE5EC", linewidth=.7)
    ax.axvspan(*span, color="#EDF3F7", zorder=-1)
    ax.text(sum(span)/2, 101, text, color="#395D7A", ha="center", va="center", fontsize=9)
    ax.axhline(80, color="#7C8B97", linewidth=1.1, ls=":")
    ax.text(.12, 82, "80° threshold", fontsize=9, color="#647587")
    for count, color, line in styles:
        pairs = [(float(r["time_s"]), float(r["tilt_deg"])) for r in rows
                 if r["row"] == index and r["run"] == f"grasp{count}"]
        if count == 32:
            repeats = [(float(r["time_s"]), float(r["tilt_deg"])) for r in rows
                       if r["row"] == index and r["run"] == "grasp32repeat"]
            assert pairs == repeats, "The two baseline traces differ. Plot them separately."
        ax.plot(*zip(*pairs), color=color, ls=line, lw=1.85, label=f"{count} hulls",
                zorder=4 if count == 32 else 3)
    ax.set(xlim=(0, duration), ylim=(-3, 108), xlabel="Time (s)", yticks=[0, 20, 40, 60, 80, 100])
    ax.set_title(title, loc="left", pad=10, size=11, weight="bold")
axes[0].set_ylabel("Tilt from vertical (degrees)")
fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, frameon=False, loc="center",
           bbox_to_anchor=(.305,.84))
fig.savefig(here / "contact.png", dpi=165)
