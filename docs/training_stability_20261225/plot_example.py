"""Static research figure from the CPU rescore, without Isaac Sim or the source traces."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = np.genfromtxt(here / "sugar_box.csv", delimiter=",", names=True)
t, depth = data["t_s"], data["depth_mm"]
base, record = data["base"], data["record"]
blue, orange, green, ink = "#27668A", "#B84B1A", "#00785F", "#1B3043"
plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#a6b5c1"})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
fig.subplots_adjust(left=.095, right=.80, top=.79, bottom=.13, hspace=.44)
fig.text(.095, .917, "Progress reward while the blocker stays inside the access region",
         size=15, weight="bold")
fig.text(.095, .86, "Sugar Box     /     Base 17,600     /     Seed 2887, environment 50     /     50 Hz")
for a in (ax, bx):
    a.set_axisbelow(True)
    a.grid(axis="y", color="#dae3e9", linewidth=.8)
    a.spines[["left", "top", "right"]].set_visible(False)
    a.tick_params(length=0, pad=6)
    a.set_xlim(0, t[-1])
ax.set_title("Distance from the XY center to the nearest edge (mm)", loc="left", fontsize=11)
ax.plot(t, depth, color=blue, lw=1.45)
ax.set_ylim(-3, depth.max()*1.12)
ax.axhline(0, color=ink, lw=.8, ls="--")
ax.text(1.02, 0, "Boundary", va="center", transform=ax.get_yaxis_transform())
ax.text(1.02, .61, f"Minimum\n{depth.min():.2f} mm inside", transform=ax.transAxes, color=blue)
ax.spines["bottom"].set_visible(False)
bx.set_title("Cumulative clearance and relocation reward", loc="left", fontsize=11)
bx.plot(t, base, color=orange, lw=2)
bx.plot(t, record, color=green, ls="--", lw=2)
bx.set_ylim(-12, base[-1]*1.12)
for name, y, color in (("Base", base[-1], orange), ("Best so far", record[-1], green)):
    bx.text(1.02, y, f"{name}\n{y:.2f}", va="center", transform=bx.get_yaxis_transform(), color=color)
bx.set_xlabel("Time since reset (s)")
fig.savefig(here / "sugar_box.png", dpi=185)
fig.savefig(here / "sugar_box.pdf", metadata={"Title": "Sugar Box | Access and progress reward"})
