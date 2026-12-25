"""Inspect one recorded oscillation using the CSV alone (no simulator)."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
data = np.genfromtxt(here / "sugar_box.csv", delimiter=",", names=True)
time = data["t_s"]
idx = np.searchsorted(time, [3.54, 3.74, 3.90])
start, turn, end = idx
np.testing.assert_allclose(time[idx], [3.54, 3.74, 3.90])
span = slice(start, end + 1)
t = time[span]
depth = data["depth_mm"][span]
base = data["base"][span] - data["base"][start]
record = data["record"][span] - data["record"][start]
xy = np.column_stack((data["x_mm"][span], data["y_mm"][span]))
travel = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
net = np.linalg.norm(xy[-1] - xy[0])
assert np.argmax(depth) == turn - start and depth.min() > 0
np.testing.assert_allclose(record, 0)

ink, blue, red, teal = "#172D40", "#176393", "#BA481E", "#007464"
plt.rcParams.update({"font.family": "NanumBarunGothic", "font.size": 12,
                     "axes.unicode_minus": False, "text.color": ink, "axes.labelcolor": ink,
                     "ytick.color": ink, "xtick.color": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False})
fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.1, 6.2), sharex=True)
fig.subplots_adjust(left=.094, bottom=.19, right=.938, top=.775, hspace=.52)
fig.text(.046, .926, "한 번의 왕복으로 쌓인 진행 보상", size=19, weight="bold")
fig.text(.046, .866, "Sugar Box   /   Base 17,600회   /   시드 2887   /   환경 50", color="#566979")
for a in (ax, bx):
    a.set_axisbelow(True)
    a.grid(axis="y", linewidth=.8, color="#DFE7EC")
    a.tick_params(length=0, pad=8)
    a.axvspan(time[turn], t[-1], color="#FDF1EA", zorder=0)
    a.axvline(time[turn], color="#9A9DA1", ls=":", lw=1)
    a.set_xlim(t[0]-.011, t[-1]+.011)
ax.set_title("물체 중심에서 가장 가까운 경계까지의 거리 (mm)", loc="left", size=12.5, pad=9)
ax.set_ylim(-3, 86)
ax.set_yticks([0, 30, 60])
ax.plot(t, depth, ".-", color=blue, lw=2.4, ms=7)
ax.axhline(0, lw=1, ls="--", color=ink)
ax.text(t[0]+.093, 4, "영역 경계", ha="center", fontsize=10)
for i, ha in zip(idx - start, ("left", "center", "right")):
    ax.text(t[i], depth[i]+6, f"{depth[i]:.2f}", ha=ha, color=blue, weight="bold")
bx.set_title("3.54초 이후 추가로 받은 Clearance와 Relocation의 합 (점)", loc="left", size=12.5, pad=9)
bx.set_ylim(-2, 32)
bx.set_yticks([0, 10, 20, 30])
bx.plot(t, base, ".-", lw=2.6, ms=7, color=red)
bx.plot(t, record, lw=2.4, ls="--", color=teal)
bx.text(t[-1]-.01, base[-1]+.7, f"기존  +{base[-1]:.2f}", ha="right", color=red, weight="bold")
bx.text(t[0]+.006, 3, "최고 기록 갱신분만 지급  +0.00", color=teal, weight="bold")
bx.set_xticks(time[idx], [f"{s:.2f}초" for s in time[idx]])
fig.text(.5, .045, f"0.36초 동안 이동한 거리 {travel:.2f} mm     /     시작점과 끝점의 거리 {net:.2f} mm",
         ha="center", fontsize=12.5)
fig.savefig(here / "sugar_box_cycle.png", dpi=150)
