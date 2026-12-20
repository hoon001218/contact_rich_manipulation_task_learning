"""Draw a CPU-only comparison of the archived Symmetric TensorBoard windows."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

root = Path(__file__).resolve().parent

def read(name):
    with (root / name).open(encoding="utf-8") as source:
        return list(csv.DictReader(source))

series = read("trends.csv")
matched = {
    r["run"]: r for r in read("windows.csv")
    if r["start_exclusive"] == "12976" and r["end"] == "14428"
}
ink, grey, rule = "#132d44", "#455f74", "#dbe5ee"
runs = {"D": ("Server D", "#006f67"), "Base": ("Base", "#315cc2"),
        "hg": ("hg 12/19", "#c35417"), "A": ("이전 Server A", "#88719b")}
plt.rcParams.update({"font.family": "NanumGothic", "font.size": 11, "axes.titlecolor": ink,
                     "text.color": ink, "axes.labelcolor": grey, "xtick.color": grey,
                     "ytick.color": grey, "axes.edgecolor": rule, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False})
fig = plt.figure(figsize=(15, 8.4), facecolor="white")
fig.text(.057, .93, "접촉과 영역 확보가 종료 성공으로 이어지는가", fontsize=21, weight="bold")
fig.text(.057, .883, "Symmetric   /   약 500회씩 집계   /   가로축은 학습 iteration   /   회색은 물체 수 증가 구간", color=grey)
fig.legend([Line2D([], [], color=c, lw=2.8, ls="--" if k == "A" else "-")
            for k, (_, c) in runs.items()], [name for name, _ in runs.values()],
           loc="upper right", ncol=2, bbox_to_anchor=(.96, .973), frameon=False)
for j, (metric, label, limit) in enumerate([
        ("contact_step", "길이 보정 접촉 점수", .55),
        ("goal", "한 번 이상 영역 확보 (%)", 45),
        ("valid", "종료 시 유효 성공 (%)", 6.5)]):
    ax = fig.add_axes([.058 + .312*j, .492, .27, .298])
    ax.axvspan(5000, 15000, color="#f2f5f8", zorder=-5)
    for code, (_, color) in runs.items():
        rows = [r for r in series if r["run"] == code and float(r["end"]) <= 15100]
        ax.plot([float(r["end"]) for r in rows], [float(r[metric]) for r in rows],
                color=color, lw=2.4, ls="--" if code == "A" else "-", zorder=4 if code == "D" else 2)
    ax.set_title(label, loc="left", fontsize=14, weight="bold", pad=13)
    ax.set(xlim=(0, 15100), ylim=(0, limit), xticks=[0, 5000, 10000, 15000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color=rule, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
fig.text(.057, .38, "같은 12,977~14,428회 구간에서 확보한 에피소드의 결말", fontsize=15, weight="bold")
parts = [("valid", "종료 성공", "#006f67"), ("other_goal_ends", "동시 실패 없이 확보 후 종료 미성공", "#6984af"),
         ("goal_fail", "확보와 실패가 같은 스텝에 기록됨", "#cf612a")]
fig.legend([Patch(color=c) for _, _, c in parts], [v for _, v, _ in parts],
           ncol=3, loc="center left", bbox_to_anchor=(.05, .327), frameon=False, handlelength=1)
ax = fig.add_axes([.153, .116, .79, .182])
for y, key in enumerate(["D", "Base", "A"]):
    r = matched[key]
    offset = 0
    for k, _, c in parts:
        x = float(r[k])
        ax.barh(y, x, left=offset, height=.69, color=c)
        ax.text(offset + x/2, y, f"{x:.2f}", color="white", weight="bold", ha="center", va="center")
        offset += x
    ax.text(-.5, y, runs[key][0], color=ink, ha="right", va="center", weight="bold")
    ax.text(offset+.4, y, f"{offset:.2f}%", weight="bold", va="center")
ax.set(xlim=(0, 40), ylim=(2.52, -.52))
ax.axis("off")
fig.text(.057, .065, "막대의 분모는 해당 구간 전체 종료 에피소드다. 같은 스텝에 확보와 실패가 기록된 경우에도 그전에 이미 확보했을 수 있다.", color=grey)
fig.text(.057, .029, "2026. 12. 19. 22시 44분 KST   /   TensorBoard 구간 누적 건수 차분   /   접촉 점수는 전체 제어 스텝 기준", color=grey, fontsize=10)
fig.savefig(root / "comparison.png", dpi=180)
