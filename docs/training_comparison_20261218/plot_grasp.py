"""Redraw the Server-only diagnostic from the exported rollout intervals."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import StrMethodFormatter

here = Path(__file__).resolve().parent
with (here / "grasp_rollouts.csv").open() as f:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
edges = [r["start"] for r in rows] + [rows[-1]["stop"]+1]
navy, muted, teal, orange, gray = "#173148", "#4E687C", "#008078", "#BE451C", "#746392"
plt.rcParams.update({"font.family": "NanumGothic", "font.size": 11, "text.color": navy,
                     "xtick.color": muted, "ytick.color": muted, "axes.labelcolor": muted,
                     "axes.edgecolor": "#A6B7BF", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False})
fig, axes = plt.subplots(3, 1, figsize=(10.4, 6.9), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1, 1]})
fig.subplots_adjust(left=.168, right=.97, top=.793, bottom=.178, hspace=.30)
fig.text(.04, .924, "물체 수가 늘기 전에 엄지 2의 굽힘 명령이 줄었다", fontsize=18, weight="bold")
fig.text(.04, .870, "Server   /   2026-12-17_21-42-03      ·      Clearance 0     Relocation 0      ·      공통 표본 999회", color=muted)
for ax in axes:
    ax.set_xlim(0, edges[-1])
    ax.axvspan(0, 5000, color="#F3F7FA", lw=0)
    ax.axvline(5000, color="#718899", lw=1, ls="--")
    ax.grid(axis="y", color="#DDE7ED", lw=.8)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
for key, label, color in [("thumb1_mean", "엄지 1", gray), ("thumb2_mean", "엄지 2", orange),
                          ("fingers_mean", "검지~소지 평균", teal)]:
    axes[0].stairs([r[key] for r in rows], edges, color=color, lw=2.3, label=label, baseline=None)
axes[0].set(ylim=(-2.22, 1.16), yticks=[-2, -1, 0, 1])
axes[0].legend(loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(1.01, 1.29))
axes[0].text(5170, -.37, "물체 수 증가 일정 시작", color=muted, fontsize=10)
axes[1].stairs([100*r["blocker_contact_hold"]/r["mean_episode_length"] for r in rows],
               edges, color=navy, lw=2.2, baseline=None)
axes[1].set(ylim=(0, .285), yticks=[0, .1, .2])
axes[2].stairs([r["scene_object_count"] for r in rows], edges, color=muted, lw=2.2, baseline=None)
axes[2].set(ylim=(7.35, 14), yticks=[8, 10, 12, 14], xticks=[0, 2500, 5000, 7500, 10000, 12500])
axes[2].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
for ax, label in zip(axes, ["적용 명령\n평균", "100스텝당\n접촉 유지 지수", "평균 물체 수\n(개)"]):
    ax.text(-.064, .5, label, transform=ax.transAxes, ha="right", va="center", linespacing=1.45, fontsize=10.5)
fig.text(.55, .088, "학습 iteration", color=muted, ha="center")
fig.text(.04, .031, "구간별 학습 평균. 적용 명령은 실제 관절각과 다르다. 접촉 유지 지수는 Contact hold × 100 / 평균 에피소드 길이로 근사했다.", fontsize=9.5, color=muted)
fig.savefig(here / "grasp_timeline.png", dpi=160)
