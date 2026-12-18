"""Rebuild the training comparison from the two exported CSVs on CPU."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
with (ROOT / "trends.csv").open() as f:
    points = list(csv.DictReader(f))
with (ROOT / "windows.csv").open() as f:
    common = {r["run"]: r for r in csv.DictReader(f) if r["window"] == "common"}
ink, sub, grid = "#172f43", "#445f72", "#dce4ec"
runs = {
    "S0": ("Server  0 / 0", "#00816e", "-"),
    "A": ("이전 Server  45 / 112.5", "#68589a", "--"),
    "B": ("Base  30 / 30 추정", "#2268b1", "-"),
    "H": ("hg  손 명령 페널티 ON", "#c0441f", "-"),
}
plt.rcParams.update({"font.family": "NanumGothic", "font.size": 10, "text.color": ink,
                     "xtick.color": sub, "ytick.color": sub, "axes.labelcolor": sub,
                     "axes.titlecolor": ink, "axes.edgecolor": grid, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False})
fig, axs = plt.subplots(2, 3, figsize=(14, 8))
fig.subplots_adjust(left=.055, right=.98, top=.795, bottom=.127, wspace=.23, hspace=.42)
fig.text(.053, .932, "접촉에서 영역 확보와 종료 성공까지", fontsize=21, weight="bold")
fig.text(.98, .938, "2026. 12. 18    |    약 500 iteration 구간별 집계", ha="right", color=sub, fontsize=11)
fig.legend(handles=[Line2D([], [], color=c, linestyle=ls, label=n, lw=2.6)
                    for n,c,ls in runs.values()], ncol=4, loc="center left", fontsize=11,
           bbox_to_anchor=(.047, .867), frameon=False, handlelength=2.5)
metrics = [("ep","에피소드 길이 (제어 스텝)",230), ("hz","팔 과속이 발생한 제어 스텝 (%)",1.75),
           ("H100","100스텝당 Contact hold 지수",.42),
           ("goal","한 번 이상 영역을 확보한 비율 (%)",48),
           ("failed_at_goal_pct","확보 중 실패도 기록된 비율 (%)",100),
           ("success","종료 시 유효 성공률 (%)",7)]
for ax,(key,title,top) in zip(axs.flat,metrics):
    ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=11)
    ax.axvspan(5,15, color="#f0f4f8",lw=0)
    ax.grid(axis="y", color=grid, lw=.7)
    ax.set_axisbelow(True)
    for run,(_,color,ls) in runs.items():
        series = [r for r in points if r["run"]==run and r[key]]
        xs = [(int(r["lo_excl"])+int(r["hi"]))/2000 for r in series]
        ys = [float(r[key]) for r in series]
        ax.plot(xs,ys,c=color,ls=ls,lw=2.1)
        ax.scatter(xs[-1],ys[-1],s=27,color=color,zorder=5)
    ax.set_xticks([0,5,10,15,20],["0","5k","10k","15k","20k"])
    ax.set(xlim=(0,20.5),ylim=(0,top))
    ax.tick_params(length=0,pad=6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f"{v:g}"))
fig.text(.055,.047,"가로축은 학습 iteration이며 음영은 물체 수 증가 구간이다. 하단 가운데는 한 번 이상 확보한 에피소드 중 확보와 실패가 같은 스텝에 기록된 비율이다.",color=sub, fontsize=10.5)
fig.savefig(ROOT / "training.png",dpi=175)
plt.close(fig)

fig,ax=plt.subplots(figsize=(11.5,4.8))
fig.subplots_adjust(left=.17,right=.96,top=.72,bottom=.18)
fig.text(.036,.885,"영역을 한 번이라도 확보한 에피소드의 결말",fontsize=18,weight="bold")
fig.text(.966,.89,"7,987–9,704회   |   각 행의 합 100%",fontsize=11,ha="right",color=sub)
labels=["종료 시 유효 성공","확보와 실패 동시 기록 없이 미성공","확보와 실패 동시 기록"]
for i,run in enumerate(runs):
    r=common[run]
    end,failed=map(float,[r["convert"],r["failed_at_goal_pct"]])
    left=0
    for j,(v,col) in enumerate(zip([end,100-end-failed,failed],["#007568","#dce5ef","#b44827"])):
        ax.barh(i,v,left=left,height=.63,color=col,label=labels[j] if i==0 else None)
        if v<4:
            ax.text(1.35,i+.39,f"{v:.1f}%",ha="center",va="top",weight="bold",color=col)
        else:
            ax.text(left+v/2,i,f"{v:.1f}%",ha="center",va="center",weight="bold",color=ink if j==1 else "white",fontsize=11)
        left+=v
ax.set_yticks(range(4),["Server  0 / 0","이전 Server","Base","hg"])
ax.set(xlim=(0,100),ylim=(3.72,-.55),xticks=[])
ax.tick_params(length=0,pad=11,labelsize=12)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.legend(loc="lower left",bbox_to_anchor=(-.008,1.018),ncol=3,frameon=False,fontsize=10.5)
fig.text(.036,.058,"실패에는 팔 과속, 물체 낙하, Target 또는 선반 변위가 포함된다. 최초 확보와 동시에 실패했는지, 이후에 실패했는지는 알 수 없다.",fontsize=10.5,color=sub)
fig.savefig(ROOT / "outcomes.png",dpi=175)
