"""Recreate the four-panel learning trends from progress_windows.csv on CPU."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

root = Path(__file__).resolve().parent
with (root / "progress_windows.csv").open() as f:
    points = [r for r in csv.DictReader(f) if r["period"] == "timeline"]
palette = {"Server_D": ("Server D", "#007a64"), "Base": ("Base", "#365fc6"), "hg_19": ("hg", "#ca5118")}
dark, gray, light = "#1b3247", "#4e687c", "#dee7f0"
plt.rcParams.update({"font.family":"NanumGothic","text.color":dark,"axes.titlecolor":dark,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":light,
                     "xtick.color":gray,"ytick.color":gray,"font.size":10})
fig, axes = plt.subplots(2,2,figsize=(13,7.6))
fig.subplots_adjust(left=.068,right=.965,top=.825,bottom=.14,hspace=.445,wspace=.16)
fig.text(.066,.93,"물체 수가 15개로 고정된 뒤에도 진행 보상은 오르는가",size=19,weight="bold")
fig.text(.066,.886,"회색은 물체 수 증가 구간  ·  가로축은 학습 iteration  ·  Server D와 Base는 약 1,000회, hg는 약 500회 단위",color=gray)
for ax,(column,title,top) in zip(axes.flat,[("C","Clearance",.09),("R","Relocation",.06),
                                           ("P100","100스텝당 두 진행 보상의 합",.08),("end_pct","종료 시 유효 성공률 (%)",6.5)]):
    ax.axvspan(5000,15000,color="#f0f3f7",zorder=-2)
    ax.axvline(15000,color="#8ca0ab",lw=1,ls="--")
    for k,(label,c) in palette.items():
        rows=[r for r in points if r["run"]==k]
        x=[int(r["hi"]) for r in rows]
        y=[float(r[column]) for r in rows]
        ax.plot(x,y,color=c,label=label,linewidth=2.2)
        ax.scatter(x[-1],y[-1],color=c,s=22,zorder=4)
    ax.set(xlim=(0,36000),ylim=(0,top),xticks=range(0,35001,5000))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_title(title,loc="left",fontsize=13,pad=10,weight="bold")
    ax.grid(axis='y',color=light,lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",ncol=3,
           frameon=False,bbox_to_anchor=(.968,.97),columnspacing=1.2,handlelength=1.8)
fig.text(.066,.057,"점은 각 런의 마지막 관측 구간이다. Server D에서 15개 고정 이후 보존된 공통 표본은 18개다.   |   2026. 12. 19.  23시 05분 KST",color=gray)
fig.savefig(root/"progress.png",dpi=170)
fig.savefig("/tmp/trend_preview_dec19.png",dpi=85)
