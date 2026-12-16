"""Plot common TensorBoard windows without reading training data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with (root/'server_experiment_A_1266.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['selection']=='matched' and
            (int(r['start']),int(r['end'])) in ((245,510),(510,744),(744,999),(999,1261))]
dark='#183C56'
blue='#28649B'
orange='#C8501F'
plt.rcParams.update({"text.color":dark,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#AAC0CE","axes.titlecolor":dark,"axes.labelcolor":dark,
                     "xtick.color":dark,"ytick.color":dark})
fig,axs=plt.subplots(2,2,figsize=(10,6.2))
fig.subplots_adjust(hspace=.53,wspace=.24,top=.81,bottom=.11,left=.078,right=.97)
fig.text(.075,.925,"Server training   /   First 1,261 iterations",fontsize=17,fontweight='bold')
fig.text(.075,.867,"Progress scores use the same weights in both runs. Each point covers one interval.",fontsize=10)
for ax,(key,title) in zip(axs.flat,[
    ('adjP','Contact-weighted progress'),('H_per100','Contact hold per 100 steps (index)'),
    ('goal','At least one clearance event (%)'),('success','Valid at episode end (%)')]):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E1E9EE',lw=.8)
    for run,col,marker,label in [('prev',blue,'o','Previous'),('A',orange,'s','Trial A')]:
        rr=[r for r in rows if r['run']==run]
        assert len(rr)==4
        ax.plot(range(4),[float(r[key]) for r in rr],color=col,marker=marker,label=label,lw=2,ms=6)
    ax.set_xticks(range(4),[f"{int(r['start'])+1}–{r['end']}" for r in rr],fontsize=9)
    ax.set_xlim(-.18,3.18)
    ax.set_ylim(bottom=0)
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold',pad=9)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.84,.936),frameon=False,ncol=2)
fig.text(.5,.025,'Iteration interval',ha='center')
fig.savefig(root/'server_A.png',dpi=165)
