"""Render the paired PPO results from the exported CSV files."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parent
tag=sys.argv[1] if len(sys.argv)>1 else '42_512'
def load(key):
    with (root/f'{key}_{tag}.csv').open() as f:
        return list(csv.DictReader(f))
rolls=load('rollouts')
initial=load('first_episodes')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10, 'axes.titleweight':'bold',
                    'axes.labelcolor':'#334155','text.color':'#122941','axes.spines.top':False,
                    'axes.spines.right':False,'axes.edgecolor':'#c4cfd9','xtick.color':'#475569',
                    'ytick.color':'#475569','axes.grid':True,'grid.color':'#e7ebf1','axes.axisbelow':True})
fig,ax=plt.subplots(1,3,figsize=(12.4,4.35))
fig.subplots_adjust(left=.075,right=.975,bottom=.17,top=.73,wspace=.36)
for name,label,color in [('zero','Default (zero)','#bc562d'),('proposed','Proposed armature','#007c80')]:
    episodes=[r for r in initial if r['mode']==name]
    rows=[r for r in rolls if r['mode']==name]
    t=np.array([int(r['observed_steps']) if 'hand_velocity' in r['first_termination'] else 999 for r in episodes])
    steps=np.arange(37)
    curve=(t[None,:]<=steps[:,None]).mean(1)
    ax[0].step(steps*.02,curve,where='post',color=color,lw=2.4,label=label)
    x=[int(r['iteration']) for r in rows]
    for j,field in enumerate(['overspeed_per_1000','tb_hand_velocity'],1):
        ax[j].plot(x,[float(r[field]) for r in rows],marker='o',ms=5,lw=2.3,color=color)
for i,title in enumerate(['First episode','Overspeed events','TensorBoard metric']):
    ax[i].set_title(title,loc='left',pad=13)
    ax[i].tick_params(length=0,pad=6)
    if i!=1:
        ax[i].set_ylim(-.025,1.04)
        ax[i].set_yticks(np.arange(0,1.01,.2))
        ax[i].yaxis.set_major_formatter(PercentFormatter(1,0))
    else:
        ax[i].set_ylim(-25,1040)
    if i:
        ax[i].set_xticks(x)
        ax[i].set_xlabel('PPO iteration',labelpad=8)
ax[0].set_xlim(0,.72)
ax[0].set_xticks([0,.18,.36,.54,.72])
ax[0].set_xlabel('Time since launch (s)',labelpad=8)
ax[0].set_ylabel('Cumulative overspeed exits')
ax[1].set_ylabel('Exits per 1,000 control steps')
ax[2].set_ylabel('Episode_Termination/hand_velocity')
fig.suptitle('UR5e joint overspeed at training start',x=.055,y=.95,ha='left',weight='bold',fontsize=16)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.985,.967),frameon=False,ncol=2)
fig.savefig(root/f'comparison_{tag}.png',dpi=200)
