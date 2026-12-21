"""Scene-balanced diagnostic of matched virtual changes to archived hand poses."""
from collections import defaultdict
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from finger_sweep import OUT, write

EPS = 1e-6
def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def compare(rows, group):
    by_scene = defaultdict(list)
    for row in rows:
        key = (row['recording'], row['scene'])
        by_scene[key].append([float(row[k]) for k in ('delta_base','delta_A','delta_B')])
    results=[]
    for (rec,scene), values in by_scene.items():
        d,a,b=np.mean(values,axis=0)
        results.append(dict(group=group, recording=rec,scene=scene,frames=len(values),
                            delta_base=d,delta_A=a,delta_B=b,delta_plus_A=d+a,delta_plus_B=d+b))
    return results


def main():
    fingers=read('finger_windows.csv')
    thumb=read('thumb_changes.csv')
    groups={'four_open':[r for r in fingers if r['direction']=='open' and r['span']=='pre' and r['clean_only']=='0'],
            'thumb_open':thumb,
            'thumb_away':[r for r in thumb if int(r['all_four_farther_mm1'])]}
    per_scene={k:compare(rows,k) for k,rows in groups.items()}
    assert [len(x) for x in per_scene.values()]==[117,47,27]
    write('opening_scenes.csv',[row for rows in per_scene.values() for row in rows])
    weights=np.arange(0,1.501,.005)
    data=[]
    plt.rcParams.update({'font.family':'NanumGothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.6))
    fig.subplots_adjust(left=.065,right=.979,bottom=.25,top=.73,wspace=.29)
    ink='#182C40'
    fig.text(.041,.895,'손가락을 폈을 때 기하 보상 합계가 오르는 장면',fontsize=18,weight='bold',color=ink)
    fig.text(.041,.809,'거리 × 5 + 정렬 + 감싸기 × 가중치      |      접촉과 동역학은 다시 계산하지 않음',color='#485D70',fontsize=10.7)
    titles=['검지~소지  ·  접촉 직전','비접촉 엄지  ·  전체','비접촉 엄지  ·  네 패드 모두 멀어짐']
    for ax,(name,g),title in zip(axes,per_scene.items(),titles):
        vals = np.array([[r['delta_'+k] for r in g] for k in ('base','A','B')])
        n=len(g)
        ax.set_title(title+' ('+str(n)+')',fontsize=10.5,pad=10,color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DEE5EC',lw=.8)
        ax.spines[['right','top','left']].set_visible(False)
        ax.spines['bottom'].set_color('#A1ACB9')
        ax.set_ylim(-1,103)
        ax.set_xlim(-.03,1.54)
        ax.set_xticks([0,.5,1.,1.5])
        ax.set_yticks([0,25,50,75,100])
        ax.tick_params(length=0,pad=6,labelcolor='#556478',labelsize=9.2)
        ax.axvline(1,color='#92A0B0',ls='--',lw=1)
        for letter,delta,color,label in [('B',vals[2],'#B94B18','B   고정 기준 부피'),('A',vals[1],'#13698F','A   현재 손 부피')]:
            new = vals[0][None,:] + weights[:,None]*delta
            ups = (new>EPS).sum(1)
            flips=((new>EPS)&(vals[0][None,:]<-EPS)).sum(1)
            for w,up,flip in zip(weights,ups,flips):
                data.append(dict(group=name,method=letter,weight=round(float(w),3),n=n,
                                 higher=up,lower_to_higher=flip,originally_lower=(vals[0]<-EPS).sum()))
            ax.plot(weights,100*ups/n,drawstyle='steps-post',lw=2.4,label=label,color=color)
            count=ups[np.isclose(weights,1.)].item()
            ax.scatter([1],[100*count/n],s=35,color=color,edgecolor='white',zorder=5)
            above = letter=='B'
            ax.annotate(str(count)+'/'+str(n),(1,100*count/n),xytext=(-6,9) if above else (5,-14),
                        ha='right' if above else 'left', textcoords='offset points',
                        color=color,fontsize=10,weight='bold')
    axes[0].set_ylabel('장면 비율 (%)',fontsize=10.5,color=ink)
    axes[1].set_xlabel('감싸기 보상 가중치',labelpad=8,fontsize=10.5,color=ink)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc='upper right',ncol=2,bbox_to_anchor=(.978,.968),
               fontsize=10.5,frameon=False)
    fig.text(.041,.047,'오른쪽 27장면은 가운데 47장면의 부분집합이다. 점은 가중치 1에서의 결과다.',fontsize=10,color='#485D70')
    fig.savefig(OUT/'opening.png',dpi=185)
    write('weight_sensitivity.csv',data)

if __name__=='__main__':
    main()
