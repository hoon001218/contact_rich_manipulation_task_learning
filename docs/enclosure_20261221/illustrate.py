"""Plot the section at local z=0. Compute area on all six faces and volume in 3D."""
import csv
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import numpy as np
from scipy.spatial import ConvexHull

from compare import OUT, SIGNS, overlap, rotate, pad_offsets
from wrap_enclosure import ROOT

rec = "model_88700-1796822545955583245"
meta = json.loads((ROOT/rec/"metadata.json").read_text())
with h5py.File(ROOT/rec/"telemetry.h5", "r") as f:
    t = (154-int(f["scene_generation"][0]))*meta["steps_per_scene"] + 90
    assert f["scene_generation"][t] == 154 and f["episode_step"][t] == 55
    b, = np.flatnonzero(f["object_blocker"][t])
    pose = f["tactile_pad_pose_w"][t].astype(float)
    c = f["object_obb_center_w"][t,b].astype(float)
    inv = f["object_obb_rotation_w"][t,b].astype(float)*[1.,-1.,-1.,-1.]
    pts = pose[:, :3]+rotate(pose[:,3:], pad_offsets(tuple(meta["telemetry"]["tactile_pad_names"])))
    xyz = 1000*rotate(inv, pts-c)
    half = 1000*abs(rotate(inv, f["object_obb_corners_w"][t,b].astype(float)-c)).max(0)

def polygon(vertices, planes):
    for plane in planes:
        if not len(vertices):
            break
        d = vertices @ plane[:-1]+plane[-1]
        result = []
        for j in range(len(d)):
            if (d[j-1] <= 0) != (d[j] <= 0):
                result.append(vertices[j-1]+(vertices[j]-vertices[j-1])*d[j-1]/(d[j-1]-d[j]))
            if d[j] <= 0:
                result.append(vertices[j])
        vertices = np.asarray(result)
    return vertices

square = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
def area(planes, h, shift):
    total = 0.
    for i in range(3):
        for sign in (-1,1):
            corners = np.insert(square, i, sign, axis=1)*h + shift
            clipped = polygon(corners, planes)
            if len(clipped) >= 3:
                v = clipped - clipped[0]
                total += .5*np.linalg.norm(np.cross(v,np.roll(v,1,axis=0)).sum(axis=0))
    return total / 100

assert np.isclose(area(ConvexHull(SIGNS*15).equations,np.ones(3)*5,np.zeros(3)),6.)
assert np.isclose(area(ConvexHull(SIGNS*5).equations,np.ones(3)*10,np.zeros(3)),0.)
assert np.isclose(area(ConvexHull(SIGNS*5).equations,np.ones(3)*10,np.array([10,0,0])),1.)
planes = ConvexHull(xyz).equations
section = polygon(square*250, planes[:,[0,1,3]])
assert len(section) >= 3
rows=[]
for add in (0.,100.):
    h, shift = half + [add/2,0,0], np.array([-add/2,0,0])
    hand, shared = overlap(xyz, h, shift)
    enclosed = area(planes,h,shift)
    total = 8*np.dot(h, np.roll(h,1))/100.
    rows.append(dict(extension_mm=add,width_mm=2*h[0],surface_cm2=total,covered_cm2=enclosed,
                     surface_share=enclosed/total,object_cm3=8*np.prod(h)/1000,hand_cm3=hand,
                     shared_cm3=shared,hand_share=shared/hand))
assert all(np.isclose(rows[0][k],rows[1][k]) for k in ['covered_cm2','shared_cm3','hand_cm3'])
with (OUT/'extension.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print(rows)

plt.rcParams.update({'font.family':'NanumGothic','pdf.fonttype':42})
ink, blue, teal, orange = '#152942','#395993','#167775','#D96519'
fig = plt.figure(figsize=(11.2,5.2),facecolor='white')
fig.text(.04,.911,'상자의 먼 쪽을 늘려도 손에 들어온 부분은 같다',fontsize=19,weight='bold',color=ink)
fig.legend(handles=[Patch(color=col,label=label) for col,label in
                    [('#B7CBEA','방해 물체'),('#ADDED7','손 내부 추정 영역'),(orange,'두 영역의 교집합')]],
           loc='upper left', bbox_to_anchor=(.032,.875), frameon=False, ncol=3,fontsize=11)
fig.text(.96,.826,'Seed 42   /   Scene 0154   /   Frame 90',ha='right',fontsize=10,color='#486078')
for j, row in enumerate(rows):
    y = .49-.33*j
    ax = fig.add_axes([.032,y,.556,.268])
    ax.set_aspect('equal')
    ax.set_xlim(-152,117)
    ax.set_ylim(-41,34)
    ax.axis('off')
    left = -half[0]-row['extension_mm']
    rect = Rectangle((left,-half[1]),row['width_mm'],half[1]*2,facecolor='#B7CBEA',edgecolor=blue,lw=1.3)
    ax.add_patch(rect)
    ax.fill(*section.T,color='#ADDED7',ec=teal,lw=1.5)
    common = polygon(section, np.array([[1,0,-half[0]],[-1,0,left],
                                       [0,1,-half[1]],[0,-1,-half[1]]]))
    ax.fill(*common.T,color=orange,ec=orange)
    ax.text((left+half[0])/2,0,f"{row['width_mm']:.1f} mm",ha='center',va='center',fontsize=11,weight='bold',color=ink)
    if j:
        for sign in (-1, 1):
            ax.plot([-half[0],-half[0]],[sign*9,sign*half[1]],'--',color=blue,lw=.9)
    fig.text(.623,y+.19,['기록된 상자','왼쪽으로 100 mm 연장한 가상 상자'][j],fontsize=13,weight='bold',color=ink)
    for k,(label,field,color) in enumerate([('물체 표면 중 손 안에 든 비율','surface_share',blue),
                                             ('손 내부 중 상자가 채운 비율','hand_share',teal)]):
        fig.text(.623,y+.106-.075*k,label,fontsize=11,color=ink)
        fig.text(.958,y+.106-.075*k,f"{row[field]:.2%}",fontsize=14,color=color,weight='bold',ha='right')
fig.add_artist(plt.Line2D([.04,.96],[.47,.47],color='#d7e0e6',lw=.9))
fig.text(.04,.061,'그림은 상자 높이 중앙의 단면이다. 비율은 17개 패드 기준점의 3차원 볼록껍질과 상자 전체로 계산했다.',fontsize=10,color='#486078')
fig.savefig(OUT/'extension.png',dpi=190)
fig.savefig(OUT/'extension.pdf')
