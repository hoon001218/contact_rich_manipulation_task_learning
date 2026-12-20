"""Compare center inclusion with local support on the archived success windows.

Run with env_isaaclab on CPU. Forces are the recorded pad-Blocker reactions.
This script does not require a simulator, CUDA, torch or policy checkpoints.
"""
import csv
import json
from functools import lru_cache
from itertools import combinations

import h5py
import numpy as np
from scipy.spatial import ConvexHull

from assess_wrap import HERE, ROOT, read, save
from check_center_enclosure import TIPS, measure
from wrap_enclosure import pad_offsets, rotate


@lru_cache(None)
def triples(n):
    return np.array(list(combinations(range(n), 3)))


def overlap_disk(a, b):
    """Largest disk in two convex polygons by intersecting triples of constraints.

    For every unit outward normal n and offset c, n.dot(x,y) + r <= -c.
    A bounded optimum occurs at a vertex in (x,y,r). Negative radii are discarded.
    """
    eq = np.vstack((a.equations, b.equations))
    lhs = np.column_stack((eq[:, :2], np.ones(len(eq))))
    rhs = -eq[:, 2]
    ids = triples(len(eq))
    valid = np.abs(np.linalg.det(lhs[ids])) > 1.e-10
    ids = ids[valid]
    sol = np.linalg.solve(lhs[ids],rhs[ids][...,None])[...,0]
    feasible = sol[(sol[:,2]>0) & (sol @ lhs.T <= rhs[None,:]+1.e-7).all(1)]
    return feasible[feasible[:,2].argmax()] if len(feasible) else np.zeros(3)


def hand_xy(points, centers, corners, contact):
    """Compute XY distances in millimetres for contact samples only."""
    d = np.full(len(points),np.inf)
    radius = np.zeros(len(points))
    for t in np.flatnonzero(contact):
        p, center = points[t], centers[t]
        xy = (p[[0, *TIPS], :2] - center[:2]) * 1000
        hull = ConvexHull(xy)
        obj = ConvexHull((corners[t,:,:2] - center[:2]) * 1000)
        radius[t] = overlap_disk(hull,obj)[2]
        d[t] = 0.
        if (hull.equations[:, -1] > 1.e-7).any():
            a = xy[hull.vertices]
            edge = np.roll(a, -1, axis=0) - a
            frac = np.clip(-(a*edge).sum(1)/(edge*edge).sum(1), 0, 1)
            d[t] = np.linalg.norm(a + edge * frac[:, None], axis=1).min()
    return d, radius


def contact_pairs(names, mask, forces):
    digit = np.array([n.split("_")[1] for n in names])
    different = digit[:, None] != digit[None, :]
    i, j = np.where(np.triu(different, 1))
    inner = ~(np.isin(i, TIPS) & np.isin(j, TIPS))
    xy = forces[..., :2]
    mag = np.linalg.norm(xy, axis=2)
    direction = xy / np.maximum(mag[..., None], 1.e-10)
    cos = (direction[:, i] * direction[:, j]).sum(-1).clip(-1, 1)
    level = np.minimum(mag[:, i], mag[:, j]) * (mask[:, i] & mask[:, j])
    # Proposal, separate from the force/angle thresholds used for diagnosis.
    score = np.clip(1-cos, 0, 1) * np.clip(level/.5, 0, 1) * inner
    held = np.minimum(score, np.vstack((np.zeros_like(score[:1]), score[:-1])))

    def test(limit=.5, degrees=60., include_tips=False, omit_thumb=False):
        ok = (level >= limit) & (cos <= np.cos(np.deg2rad(degrees)))
        if not include_tips:
            ok &= inner
        if omit_thumb:
            ok &= (digit[i] != "thumb") & (digit[j] != "thumb")
        return np.vstack((np.zeros_like(ok[:1]), ok[:-1] & ok[1:])).any(1)

    return test, held.max(1), mag, direction


def evaluate():
    archive = read(HERE/"center_enclosure_scenes.csv")
    stages = read(ROOT/"evaluation_discussion/displacement_phase_scenes.csv")
    assert len(archive) == 210 and stages.keys() == archive.keys()
    rows, examples, frames, plot = [], [], [], None
    for rec in sorted({key[0] for key in archive}):
        meta = json.loads((ROOT/rec/"metadata.json").read_text())
        assert meta["step_dt_s"] == .02 and meta["iteration"] == 88700
        names = meta["telemetry"]["tactile_pad_names"]
        with h5py.File(ROOT/rec/"telemetry.h5", "r") as f:
            first = int(f["scene_generation"][0])
            for key, row in archive.items():
                if key[0] != rec:
                    continue
                scene = int(key[1])
                episode = stages[key]
                base = (scene-first)*meta["steps_per_scene"]
                start = base+int(episode["episode_start_frame"])
                sl = slice(start, base+int(episode["arrival_frame"])+1)
                assert (f["scene_generation"][sl] == scene).all()
                assert f["episode_step"][start] == 1
                assert (f["episode_index"][sl] == f["episode_index"][start]).all()
                b, = np.flatnonzero(f["object_blocker"][start])
                assert f["tactile_blocker_valid"][sl].all() and f["object_obb_valid"][sl,b].all()
                pads = f["tactile_blocker_contact"][sl].astype(bool)
                F = f["tactile_blocker_force_w"][sl].astype(float)
                p = f["tactile_pad_pose_w"][sl].astype(float)
                points = p[:, :, :3] + rotate(p[:, :, 3:], pad_offsets(tuple(names)))
                center = f["object_obb_center_w"][sl,b].astype(float)
                corners = f["object_obb_corners_w"][sl,b].astype(float)
                inv = f["object_obb_rotation_w"][sl,b].astype(float)*[1.,-1.,-1.,-1.]
                size = abs(rotate(inv[0],corners[0]-center[0])).max(0)*2000
                n = pads.sum(1)
                contact = n > 0
                h3 = (measure(points,center)[0] <= 1+1.e-9) & contact
                gap, radius = hand_xy(points, center, corners, contact)
                h2 = (gap <= 1.e-7) & contact
                assert h3.sum() == int(row["contact_in"]) and (h3 <= h2).all()
                test, score, mag, direction = contact_pairs(names,pads,F)
                pair = test()
                tip = np.isin(n,(3,4)) & (pads[:, TIPS].sum(1) == n)
                inner = np.isin(n,(3,4)) & ~tip
                for t in np.flatnonzero(contact):
                    frames.append(dict(recording=rec,scene=scene,seed=row["seed"],asset=row["asset"],step=t,
                                       n=n[t],tips_only=int(pads[t,list(TIPS)].sum()==n[t]),
                                       h3=int(h3[t]),h2=int(h2[t]),center_outside_mm=gap[t],
                                       radius_mm=radius[t],pair=int(pair[t]),score=score[t]))
                assert not score[tip].any()
                r = {k:row[k] for k in ("recording","scene","seed","asset")}
                r.update(dx_mm=size[0],dy_mm=size[1],dz_mm=size[2],
                         radius_max_mm=radius.max(),radius_held_mm=np.minimum(radius[:-1],radius[1:]).max(initial=0),
                         contacts=contact.sum(), h3=h3.sum(), h2=h2.sum(),
                         pair=pair.sum(), pair_no_h3=int(pair.any() and not h3.any()),
                         pair_no_h2=int(pair.any() and not h2.any()),
                         pair_025N=test(.25).sum(),pair_1N=test(1.).sum(),
                         pair_no_thumb=test(omit_thumb=True).sum(),
                         pair_45deg=test(.5,45).sum(),pair_75deg=test(.5,75).sum(),
                         score_max=score.max(), score_at_arrival=score[-1])
                for label, mask in (("tips34",tip),("inner34",inner)):
                    r.update({label+"_"+k:int((mask & v).sum()) for k,v in
                              (("n",contact),("3d",h3),("xy",h2),("pair",pair),
                               ("anypair",test(include_tips=True)))})
                rows.append(r)
                if int(row["seed"]) == 42 and scene == 154:
                    refs = [12,16]
                    assert [names[k] for k in refs] == ["right_ring_force_sensor_2","right_little_force_sensor_3"]
                    force_local = rotate(inv[:,None],F)
                    t0,t1 = 50,62
                    for t in range(t0,t1+1):
                        angle = np.rad2deg(np.arccos(np.clip(direction[t,12] @ direction[t,16],-1.,1.)))
                        assert pads[t,refs].all() and mag[t,refs].min()>=.5 and angle>=60 and gap[t]>0
                        examples.append(dict(step=t,scene_frame=t+start-base, elapsed_ms=(t-t0)*20,
                            movement_mm=np.linalg.norm(center[t,:2]-center[t0,:2])*1000,
                            pad_count=n[t],center_outside_mm=gap[t],radius_mm=radius[t],
                            ring_N=mag[t,12],little_N=mag[t,16],
                            angle_deg=angle,ring_Fx=force_local[t,12,0],ring_Fy=force_local[t,12,1],
                            little_Fx=force_local[t,16,0],little_Fy=force_local[t,16,1],score=score[t]))
                    # Rotate only around the vertical axis to preserve shelf-plane distances.
                    t = 54
                    x = rotate(inv[t]*[1,-1,-1,-1],np.array([1.,0.,0.]))[:2]
                    rotation = np.column_stack((x, [-x[1], x[0]])) / np.linalg.norm(x)
                    xy = (points[t,:,:2]-center[t,:2]) @ rotation * 1000
                    box = (corners[t,:,:2]-center[t,:2]) @ rotation * 1000
                    plot = (xy, box, direction[t] @ rotation, pads[t], gap[t])
    assert len(rows)==210 and sum(r["contacts"] for r in rows)==3848 and len(examples)==13
    # Join the earlier offline finger-curl diagnostic on the exact same samples.
    with (HERE/"wrap_enclosure_contact.csv").open() as src:
        prior = {(r["recording"], int(r["scene"]), int(r["step"])): r for r in csv.DictReader(src)}
    assert len(prior) == len(frames)
    for frame in frames:
        r = prior.pop((frame["recording"], frame["scene"], frame["step"]))
        assert int(r["n"]) == frame["n"] and int(r["tips_only"]) == frame["tips_only"]
        frame.update(mean_curl=float(r["mean_curl"]), thumb=int(r["thumb"]), closer=float(r["closer"]))
    assert not prior
    save("partial_wrap_scenes.csv", rows)
    save("partial_wrap_contact.csv",frames)
    save("partial_wrap_0154.csv", examples)
    for k in ("h3","h2","pair","pair_no_h3","pair_no_h2","pair_025N","pair_1N","pair_45deg","pair_75deg"):
        print(k, sum(r[k]>0 for r in rows), sum(r[k] for r in rows))
    return plot


def figure(points, box, u, pads, gap):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Circle
    from matplotlib import font_manager

    font = font_manager.FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams.update({"font.family":font.get_name(),"font.size":12,"pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(10,5.9))
    fig.subplots_adjust(left=.025,right=.975,bottom=.17,top=.84)
    ax.set(aspect="equal",xlim=(-61,124),ylim=(-47,47))
    ax.axis("off")
    ink,blue,green,red = "#142E40","#22639F","#007966","#BF4627"
    fig.text(.05,.935,"상자 한쪽에 접촉을 유지한 상태",size=18,color=ink,weight="bold")
    fig.text(.05,.874,"Sugar Box    /    Seed 42    /    Scene 0154    /    프레임 90    /    선반을 위에서 본 XY 투영",color="#415B70",size=11)
    def polygon(pts,color,bg):
        shape = pts[ConvexHull(pts).vertices]
        ax.fill(*shape.T,facecolor=bg,edgecolor=color,lw=1.5)
        return shape
    polygon(box,ink,"#F0F3F7")
    hand = polygon(points[[0,*TIPS]],blue,"#D4E8F8B8")
    cx,cy,rad = overlap_disk(ConvexHull(hand),ConvexHull(box))
    ax.add_patch(Circle((cx,cy),rad,facecolor="#B4E3D9",edgecolor=green,lw=1.8))
    ax.plot(cx,cy,".",color=green)
    ax.annotate(f"반지름 {rad:.1f} mm",xy=(cx,cy-rad),xytext=(4,-35),
                arrowprops=dict(arrowstyle="-",color=green),color=green,ha="center",va="top")
    ax.scatter(*points[[0,*TIPS]].T,facecolor="white",edgecolor=blue,lw=1.7,s=44,zorder=3)
    ax.scatter(*points[pads].T,facecolor=green,edgecolor="white",lw=.8,s=62,zorder=4)
    ax.scatter(0,0,color=ink,marker="x",s=70,lw=2,zorder=5)
    ax.text(-4,0,"물체 중심",ha="right",va="center",color=ink)
    ax.text(-23,-15,"92.7 × 45.1 mm",ha="center",color="#50677C",fontsize=10)
    ax.text(99,-40,"손바닥 기준점",color=blue,ha="center",size=11)
    ax.text(68,-12,"손 내부",ha="center",color=blue)
    b = np.roll(hand,-1,axis=0) - hand
    feet = hand + b*np.clip(-(hand*b).sum(1)/(b*b).sum(1),0,1)[:,None]
    close = feet[np.linalg.norm(feet,axis=1).argmin()]
    assert np.isclose(np.linalg.norm(close),gap)
    ax.plot([0,close[0]],[0,close[1]],color=ink,ls="--",lw=1.3)
    ax.plot(*close,marker="|",color=ink,markersize=10)
    ax.text(0,11,f"경계까지 {gap:.1f} mm",color=ink,ha="center",fontsize=11)
    for j in (12,16):
        ax.annotate("",xy=points[j]+15*u[j],xytext=points[j],
                    arrowprops=dict(arrowstyle="-|>",color=red,lw=2.2,shrinkB=0,shrinkA=4))
    ax.text(43,41,"약지 안쪽",color=red,ha="center")
    ax.text(65,9,"소지 끝",color=red,va="center")
    fig.legend(handles=[Patch(facecolor="#D4E8F8",edgecolor=blue,label="손바닥과 다섯 손끝의 볼록껍질"),
                        Line2D([],[],marker="o",ls="",color=green,label="접촉한 패드 기준점"),
                        Line2D([],[],marker=">",color=red,label="두 패드의 반력 방향")],
               loc="lower center",frameon=False,ncol=3,fontsize=11,bbox_to_anchor=(.5,.068))
    fig.text(.5,.035,"화살표 길이는 일정하며, 점은 패드의 대표 위치다. 실제 접촉점은 기록되지 않았다.",ha="center",fontsize=10,color="#4D6276")
    fig.savefig(HERE/"partial_wrap_0154.png",dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    figure(*evaluate())
