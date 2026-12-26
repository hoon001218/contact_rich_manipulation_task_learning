"""Pair the 8700 instrumentation replay with the originally successful test layouts."""
from pathlib import Path
from collections import Counter
import csv
import gzip
import json

import numpy as np

from summarize import side

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "outputs/first_exit_8700_20261226"
OUT = HERE / "results_8700/velocity"
DT = .02
KEYS = ["pan", "lift", "elbow", "wrist_1", "wrist_2", "wrist_3",
        "vx", "vy", "vz", "wx", "wy", "wz", "speed", "angular_speed", "peak_axis",
        "abs_pan", "abs_lift", "abs_elbow", "abs_wrist_1", "abs_wrist_2", "abs_wrist_3"]


def read():
    with (OUT.parent / "per_scene.csv").open() as f:
        baseline = {r["scene_id"]: r for r in csv.DictReader(f) if r["success"] == "1"}
    assert len(baseline) == 2798
    scenes, audit = [], []
    for j in range(0, 3240, 1080):
        name = f"batch_{j:04d}.npz"
        with np.load(RAW/"velocity"/name) as a, np.load(RAW/"round1"/name) as origin:
            for key in ("scene_id","ids","active","region","initial","joints","camera"):
                np.testing.assert_array_equal(a[key],origin[key])
            assert a["valid"].all() and a["dt"] == DT
            sid, done, touch, hits = a["scene_id"], a["done"], a["pads"], a["overlap"] == 0
            bounds, region, goal, gate, height = (a[k] for k in ("bounds","region","goal","gate","height"))
            # The base link is fixed and rotated by 180 degrees about world Z.
            bq = a["base_quat_w"]
            assert np.max(np.abs(bq[...,:3])) < 1e-6 and np.min(np.abs(bq[...,3])) > .999999
            twist = a["wrist_twist_w"].astype(float) * [-1,-1,1,-1,-1,1]
            qd = a["qd"].astype(float)
            assert np.isfinite(twist).all() and np.isfinite(qd).all()
            nv, nw = (np.linalg.norm(twist[...,sl],axis=-1) for sl in (slice(3),slice(3,6)))
            signal = np.concatenate((qd, twist, nv[...,None], nw[...,None],
                                     abs(qd).max(-1,keepdims=True),abs(qd)),axis=-1)
            assert signal.shape == (400,1080,len(KEYS))
            # Cross-check position vs. recorded velocity on continuous, non-reset intervals.
            dp = np.diff(a["wrist_pose_w"][...,:3],axis=0) * [-1,-1,1]/DT
            dq = np.diff(a["q"],axis=0)/DT
            residual = np.linalg.norm(dp-twist[1:,:,:3],axis=-1)
            valid = ~done[:-1]
            print(name, "median position difference vs end-point velocity", np.median(residual[valid]),
                  "m/s, q",np.median(np.abs(dq-qd[1:])[valid]),"rad/s")
        for i, k in enumerate(sid):
            orig = baseline.get(k)
            if orig is None:
                continue
            r = dict(scene_id=k,blocker=orig["blocker"],difficulty=orig["difficulty"],
                     original_start_step=int(orig["winning_start_step"]),original_exit_step=int(orig["cutoff_step"]),
                     original_side=orig["exit_side"],group="no_replay_exit",replay_start_step=None,
                     replay_contact_step=None,replay_exit_step=None,replay_side=None,terminal_at_exit=None,
                     goal_at_exit=None,gate_at_exit=None,pads_at_exit=None,height_at_exit_mm=None,
                     approach_s=None,post_contact_s=None,exit_v_m_s=None,exit_omega_rad_s=None)
            audit.append(r)
            if not hits[:,i].any():
                continue
            e = int(hits[:,i].argmax())
            resets = np.flatnonzero(done[:e,i])
            s = int(resets[-1])+1 if resets.size else 0
            assert not done[s:e,i].any()
            pads = touch[s:e+1,i].copy()
            x = signal[s:e+1,i].copy()
            c = int(np.argmax(pads>0)) if pads.any() else None
            group = ("no_pad" if c is None else "same_step" if c == e-s else
                     "no_pre_contact" if c == 0 else "aligned")
            direction = side(bounds[e,i], region[i])
            r.update(group=group,replay_start_step=s+1,replay_contact_step=s+c+1 if c is not None else None,
                     replay_exit_step=e+1, replay_side=direction, terminal_at_exit=int(done[e,i]),
                     goal_at_exit=int(goal[e,i]),gate_at_exit=int(gate[e,i]),pads_at_exit=int(pads[-1]),
                     height_at_exit_mm=float(height[e,i])*1000,
                     approach_s=(c+1)*DT if c is not None else None,
                     post_contact_s=(e-s-c)*DT if c is not None else None,
                     exit_v_m_s=x[-1,12],exit_omega_rad_s=x[-1,13])
            scenes.append(dict(sid=str(k),blocker=r["blocker"],side=direction,difficulty=r["difficulty"],
                               start_step=s+1,contact=c,samples=x[:,:12],signals=x,pads=pads,row=r))
    return scenes,audit


def write_csv(name,rows):
    with (OUT/name).open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def export(scenes,audit):
    assert len({r["scene_id"] for r in audit})==2798
    write_csv("scene_pairing.csv",audit)
    with gzip.open(OUT/"velocities_50hz.csv.gz","wt",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["scene_id","step_8s","time_in_attempt_s","relative_contact_s","relative_exit_s",
                    "blocker_pads"]+[name+("_m_s" if name in ("vx","vy","vz","speed") else "_rad_s") for name in KEYS[:15]])
        for scene in scenes:
            x,c=scene["signals"],scene["contact"]
            for j,row in enumerate(x):
                w.writerow([scene["sid"],j+scene["start_step"],(j+1)/50,None if c is None else (j-c)/50,
                            (j+1-len(x))/50,scene["pads"][j],*row[:15]])


def aligned_signals(scenes):
    # Pick the nearest actual sample at each phase fraction. No temporal smoothing.
    steps = np.arange(41)/40
    phases, contact, exit_ = [], [], []
    for s in scenes:
        if s["row"]["group"] != "aligned":
            continue
        c,x=s["contact"],s["signals"]
        idx = np.rint(np.r_[steps[:-1]*c,c+steps*(len(x)-1-c)]).astype(int)
        assert (idx[[0,40,80]] == [0,c,len(x)-1]).all()
        phases.append(x[idx])
        # Same cohort at every point in the two physical-time plots.
        if c>=5 and len(x)-1-c>=5:
            contact.append(x[c-5:c+6])
            exit_.append(x[-6:])
    return np.stack(phases),np.stack(contact),np.stack(exit_)


def summarize(scenes,audit,arrays):
    rows=[]
    for name,x,times in zip(["phase","contact_ms","exit_ms"],arrays,
                            [np.linspace(-100,100,81),np.arange(-100,101,20),np.arange(-100,1,20)]):
        qq=np.percentile(x,[10,25,50,75,90],axis=0)
        for j,t in enumerate(times):
            for k,signal in enumerate(KEYS):
                rows.append(dict(alignment=name,time=t,n=len(x),signal=signal,**dict(zip(
                    ["p10","p25","median","p75","p90"],qq[:,j,k]))))
    write_csv("velocity_percentiles.csv",rows)
    aligned=[s for s in scenes if s["row"]["group"]=="aligned"]
    counts=Counter(r["group"] for r in audit)
    print(counts)
    p,c,e=arrays
    print("n",len(p),len(c),len(e))
    print("phase first, midway approach, contact, midway transport, exit")
    print(np.round(np.median(p[:,::20],0),3))
    print("time contact v,w,peak",np.round(np.median(c[:,:,12:15],0),3))
    print("time exit v,w,peak",np.round(np.median(e[:,:,12:15],0),3))
    d=e[:,-1,12]-e[:,0,12]
    timed=[s for s in aligned if s["contact"]>=5 and len(s["samples"])-1-s["contact"]>=5]
    assert len(timed)==len(e)
    checks=[]
    for group,condition in [
        ("all", lambda s: True),
        ("pad_each_last_100ms", lambda s: s["pads"][-6:].all()),
        ("pad_each_from_first_contact", lambda s: s["pads"][s["contact"]:].all()),
        ("gate_at_exit", lambda s: s["row"]["gate_at_exit"]),
        ("nonterminal", lambda s: not s["row"]["terminal_at_exit"]),
        ("same_start_exit_steps",lambda s:s["row"]["original_exit_step"]==s["row"]["replay_exit_step"]
         and s["row"]["original_start_step"]==s["row"]["replay_start_step"]),
        ("native_success",lambda s:s["row"]["goal_at_exit"]),
        ("other",lambda s:not s["row"]["goal_at_exit"]),
    ]:
        take=np.array([bool(condition(s)) for s in timed])
        checks.append(dict(group=group,n=int(take.sum()),faster=int((d[take]>0).sum()),
                           faster_pct=100*(d[take]>0).mean(),median_change_m_s=np.median(d[take]),
                           **{f"median_v_{t}ms":v for t,v in zip(range(-100,1,20),np.median(e[take,:,12],0))}))
    write_csv("exit_velocity_checks.csv",checks)
    summary=dict(groups=dict(counts),common=len(scenes),aligned=len(aligned),
                 contact_s=float(np.median([s["row"]["approach_s"] for s in aligned])),
                 transport_s=float(np.median([s["row"]["post_contact_s"] for s in aligned])),
                 timed=len(c),slower=int((d<0).sum()),median_change_m_s=float(np.median(d)),
                 terminal=sum(s["row"]["terminal_at_exit"] for s in aligned),
                 same_exit_step=sum(s["row"]["original_exit_step"]==s["row"]["replay_exit_step"] for s in aligned),
                 same_side=sum(s["row"]["original_side"]==s["side"] for s in aligned),
                 reset_before=sum(s["start_step"]>1 for s in aligned))
    print(summary)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

def figures(arrays,summary):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update({"font.family":"Liberation Sans","font.size":11,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.major.size":0,"ytick.major.size":0,
                         "xtick.color":"#425563","ytick.color":"#425563",
                         "text.color":"#152D3D","axes.labelcolor":"#31465A"})
    blue,orange,muted="#166696","#B64A1C","#526878"
    p,c,e=arrays
    q = np.percentile(p,[25,50,75],axis=0)
    x = np.linspace(-1,1,p.shape[1])
    joint_names=["Shoulder pan","Shoulder lift","Elbow","Wrist 1","Wrist 2","Wrist 3"]
    cart_names=["Linear speed","Angular speed","Linear velocity · X","Angular velocity · X",
                "Linear velocity · Y","Angular velocity · Y","Linear velocity · Z","Angular velocity · Z"]

    def make(nrows, title, caption, n, timed=False):
        fig,axs=plt.subplots(nrows,2,figsize=(11.5,2.1*nrows+2.15))
        h=fig.get_figheight()
        fig.subplots_adjust(left=.072,right=.971,bottom=.55/h,top=1-1.73/h,
                            wspace=.21,hspace=.56)
        fig.text(.043,1-.27/h,f"UR5e     /     BASE  8,700      •      {n:,} LAYOUTS      •      50 Hz",
                 size=10,weight="bold",color=blue)
        fig.text(.043,1-.63/h,title,size=23,weight="bold",family="Liberation Serif")
        fig.text(.043,1-.89/h,caption,size=11,color=muted)
        items=[Line2D([],[],color=blue,lw=2.6,label="Approach"),
               Line2D([],[],color=orange,lw=2.6,label="After first contact"),
               Patch(facecolor="#d5e1e7",label="Shading denotes the middle 50%")]
        if not timed and "joint" in title:
            items.append(Line2D([],[],color=muted,ls=(0,(4,3)),lw=1,label="Replay speed limit"))
        fig.legend(handles=items,loc="center left",bbox_to_anchor=(.043,1-1.18/h),
                   frameon=False,ncol=len(items),handlelength=1.8,borderaxespad=0,columnspacing=1.8,
                   fontsize=10)
        return fig,axs

    def draw(ax,xs,val,title,unit,limits=None,ylim=None,timed=None):
        ax.set_title(title+"  ("+unit+")",loc="left",weight="bold",size=12,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e3eaee",lw=.8)
        ax.set_xlim(xs[0],xs[-1])
        if ylim is None:
            a,b=val.min(),val.max()
            if a>=0:
                ylim=(0.,b*1.12)
            else:
                m=max(abs(a),abs(b))*1.06
                ylim=(-m,m)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
        if ylim[0]<0:
            ax.axhline(0,lw=.9,color="#9caeb8")
        if limits:
            for lim in limits:
                ax.axhline(lim,lw=1,color=muted,ls=(0,(4,3)))
        if timed=="exit":
            segs=[(xs<=0,orange)]
            ax.set_xticks(xs, [str(int(t)) if t else "Exit" for t in xs])
        else:
            segs=[(xs<=0,blue),(xs>=0,orange)]
            ax.axvline(0,color=muted,lw=.95,ls=(0,(2,2)))
            if timed=="contact":
                ax.set_xticks([-100,-60,-20,0,20,60,100],["−100","−60","−20","Contact","+20","+60","+100"])
            else:
                ax.set_xticks([-1,-.5,0,.5,1],["First step","50%","Contact","50%","Full exit"])
        for mask,col in segs:
            ax.fill_between(xs[mask],val[0,mask],val[2,mask],color=col,alpha=.16,lw=0)
            ax.plot(xs[mask],val[1,mask],lw=2.1,color=col,marker="o" if timed else None,ms=4)
        ax.plot(xs[-1],val[1,-1],"o",color=orange,ms=5,clip_on=False)
        if timed!="exit":
            ax.plot(0,val[1,xs==0][0],"o",markerfacecolor="white",markeredgewidth=1.6,
                    color="#253c4a",ms=5.3)
        ax.tick_params(axis="x",pad=6,labelsize=10)
        ticks=ax.get_xticklabels()
        ticks[0].set_ha("left")
        ticks[-1].set_ha("right")

    def save(fig,name):
        pdf.savefig(fig)
        fig.savefig(OUT/(name+".png"),dpi=320,facecolor="white")
        plt.close(fig)

    with PdfPages(OUT/"ur5e_velocity.pdf") as pdf:
        fig,axs=make(3,"Wrist motion at first contact and full exit",
              "Medians in real time. Each column uses the same layouts. The wrist origin is wrist_3_link.",len(c),True)
        for j,(z,t,label) in enumerate(((c,np.arange(-100,101,20),"contact"),(e,np.arange(-100,1,20),"exit"))):
            for i,(k,title,unit) in enumerate([(12,"Wrist linear speed","m/s"),(13,"Wrist angular speed","rad/s"),
                                               (14,"Fastest joint · absolute speed","rad/s")]):
                limits=(0,[2,6,6][i])
                draw(axs[i,j],t,np.percentile(z[:,:,k],[25,50,75],axis=0),title,unit,ylim=limits,timed=label)
                if i==2:
                    axs[i,j].set_xlabel(["Time from first contact (ms)","Time relative to full exit (ms)"][j],labelpad=6)
        save(fig,"event_time")
        caption=(f"Phase medians across layouts. Approach and transport are scaled separately "
                 f"(median durations {summary['contact_s']:.2f} s and {summary['transport_s']:.2f} s).")
        for signed in (False,True):
            fig,axs=make(3,"UR5e joint velocities" if signed else "UR5e joint speeds",caption,len(p))
            for ax,k in zip(axs.flat,[0,3,1,4,2,5]):
                limit=3.14 if k<3 else 6.28
                hi=3.5 if k<3 else 7
                draw(ax,x,q[:,:,k if signed else k+15],joint_names[k],"rad/s",
                     limits=[-limit,limit] if signed else [limit],ylim=(-hi if signed else 0,hi))
            save(fig,"joint_velocity" if signed else "joint_speed")
        fig,axs=make(4,"Wrist velocity in the robot base frame",caption,len(p))
        for i,(ax,k) in enumerate(zip(axs.flat,[12,13,6,9,7,10,8,11])):
            ylim=[(0,2),(0,6)][i] if i<2 else [(-1.6,1.6),(-4.5,4.5)][i%2]
            if q[:,:,k].min()<ylim[0] or q[:,:,k].max()>ylim[1]:
                ylim=None
            draw(ax,x,q[:,:,k],cart_names[i],["m/s","rad/s"][i%2],ylim=ylim)
        save(fig,"wrist_velocity")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    scenes,audit=read()
    arrays=aligned_signals(scenes)
    stats=summarize(scenes,audit,arrays)
    figures(arrays,stats)
    export(scenes,audit)
    from velocity_viewer import write_viewer
    write_viewer(OUT/"scene_velocity.html",scenes)

