"""Replay graded pad weights offline. No learning settings are modified."""
import json

import h5py
import numpy as np

from assess_wrap import ROOT, read, save
from inner_digit_bonus import inner_count
stages=read(ROOT/"evaluation_discussion/stage_scene_comparisons.csv")
masks={'tip':[4,7,10,13,16],'distal':[3,6,9,12,15],'thumb2':[2],'proximal':[1,5,8,11,14],'palm':[0]}
points=np.array([1.5,1.25,1.125,1,0]+4*[1.25,1,0])
data=[]
for rec in sorted({k[0] for k in stages}):
 meta=json.loads((ROOT/rec/"metadata.json").read_text())
 assert meta["iteration"]==88700 and meta["steps_per_scene"]==400 and meta["step_dt_s"]==.02
 assert meta["telemetry"]["tactile_pad_names"] == ["right_plam_force_sensor"] + [
     f"right_{name}_force_sensor_{i}" for name in ("thumb","index","middle","ring","little")
     for i in range(1,5 if name=="thumb" else 4)]
 with h5py.File(ROOT/rec/"telemetry.h5","r") as f:
  first=int(f["scene_generation"][0])
  for (r,s),row in stages.items():
   if rec!=r: continue
   start=(int(s)-first)*400
   sl=slice(start,start+400)
   assert f["tactile_blocker_valid"][sl].all() and (f["scene_generation"][sl]==int(s)).all()
   pads=f["tactile_blocker_contact"][sl].astype(bool)
   episode=f["episode_index"][sl]
   prev=np.vstack((np.zeros((1,17),bool),pads[:-1]))
   prev[np.r_[True,episode[1:]!=episode[:-1]]]=False
   held=prev&pads
   h=inner_count(prev,pads)
   w=held*points
   score=w[:,0]+sum(w[:,i:j].max(1) for i,j in [(1,4),(5,7),(8,10),(11,13),(14,16)])
   assert (score>=h).all() and (score<=1.5*held.sum(1)).all()
   t=np.arange(400)
   if row["success"]=="True":
    a=int(row["arrival_frame"])
    cuts={"success":t<=a,"after":(t>a)&(episode==episode[a])}
   else:cuts={"failure":t>=0}
   for scope,m in cuts.items():
    if not m.any():continue
    data.append(dict(recording=r,scene=s,seed=row["seed"],scope=scope,asset=row["object"],contact=pads[m].any(1).sum(),**{k:held[m][:,v].any(1).sum() for k,v in masks.items()},inner_count=h[m].sum(),score=score[m].sum(),palm_bonus=.02*w[m,0].sum()))
save("graded_pads.csv",data)
for mode in ["success","failure","after"]:
 g=[r for r in data if r['scope']==mode]
 print(mode,len(g),{k:(float(sum(r[k] for r in g)),int(sum(r[k]>0 for r in g))) for k in list(g[0])[5:]})
