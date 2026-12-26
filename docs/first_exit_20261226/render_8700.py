"""Render the measured pose sequence, without advancing physics or rescoring."""
import evaluate as ev

import csv
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import torch
from PIL import Image, ImageDraw
from pxr import Gf, UsdGeom
import omni.replicator.core as rep

sys.path.insert(0,str(ev.ROOT/'src/contact_manipulation_symmetric/scripts'))
from multiview_cameras import MultiViewCameras, _draw_role_boxes

SOURCE = ev.ROOT / "outputs/first_exit_8700_20261226"
FILM = SOURCE/"film"


def render(env, policy, frozen, recorder):
    raw=env.unwrapped
    out=ev.args.output
    robot=raw.scene['robot']
    objects=raw.scene['object_collection']
    shelf=raw.scene['shelf']
    origins=raw.scene.env_origins
    orig=origins.cpu().numpy()
    roles=['target','blocker']
    names=(FILM/'selection.txt').read_text().split()
    if raw.num_envs == 1:
        names = ['T0224']
    pick=list(range(len(names)))
    assert raw.num_envs == len(names) and ev.args.enable_cameras
    tbl, playback = [], []
    with (ev.HERE/'results_8700/per_scene.csv').open() as file:
        catalog={r['scene_id']:r for r in csv.DictReader(file)}
    states=np.load(FILM/'states.npy',mmap_mode='r')
    joint_count=len(robot.joint_names)
    m=joint_count+len(objects.object_names)*7
    with np.load(FILM/'poses.npz') as tr, np.load(SOURCE/'round1/batch_0000.npz') as src:
        assert list(tr['joint_names'])==list(robot.joint_names)
        assert list(tr['body_names'])==list(robot.body_names)
        assert list(tr['object_names'])==list(objects.object_names)
        box=tr['boxes']
        error=1000*np.maximum(tr['errors_m'],tr['corners_error_m'])
        match=(error<1)&tr['same_exit']&tr['same_done']
        ctr=np.concatenate((src['initial'][None],src['centers']),0)
        done=src['done']
        for i,key in enumerate(names):
            j=list(tr['scene_id']).index(key)
            info=catalog[key]
            assert int(info['resets_before_cutoff'])==0
            hit=int(info['cutoff_step'])
            valid=np.flatnonzero(~match[:,j])
            n=min(int(valid[0]) if valid.size else 400, int(np.flatnonzero(done[:,j])[0])+1 if done[:,j].any() else 400)
            assert n>=hit,(key,n,hit)
            assert (tr['same_pads'][:hit,j]).all(),key
            seq=states[:n+1,j].copy()
            folder=out/key
            folder.mkdir(exist_ok=True)
            meta=dict(scene_id=key, frames=n, cutoff=hit, success=int(info['success']),
                      max_error_mm=float(error[:n,j].max()),cutoff_error_mm=float(error[:hit,j].max()),
                      last_term='|'.join(src['term_names'][src['term'][n-1,j]]))
            (folder/'match.json').write_text(json.dumps(meta,indent=2))
            ev.log("PLAYBACK",meta)
            tbl.append(dict(folder=folder,tag=key,first_exit=hit-1 if meta["success"] else 18,
                            region=tr['region'][j],frames=n,ctr=ctr[:n+1,j],boxes=box[:n,j]+orig[i],
                            links=seq[:,m:-7].reshape(n+1,-1,7)))
            playback.append(seq)
    nmax=max(r['frames'] for r in tbl)
    replay=torch.as_tensor(np.stack([np.pad(row,((0,nmax+1-len(row)),(0,0)),mode='edge') for row in playback],1),device=raw.device)
    def restore(k):
        row=replay[k]
        q=row[:,:joint_count].contiguous()
        ob=row[:,joint_count:m].reshape(len(pick),-1,7).clone()
        ob[:,:,:3]+=origins[:,None]
        sh=row[:,-7:].clone()
        sh[:,:3]+=origins
        robot.write_joint_position_to_sim(q)
        objects.write_object_link_pose_to_sim(ob)
        shelf.write_root_link_pose_to_sim(sh)
    def choose_view(r):
        if r['tag']=='T0224':
            # The wrist moves well below the shelf in this missed approach.
            return np.array([.46,-1.92,1.64]),np.array([-.25,0.,1.00])
        # Select a front oblique view whose sightline avoids wrist links.
        start=r['ctr'][0,1]
        ix=r['first_exit']+1
        end=r['ctr'][ix,1]
        aim=np.array([np.clip((start[0]+end[0])/2+.03,-.691,-.557), (start[1]+end[1])*.5,1.187])
        k0=max(1,min(ix//3,45))
        end_view=min(len(r['ctr']),ix+18)
        obj=r['ctr'][k0:end_view,1]
        arm=r['links'][k0:end_view,4:10,:3]
        choices=[]
        for side in [-1,1]:
            for off in [.36,.48,.58]:
                eye=np.array([-.049,aim[1]*.72+side*off,1.422])
                ray=obj-eye
                t=np.einsum('tji,ti->tj',arm-eye,ray)/np.sum(ray**2,1)[:,None]
                dist=np.linalg.norm(arm-eye-ray[:,None]*t[...,None],axis=-1)
                mask=(t<.98)&(t>0)
                occ=np.max(np.where(mask,np.clip((.118-dist)/.1,0,1),0),1)
                vec=aim-eye
                front=vec/np.linalg.norm(vec)
                hor=np.cross(front,[0,0,1.]); hor/=np.linalg.norm(hor)
                up=np.cross(hor,front)
                rel=(obj-eye)
                dep=np.maximum(.15,rel@front)
                edge=np.maximum(abs(rel@hor)/(dep*.46),abs(rel@up)/(dep*.259))
                cost=.33*np.mean(occ)+.67*np.mean(occ[:ix-k0+1])+np.mean(np.maximum(edge-.70,0))*2
                choices.append((cost,side,off,eye))
        eye=min(choices,key=lambda c:c[0])[3]
        return eye,aim

    class ViewSet(MultiViewCameras):
        def __init__(self):
            self.env=raw
            self._stage=raw.sim.stage
            self._root="/World/Play_"+uuid.uuid4().hex[:8]
            self._closed=False
            self._scene=None
            self._scenes=[]
            self._writers=[]
            self._warmup_renders=0
            self._products,self._annotators,self._camera_params,self._views=[],[],[],[]
            self.resolution=(960,540)
            width,height=self.resolution
            self.VIEW_NAMES=[]
            UsdGeom.Xform.Define(self._stage,self._root)
            rules=raw.spawn_rules
            mid_x=sum(rules.x_range)/2+0.052
            mid_y=sum(rules.y_range)/2
            z=rules.shelf_top
            for i in pick:
                origin=Gf.Vec3d(*orig[i].tolist())
                top_width=1.19*max(rules.y_range[1]-rules.y_range[0],(rules.x_range[1]-rules.x_range[0])*width/height)
                for view in ("top","close"):
                    tag=f"e{i:03d}_{view}"
                    self.VIEW_NAMES.append(tag)
                    path=f"{self._root}/{tag}"
                    cam=UsdGeom.Camera.Define(self._stage,path)
                    if view=="top":
                        eye=origin+Gf.Vec3d(mid_x,mid_y,rules.ceiling-0.005)
                        aim=origin+Gf.Vec3d(mid_x,mid_y,z)
                        up=Gf.Vec3d(-1,0,0)
                        cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
                        cam.CreateHorizontalApertureAttr(top_width*10.)
                        cam.CreateVerticalApertureAttr(top_width*height/width*10.)
                        cam.CreateClippingRangeAttr(Gf.Vec2f(0.0001,rules.ceiling-z+0.1))
                    else:
                        eye0,aim0=choose_view(tbl[i])
                        eye=origin+Gf.Vec3d(*eye0.tolist())
                        aim=origin+Gf.Vec3d(*aim0.tolist())
                        up=Gf.Vec3d(0,0,1)
                        cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
                        cam.CreateFocalLengthAttr(26.0)
                        cam.CreateHorizontalApertureAttr(24.0)
                        cam.CreateVerticalApertureAttr(24.0*height/width)
                        cam.CreateClippingRangeAttr(Gf.Vec2f(0.015,3.25))
                    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,aim,up).GetInverse())
                    product=rep.create.render_product(path,resolution=self.resolution)
                    self._products.append(product)
                    key=product if isinstance(product,str) else product.path
                    rgb=rep.AnnotatorRegistry.get_annotator("rgb",device="cpu")
                    self._annotators.append(rgb)
                    rgb.attach([key])
                    pars=rep.AnnotatorRegistry.get_annotator("CameraParams")
                    self._camera_params.append(pars)
                    pars.attach([key])
                    self._views.append(dict(env_id=i,name=view,clipping_range=list(cam.GetClippingRangeAttr().Get())))

    def mark_bounds(pic,region,cal,origin):
        view,projection,_=cal
        h,w=pic.shape[:2]
        image=Image.fromarray(pic)
        draw=ImageDraw.Draw(image)
        for y in region[2:4]:
            pts=np.array([[region[0],y,raw.spawn_rules.shelf_top],[region[1],y,raw.spawn_rules.shelf_top]])+origin
            clip=np.column_stack((pts,np.ones(2)))@view@projection
            uv=(clip[:,:2]/clip[:,3:4]*[.5,-.5]+.5)*[w-1,h-1]
            x=int(round(uv[0,0]))
            a,b=sorted(int(round(v)) for v in uv[:,1])
            for j in range(a,b,16):
                draw.line((x,j,x,min(j+9,b)),fill=(40,34,28),width=4)
                draw.line((x,j,x,min(j+9,b)),fill=(255,212,94),width=2)
        return np.array(image)

    first=next((k for k in range(1,nmax+1) if any(k<=r['frames'] and not (r['folder']/f'{k:03d}.jpg').is_file() for r in tbl)),nmax+1)
    restore(max(first-12,0))
    with ViewSet() as cameras:
        cameras.warmup()
        (out/'camera.json').write_text(json.dumps(cameras._views,indent=2))
        for step in range(max(1,first-10),nmax+1):
            restore(step)
            raw.sim.render()
            if step<first:
                continue
            real=robot.data.body_link_pose_w
            ref_links=replay[step,:,m:-7].reshape(len(pick),-1,7)
            err=((real[:,:,:3]-origins[:,None])-ref_links[:,:,:3]).norm(dim=-1).max().item()*1000
            if step==first or step%20==0:
                ev.log('RENDER',step,'link error mm',err)
            assert err < .2,err
            for i,r in enumerate(tbl):
                if step>r['frames']:
                    continue
                def rgb(v):
                    return np.ascontiguousarray(np.asarray(cameras._annotators[v].get_data())[:,:,:3])
                cal=cameras._calibrations[2*i]
                top=mark_bounds(rgb(2*i),r['region'],cal,orig[i])
                top=_draw_role_boxes(top,dict(zip(roles,r['boxes'][step-1])),*cal)
                pair=np.hstack((top,rgb(2*i+1)))
                path=r['folder']/f'{step:03d}.jpg'
                tmp=path.with_suffix('.part')
                Image.fromarray(pair).save(tmp,format='JPEG',quality=97,subsampling=0)
                tmp.replace(path)
    ev.log("RENDER_DONE",names)


if __name__=="__main__":
    try:
        ev.main(capture_only=render)
    finally:
        ev.app.close()
