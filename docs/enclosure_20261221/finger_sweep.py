"""Geometric test of incentives at fixed wrist/OBB/other joints. No dynamics."""
import csv
import json
import h5py
import numpy as np

from compare import OUT, overlap, pad_offsets, rotate, check
from wrap_enclosure import ROOT
from alignment_near import FINGERS, HERE, flex, metrics, read

DT = .02
TIMES = np.arange(-100, 200, 20)
REF = 284.3489525779783   # Same recorded 95th percentile used by compare.py.
EPS = 1e-7


def write(name, rows):
    with (OUT/name).open("w",newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def measure(points, normals, center, inverse, half):
    align, _, d = metrics(points,normals,center,inverse,half)
    xyz = 1e3 * rotate(inverse, points-center)
    size = 1e3 * half[:,0]
    gap = (np.abs(xyz[:,5:])-size[:,None,:]).max(-1)
    hand, shared = np.array([overlap(x, y) for x,y in zip(xyz,size)]).T
    assert np.all(hand>0)
    return dict(H=hand,I=shared,A=shared/hand,
                B=np.minimum(1,shared/np.minimum(REF,8*size.prod(-1))),
                align=align.mean(1),dist=d,base=5*d+align.mean(1)),np.maximum(-gap,0)


def evaluate():
    stages = read(ROOT/'evaluation_discussion/stage_scene_comparisons.csv')
    pairs = read(HERE/'contact_pairs.csv')
    names = [f'right_{finger}_{joint}' for finger in FINGERS for joint in (1,2)]
    assert len(pairs)==187
    with (OUT/'contact.csv').open() as f:
        ref = {(r['recording'],r['scene'],int(r['step'])):r for r in csv.DictReader(f)}
    checks, max_err_mm = 0, 0.
    wins = read(ROOT/'evaluation_discussion/displacement_phase_scenes.csv')
    for rec in sorted({r[0] for r in pairs}):
        meta = json.loads((ROOT/rec/'metadata.json').read_text())
        assert meta['iteration']==88700 and meta['step_dt_s']==DT
        info=meta['telemetry']
        palm=info['robot_body_names'].index('right_plam_force_sensor')
        bi=[info['robot_body_names'].index(k) for k in names]
        ji=[info['robot_joint_names'].index(k+'_joint') for k in names]
        di,ai=[info['reward_term_names'].index(k) for k in ('blocker_distance','blocker_normal_alignment')]
        offsets=pad_offsets(tuple(info['tactile_pad_names']))
        with h5py.File(ROOT/rec/'telemetry.h5','r') as f:
            origin=int(f['scene_generation'][0])
            for key in pairs:
                if rec!=key[0]:
                    continue
                scene=key[1]
                onset=(int(scene)-origin)*meta['steps_per_scene']+round(float(stages[key]['first_contact_s'])/DT)-1
                sl=slice(onset-5,onset+10)
                assert (f['scene_generation'][sl]==int(scene)).all()
                assert (f['episode_index'][sl]==f['episode_index'][onset]).all()
                contacts=f['tactile_blocker_contact'][sl].astype(bool)
                assert not contacts[:5].any() and contacts[5].any()
                b,=np.flatnonzero(f['object_blocker'][onset])
                assert f['object_obb_valid'][sl,b].all()
                pose=f['tactile_pad_pose_w'][sl].astype(float)
                points=pose[:,:,:3]+rotate(pose[:,:,3:],offsets)
                normals=rotate(pose[:,:,3:],np.array([0.,0.,1.]))
                center=f['object_obb_center_w'][sl,b].astype(float)[:,None]
                inverse=f['object_obb_rotation_w'][sl,b].astype(float)[:,None]*[1.,-1.,-1.,-1.]
                half=abs(rotate(inverse,f['object_obb_corners_w'][sl,b].astype(float)-center)).max(1,keepdims=True)
                joints=f['robot_joint_position'][sl].astype(float)[:,ji].reshape(-1,4,2)
                bodies=f['robot_body_pose_w'][sl].astype(float)
                links=bodies[:,bi].reshape(-1,4,2,7)
                # Reconstruct the next observed finger positions in the palm frame.
                p=bodies[:,palm:palm+1]
                iq=p[:,:,3:]*[1.,-1.,-1.,-1.]
                pred,_=flex(points[:-1],normals[:-1],links[:-1],np.diff(joints,axis=0))
                error=rotate(iq[:-1],pred-p[:-1,:,:3])-rotate(iq[1:],points[1:]-p[1:,:,:3])
                max_err_mm=max(max_err_mm,1e3*np.linalg.norm(error[:,5:],axis=-1).max())
                assert max_err_mm<.01
                original,pen = measure(points,normals,center,inverse,half)
                rewards=f['reward_contributions'][sl].astype(float)
                if key in wins:
                    start=(int(scene)-origin)*meta['steps_per_scene']+int(wins[key]['episode_start_frame'])
                    for i in np.flatnonzero(contacts.any(1)):
                        k=(rec,scene,sl.start+i-start)
                        if k in ref:
                            assert abs(float(ref[k]['hand_cm3'])-original['H'][i])<1e-4
                            assert abs(float(ref[k]['intersection_cm3'])-original['I'][i])<1e-4
                            checks+=1
                shift=np.array([.1, .10843])
                for direction,sign in [('open',-1),('curl',1)]:
                    target=joints+sign*shift
                    valid=((target>=-EPS)&(target<=[1.4381+EPS,1.476374+EPS])).all((1,2))
                    if not valid.any():
                        continue
                    v=np.flatnonzero(valid)
                    alt,n=flex(points[v],normals[v],links[v],np.broadcast_to(sign*shift,joints[v].shape))
                    assert np.array_equal(alt[:,:5],points[v,:5])
                    changed,cp = measure(alt,n,center[v],inverse[v],half[v])
                    for j,i in enumerate(v):
                        row=dict(recording=rec,scene=scene,asset=pairs[key]['asset'],direction=direction,
                                 ms=TIMES[i],n=contacts[i].sum(),thumb=int(contacts[i,1:5].any()),
                                 interior_change_mm=np.max(cp[j]-pen[i]),
                                 clean=int(max(cp[j].max(),pen[i].max())<1e-6),
                                 err_align=abs(rewards[i,ai]/DT-original['align'][i]),
                                 err_dist=abs(rewards[i,di]/(.1)-original['dist'][i]))
                        for name in original:
                            row[name]=original[name][i]
                            row['delta_'+name]=changed[name][j]-original[name][i]
                        yield row
    print('Compared intersections with saved contact data',checks,'max FK error mm',max_err_mm)


def aggregate(rows):
    results=[]
    for direction in ('open','curl'):
        for span,lo,hi in [('pre',-100,0),('last',-20,0),('first',0,20),('post',0,200)]:
            for clean in [False,True]:
                groups={}
                for r in rows:
                    if r['direction']==direction and lo<=r['ms']<hi and (not clean or r['clean']):
                        groups.setdefault((r['recording'],r['scene']),[]).append(r)
                for g in groups.values():
                    if len(g)!=(hi-lo)//20:
                        continue
                    row={k:g[0][k] for k in ('recording','scene','asset','direction')}
                    row.update(span=span,clean_only=int(clean))
                    for k in ('H','I','A','B','align','dist','base'):
                        for prefix in ('','delta_'):
                            row[prefix+k]=np.mean([x[prefix+k] for x in g])
                    results.append(row)
    return results


if __name__=='__main__':
    check()
    rows=list(evaluate())
    write('finger_changes.csv',rows)
    groups=aggregate(rows)
    write('finger_windows.csv',groups)
    print('MAE',*[np.mean([r['err_'+k] for r in rows]) for k in ['align','dist']])
    for direction in ('open','curl'):
        for span in ('pre','last','first','post'):
            for clean in (0,1):
                g=[x for x in groups if (x['direction'],x['span'],x['clean_only'])==(direction,span,clean)]
                if not g:
                    continue
                print(direction, span, clean, len(g), end=' ')
                for key in ('H','A','B','align','base'):
                    a=np.array([x['delta_'+key] for x in g])
                    print(key,(a>EPS).sum(),(abs(a)<=EPS).sum(),(a<-EPS).sum(),round(float(np.mean(a)),4),end=' | ')
                print()
