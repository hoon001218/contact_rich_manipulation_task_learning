"""Reconstruct wrap postures across full QC recordings. No movement/success predicates."""
import csv
import gzip
import json
from itertools import groupby

import h5py
import numpy as np

from single_wrap import OUT, ROOT, SECOND, REVIEW, read, TIP, INNER
from compare import rotate, pad_offsets, overlap
from check_center_enclosure import measure


def streak(mask, episode):
    """Number of consecutive 50 Hz pose samples, confined to one episode."""
    edge = np.r_[0, 1+np.flatnonzero((mask[1:]!=mask[:-1]) | (episode[1:]!=episode[:-1])),len(mask)]
    size = np.diff(edge)
    return np.repeat(size,size)*mask


def process(root, analysis):
    scenes = read(analysis/'evaluation_discussion/stage_scene_comparisons.csv')
    for recording,keys in groupby(sorted(scenes),key=lambda k:k[0]):
        source = root/recording
        m=json.loads((source/'metadata.json').read_text())
        telemetry=m['telemetry']
        assert (m['step_dt_s'],m['steps_per_scene'],telemetry['tactile_threshold_N'])==(.02,400,.01)
        names=telemetry['tactile_pad_names']
        assert [i for i,n in enumerate(names) if n.endswith('_4' if 'thumb' in n else '_3')]==TIP
        digit=np.array([n.split('_')[1] for n in names])
        i,j=np.triu_indices(17,1)
        use=(digit[i]!=digit[j]) & (np.isin(i,INNER)|np.isin(j,INNER))
        i,j=i[use],j[use]
        flex_ids=[telemetry['robot_joint_names'].index(f'right_{d}_{k}_joint')
                  for d in ('index','middle','ring','little') for k in (1,2)]
        with h5py.File(source/'telemetry.h5') as f:
            base=int(f['scene_generation'][0])
            for key in keys:
                info=scenes[key]
                scene=int(key[1])
                start=(scene-base)*400
                sl=slice(start,start+400)
                assert (f['scene_generation'][sl]==scene).all()
                assert (f['scene_frame_index'][sl]==np.arange(400)).all()
                episode=f['episode_index'][sl]
                b,=np.flatnonzero(f['object_blocker'][start])
                assert f['object_blocker'][sl,b].all()
                assert telemetry['object_names'][b].split('_copy_')[0]==info['object']
                valid=f['object_obb_valid'][sl,b] & f['tactile_blocker_valid'][sl].all(1)
                assert valid.all()
                pose=f['tactile_pad_pose_w'][sl].astype(float)
                points=pose[:,:,:3]+rotate(pose[:,:,3:],pad_offsets(tuple(names)))
                center=f['object_obb_center_w'][sl,b,:].astype(float)
                # Geometry-only label. No tactile, enclosure, reward or displacement thresholds.
                metric,_=measure(points,center)
                inside=metric<=1.+1.e-9
                length=streak(inside,episode)
                # Separate mechanical cross-check used only for interpreting posture.
                xy=f['tactile_blocker_force_w'][sl,:,:2].astype(float)
                mag=np.linalg.norm(xy,axis=2)
                u=xy/np.maximum(mag[:,:,None],1.e-12)
                strength=np.minimum(mag[:,i],mag[:,j])
                cos=(u[:,i]*u[:,j]).sum(2)
                multi=((strength>=.1)&(cos<=.5)).any(1)
                opposite=((strength>=.1)&(cos<=-.5)).any(1)
                support=streak(multi,episode)
                inv=f['object_obb_rotation_w'][sl,b,:].astype(float)[:,None]*[1.,-1.,-1.,-1.]
                half=1000*abs(rotate(inv,f['object_obb_corners_w'][sl,b].astype(float)-center[:,None])).max(1)
                local=1000*rotate(inv,points-center[:,None])
                q=f['robot_joint_position'][sl][:,flex_ids].astype(float).reshape(-1,4,2).sum(2)
                contact=f['tactile_blocker_contact'][sl].astype(bool)
                assert (f['tactile_blocker_collection_index'][sl][contact]==b).all()
                count=contact.sum(1)
                tip_n=contact[:,TIP].sum(1)
                for t in np.flatnonzero(inside|multi):
                    hull,intersect=overlap(local[t],half[t])
                    yield dict(model=m['iteration'],recording=recording,seed=info['seed'],scene=scene,
                               asset=info['object'],frame=t,episode=episode[t],step=f['episode_step'][start+t],
                               center_in=int(inside[t]),center_run=length[t],support=int(multi[t]),
                               support_run=support[t],opposed=int(opposite[t]),mean_curl=q[t].mean(),
                               n=count[t],tips=tip_n[t],effective=int(count[t]-tip_n[t]+int(tip_n[t]>0)),
                               enclosure=intersect/hull,hand_cm3=hull)


if __name__=='__main__':
    rows=list(process(ROOT,ROOT))+list(process(SECOND,REVIEW))
    with gzip.open(OUT / 'wrap_pose_frames.csv.gz', 'wt', newline='') as f:
        table = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        table.writeheader()
        table.writerows(rows)
    print(len(rows))
