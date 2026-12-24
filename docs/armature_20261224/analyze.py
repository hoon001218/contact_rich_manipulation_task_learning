"""Summarize pre-reset data from paired probe runs. No simulator needed."""
from pathlib import Path
import argparse
import csv
import os
import json

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path(__file__).resolve().parent
logs = Path(os.environ.get('ARMATURE_LOG_ROOT', '/tmp/contact_ur5e_armature_20261224'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--num_envs', type=int, default=512)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--iterations', type=int, default=8)
args = parser.parse_args()
suffix = f'{args.seed}_{args.num_envs}'
def write(name, rows):
    with (root / f'{name}_{suffix}.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def read_events(folder):
    file=max(folder.glob('*/events.out.tfevents.*'),key=lambda p:p.stat().st_mtime)
    events=EventAccumulator(str(file), size_guidance={'scalars':0}).Reload()
    return {k:{e.step:e.value for e in events.Scalars(k)}
            for k in ('Episode_Termination/hand_velocity','Train/mean_episode_length')}

iters, joints, summary, episodes = [], [], [], []
paired = {}
for mode in ('zero','proposed'):
    tag = f'{mode}_{suffix}'
    info = json.loads((root/f'{tag}.json').read_text())
    tb = read_events(logs/tag)
    batch = np.stack([np.load(logs/f'{tag}_{k+1:03}.npz')['frames'] for k in range(args.iterations)])
    n,dt=info['rollout'],info['dt']
    assert batch.shape[:3]==(args.iterations,n,args.num_envs)
    vel = np.abs(batch[...,:6])
    speed = vel.max(axis=-1)
    term = batch[...,21:].astype(bool)
    hv = term[...,info['terms'].index('hand_velocity')]
    done = batch[...,20].astype(bool)
    assert np.array_equal(hv,speed>info['max_velocity'])
    assert np.array_equal(done,term.any(axis=-1))
    paired[mode]=dict(np.load(logs/f'{tag}_initial.npz'), action=batch[0,0,:,6:18], clock=batch[0,0,:,19])
    last_speed = np.zeros(args.num_envs, dtype=bool)
    for k in range(args.iterations):
        # TerminationManager stores the result of the most recent completed
        # episode per env. RSL-RL averages these values over the rollout.
        snapshots = []
        for ended, over in zip(done[k], hv[k]):
            last_speed[ended] = over[ended]
            snapshots.append(last_speed.mean())
        row=dict(mode=mode,iteration=k,steps=hv[k].size,finished=done[k].sum(),
                 **dict(zip(info['terms'],term[k].sum(axis=(0,1)))),
                 overspeed_per_1000=1000*hv[k].mean(),
                 overspeed_per_done=hv[k].sum()/max(done[k].sum(),1),
                 blocker_contact_steps=(batch[k,:,:,18]>0).sum(),
                 median_max_rad_s=np.median(speed[k]),p95_max_rad_s=np.quantile(speed[k],.95),
                 tb_hand_velocity=tb['Episode_Termination/hand_velocity'].get(k),
                 last_termination_avg=np.mean(snapshots),
                 tb_episode_length=tb['Train/mean_episode_length'].get(k))
        for i,axis in enumerate(('Fx','Fy','Fz','Tx','Ty','Tz')):
            row[f'{axis}_raw_mean']=batch[k,:,:,6+i].mean(dtype=float)
            row[f'{axis}_raw_std']=batch[k,:,:,6+i].std(dtype=float)
        for i,name in enumerate(info['joints']):
            row[f'{name}_peak_count']=int(((vel[k].argmax(-1)==i)&hv[k]).sum())
        iters.append(row)
        print(mode,k, row['hand_velocity'],row['finished'], round(row['overspeed_per_1000'],2),
              row['tb_hand_velocity'],row['tb_episode_length'])
    # Only the first episode per environment, right-censored after one rollout.
    first_done=np.where(done[0].any(axis=0), done[0].argmax(axis=0),n)
    env=np.arange(args.num_envs)
    end=np.minimum(first_done,n-1)
    first_hv=(first_done<n)&hv[0,end,env]
    for j in range(args.num_envs):
        reasons='|'.join(np.array(info['terms'])[term[0,end[j],j]])
        episodes.append(dict(mode=mode,env_id=j,start_clock_steps=int(batch[0,0,j,19]-1),
                             observed_steps=end[j]+1,first_termination=reasons or 'censored',
                             first_step_max_rad_s=speed[0,0,j],end_max_rad_s=speed[0,end[j],j],
                             first_step_peak_joint=info['joints'][vel[0,0,j].argmax()],
                             first_step_Tz_raw=batch[0,0,j,11]))
    for i,name in enumerate(info['joints']):
        v=vel[0,0,:,i]
        joints.append(dict(mode=mode,joint=name,first_step_median=np.median(v),first_step_p95=np.quantile(v,.95),
                           first_step_over=(v>1).sum(),first_step_fastest_over=((vel[0,0].argmax(-1)==i)&hv[0,0]).sum(),
                           first_rollout_over=(vel[0,:,:,i]>1).sum(),all_over=(vel[...,i]>1).sum(),
                           all_fastest_over=((vel.argmax(-1)==i)&hv).sum()))
    # Count actual completed episode lengths between two reset events. PPO
    # randomizes the starting clock, so omit the first episode per env here.
    boundaries=done.reshape(-1,args.num_envs)
    lengths=np.concatenate([np.diff(np.flatnonzero(e)) for e in boundaries.T])
    st=dict(mode=mode, first_median_rad_s=np.median(speed[0,0]),first_p95_rad_s=np.quantile(speed[0,0],.95),
            **{f'first_episode_over_by_{m}':((first_done<m)&first_hv).sum() for m in (1,5,10,20,n)},
            first_episode_other=((first_done<n)&~first_hv).sum(),
            first_episode_still_running=(first_done==n).sum(),
            first_episode_median_observed_steps=np.median(end+1),
            total_steps=hv.size, finished=done.sum(), over=hv.sum(), over_per_1000=hv.mean()*1000,
            over_per_done=hv.sum()/done.sum(),mean_steps_per_end=hv.size/done.sum(),
            complete_episodes=len(lengths),median_steps_complete=np.median(lengths),mean_steps_complete=np.mean(lengths),
            blocker_contact_steps=(batch[...,18]>0).sum())
    print(st)
    summary.append(st)
diff={}
for key,value in paired['zero'].items():
    other=paired['proposed'][key]
    diff[key] = dict(max_diff=float(np.abs(value-other).max()), identical=bool(np.array_equal(value,other)))
print('Initial condition comparison', diff)
(root/f'paired_{suffix}.json').write_text(json.dumps(diff,indent=2)+'\n')
for name, rows in [('rollouts',iters), ('joints',joints), ('summary',summary), ('first_episodes',episodes)]:
    write(name, rows)
