"""Compare simplified wrap gates on stored contact/reward samples, no policy execution."""
import json

import h5py
import numpy as np

from single_wrap import (DIGITS, INNER, OUT, REVIEW, ROOT, SECOND, TIP, contact_areas,
                         contact_vectors, intervals, read, write)
from compare import pad_offsets, overlap, rotate


def segments():
    for root, report in [(ROOT, ROOT), (SECOND, REVIEW)]:
        wins = read(report / "evaluation_discussion/displacement_phase_scenes.csv")
        early = read(OUT / "wrap_gate_early.csv") if root==ROOT else {}
        stages = read(report / "evaluation_discussion/stage_scene_comparisons.csv")
        for key,row in stages.items():
            rec = root/key[0]
            num = int(key[1])
            if key in wins:
                w = wins[key]
                yield rec, num, 'win', int(w['episode_start_frame']), int(w['arrival_frame'])+1
            if key in early:
                start = round(float(row['first_contact_s'])/.02)-1
                yield rec, num, 'early', start, start+10
    for checkpoint in (5000,30000,88700):
        for num in [53,54,55,84,98]:
            yield ROOT.parent / 'checkpoint_direction_20261212' / f'model_{checkpoint}',num,'matched',0,150


def conditions(pads, f, sl, names, resets, b):
    xy_min, cosine = contact_vectors(f,sl,pads,names)
    two = np.column_stack([pads[:,g].any(1) for g in DIGITS]).sum(1)>=2
    inside = pads[:,INNER].any(1)
    def held(mask):
        a = intervals(mask)
        a[resets] = False
        return a
    def pair(limit,angle):
        return (xy_min>=limit) & (cosine<=np.cos(np.deg2rad(angle)))
    support = pair(.1,60)
    yield 'previous',contact_areas(held(pads)) & held(support).any(1)
    yield 'inner',held(inside)
    yield 'two_inner_now',two & inside
    yield 'two_inner',held(two & inside)
    yield 'direction_now',support.any(1)
    yield 'direction',held(support.any(1))
    yield 'direction_low',held(pair(.01,60).any(1))
    yield 'direction_45',held(pair(.01,45).any(1))
    yield 'direction_30',held(pair(.01,30).any(1))
    # Adjacent joints on the same digit can also bend around a corner.
    xy = f['tactile_blocker_force_w'][sl,:,:2].astype(float)
    mag = np.linalg.norm(xy,axis=2)
    u = xy / np.maximum(mag[:,:,None],1e-10)
    i,j = np.triu_indices(17,1)
    keep = np.isin(i,INNER) | np.isin(j,INNER)
    i,j = i[keep], j[keep]
    ok = (mag >= .01) & pads
    facing = (u[:,i]*u[:,j]).sum(2) <= .5
    yield 'any_pair',held((facing & ok[:,i] & ok[:,j]).any(1))
    yield 'two_inner_held',held(inside) & (np.column_stack([held(pads)[:,g].any(1) for g in DIGITS]).sum(1)>=2)
    yield 'inner_two_pads',held(inside & (pads.sum(1)>=2))
    fill = hand_fill(pads, f, sl, names, b)
    yield 'fill20',held(fill>=.2)
    yield 'fill20_inner',held((fill>=.2) & inside)
    yield 'fill20_two_inner',held((fill>=.2) & inside & two)


def hand_fill(pads, f, sl, names, b):
    """Compute hull occupancy only at contact samples, sufficient for contact gates."""
    pose = f['tactile_pad_pose_w'][sl].astype(float)
    center = f['object_obb_center_w'][sl,b,:].astype(float)[:,None]
    inv = f['object_obb_rotation_w'][sl,b,:].astype(float)[:,None]*[1.,-1.,-1.,-1.]
    half = 1000*abs(rotate(inv,f['object_obb_corners_w'][sl,b].astype(float)-center)).max(1)
    local = 1000*rotate(inv,pose[:,:,:3]+rotate(pose[:,:,3:],pad_offsets(tuple(names)))-center)
    fill = np.zeros(len(pads))
    for t in np.flatnonzero(pads.any(1)):
        hull, common = overlap(local[t],half[t])
        fill[t] = common/hull
    return fill


def analyze(rules=conditions):
    from itertools import groupby
    for rec,group in groupby(sorted(segments()),key=lambda x:x[0]):
        m = json.loads((rec/'metadata.json').read_text())
        assert m['step_dt_s']==.02 and m['telemetry']['tactile_threshold_N']==.01
        names = m['telemetry']['tactile_pad_names']
        assert [i for i,n in enumerate(names) if n.endswith('_4' if 'thumb' in n else '_3')]==TIP
        ids = [m['telemetry']['reward_term_names'].index(k) for k in ['clearance','blocker_relocation']]
        with h5py.File(rec/'telemetry.h5') as f:
            gen = f['scene_generation'][:]
            for _,scene,scope,a,z in group:
                start = int(np.flatnonzero(gen==scene)[0])
                sl = slice(start+a,start+z)
                assert np.all(gen[sl]==scene) and f['tactile_blocker_valid'][sl].all()
                b, = np.flatnonzero(f['object_blocker'][start+a])
                assert f['object_obb_valid'][sl,b].all() and f['object_blocker'][sl,b].all()
                episodes = f['episode_index'][sl]
                resets = np.r_[True,episodes[1:]!=episodes[:-1]]
                if scope != 'matched':
                    assert resets.sum()==1
                pads = f['tactile_blocker_contact'][sl].astype(bool)
                assert (f['tactile_blocker_collection_index'][sl][pads]==b).all()
                start_pad = np.flatnonzero(pads.any(1))
                progress = f['reward_contributions'][sl].astype(float)[:,ids].clip(min=0.)
                pos = progress.any(1)
                x,c = contact_vectors(f,sl,pads,names)
                multi = ((x>=.1)&(c<=.5)).any(1)
                tip_only = (pads[:,TIP].sum(1)==pads.sum(1)) & pads.any(1)
                for tag,ok in rules(pads,f,sl,names,resets,b):
                    ix = np.flatnonzero(ok)
                    ratio = np.divide(progress[ok].sum(0),progress.sum(0),out=np.full(2,np.nan),where=progress.sum(0)>0)
                    yield dict(model=m['iteration'], recording=rec.name, scene=scene, scope=scope, rule=tag,
                               eligible=int(ok.any()), samples=int(ok.sum()), tip_only=int((tip_only&ok).sum()),
                               no_strong_pair=int((ok&~multi).sum()),first_delay_ms=(int(ix[0]-start_pad[0])*20 if ix.size else ''),
                               original_positive=int(pos.sum()),kept_positive=int((pos&ok).sum()),
                               clearance_ratio=ratio[0] if np.isfinite(ratio[0]) else '',
                               relocation_ratio=ratio[1] if np.isfinite(ratio[1]) else '')


def summary(rows):
    for model,scope,tag in sorted({(r['model'],r['scope'],r['rule']) for r in rows}):
        sel=[r for r in rows if (r['model'],r['scope'],r['rule'])==(model,scope,tag)]
        def values(k):
            return [r[k] for r in sel if r[k]!='']
        def fraction(k):
            return np.mean(values(k)) if values(k) else ''
        t=values('first_delay_ms')
        yield dict(model=model,scope=scope,rule=tag,n=len(sel),eligible=sum(values('eligible')),
                   steps=sum(values('samples')),tips_only=sum(values('tip_only')),
                   no_strong_pair=sum(values('no_strong_pair')),median_ms=np.median(t) if t else '',
                   positive_scenes=sum(x>0 for x in values('original_positive')),
                   kept_scenes=sum(x>0 for x in values('kept_positive')),
                   positive_steps=sum(values('original_positive')),kept_steps=sum(values('kept_positive')),
                   clearance_fraction=fraction('clearance_ratio'),relocation_fraction=fraction('relocation_ratio'))


def cup_example():
    """Check the 5k window that survives the contact-location-only criterion."""
    rec = ROOT.parent/'checkpoint_direction_20261212'/'model_5000'
    m = json.loads((rec/'metadata.json').read_text())
    names = m['telemetry']['tactile_pad_names']
    with h5py.File(rec/'telemetry.h5') as f:
        idx = np.flatnonzero(f['scene_generation'][:]==54)
        sl = slice(idx[0], idx[-1]+1)
        b, = np.flatnonzero(f['object_blocker'][sl.start])
        pads = f['tactile_blocker_contact'][sl].astype(bool)
        two = np.column_stack([pads[:,g].any(1) for g in DIGITS]).sum(1)>=2
        times = np.flatnonzero(two & pads[:,INNER].any(1))
        assert np.array_equal(times, np.arange(109,121))
        strength, cos = contact_vectors(f,sl,pads,names)
        angles = np.rad2deg(np.arccos(np.clip(np.where(strength >= .01,cos,1).min(1),-1,1)))
        xy = f['object_obb_center_w'][sl,b,:2].astype(float)
        for t in times:
            yield dict(frame=t,pads=' '.join(names[i] for i in np.flatnonzero(pads[t])),
                       max_angle_deg=angles[t], xy_displacement_from_frame109_mm=1000*np.linalg.norm(xy[t]-xy[times[0]]))


if __name__=='__main__':
    rows = list(analyze())
    sums = list(summary(rows))
    for it,scope,expected in [(88700,'win',2491),(86650,'win',437),(88700,'early',593)]:
        check, = [v for v in sums if v['model']==it and v['scope']==scope and v['rule']=='previous']
        assert check['steps']==expected, check
    write('simple_gate_summary.csv',sums)
    write('simple_gate_scenes.csv',rows)
    write('simple_gate_cup.csv',list(cup_example()))
