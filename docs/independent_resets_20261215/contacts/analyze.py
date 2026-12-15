"""Run from repository root after the physics, support and contact probes."""
from pathlib import Path
import csv
import json
from statistics import mean, stdev
from scipy.spatial.transform import Rotation
import numpy as np

D = Path(__file__).resolve().parent
RAW = Path('outputs/mustard_20261215')


def write(name, rows):
    with (D/name).open('w', newline='') as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def speeds():
    metrics, blocks = [], []
    for hulls in [32,8,4,1]:
        path = RAW/f'r1_{hulls}'
        assert 'PARK_DONE' in path.with_suffix('.log').read_text()
        rows = [json.loads(t) for t in path.with_suffix('.jsonl').read_text().splitlines()]
        for tag in ['initial','after']:
            src = np.load(path.with_suffix('.'+tag+'.npz'))
            ref = np.load(RAW/('r1_32.'+tag+'.npz'))
            for k in (src.files if tag=='initial' else ['slots','roles','seeds','access']):
                if k=='poses':
                    np.testing.assert_array_equal(src[k][...,:3], ref[k][...,:3])
                    np.testing.assert_allclose(src[k][...,3:], ref[k][...,3:], atol=2.5e-7, rtol=0)
                else:
                    np.testing.assert_array_equal(src[k], ref[k])
        def group(kind):
            return [r for r in rows if r['test']==kind]
        cfg, off = group('config')[0], group('offset')[0]
        assert cfg['n']==1024 and cfg['min_types']==4 and cfg['iteration']==15000
        assert cfg['pool_size']==40 and cfg['dt']==.005 and cfg['decimation']==4
        assert off['shape_counts'][-1]==hulls and abs(off['before_m'][0]-.005) < 1e-8
        assert not any(r.get('active_below_m',0) for r in rows)
        assert all(r['total_resets']==r['forced']*r['steps'] for r in group('run'))
        row = dict(hulls=hulls, pool_shapes_per_env=4*sum(off['shape_counts']),
                   used_mib=group('masks_after_resets')[0]['used_mib'])
        for metric,kind,reset in [('physics_ms','profile',None),('control_ms','run',0),('reset_ms','run',10)]:
            vals = [r['physics_ms' if kind=='profile' else 'control_ms'] for r in group(kind) if r.get('forced')==reset]
            assert len(vals)==6
            row[metric]=mean(vals)
            row[metric+'_sd']=stdev(vals)
            for index,v in enumerate(vals):
                blocks.append(dict(hulls=hulls,metric=metric,block=index+1,ms=v))
        metrics.append(row)
        print(row)
    write('speed.csv', metrics)
    write('blocks.csv', blocks)


def measure_contacts(folder='aligned',suffix=''):
    trials = list(csv.DictReader((RAW/folder/'trials.csv').open()))
    data = np.load(RAW/folder/'trace.npz')
    trace = data['trace']
    assert trace.shape == (2060,66,9)
    check = {}
    stats=[]
    for trial in trials:
        i = int(trial['row'])
        group = trial['mode'], trial['asset'], trial['along_mm']
        state = data['object_initial'][i].copy()
        state[:3] -= data['env_origins'][i]
        np.testing.assert_allclose(state,check.setdefault(group,state),atol=2.e-6,rtol=0)
        grasp = trial['mode']=='grasp'
        d = trace[:2060 if grasp else 1120, i]
        hold = d[1203:1600:4] if grasp else d[923:1120:4]
        contact = d[:,0]>.01
        first = np.flatnonzero(contact)
        pose = data["poses"][:len(d),i].astype(float)
        max_axis = np.abs(pose[:,:2]-data["plate"][i,:2]).max(axis=1)*1000.
        # All four YCB assets have local -Y pointing up.
        tilt = np.degrees(np.arccos(np.clip(Rotation.from_quat(pose[:,[4,5,6,3]]).apply([0.,-1.,0.])[:,2],-1,1)))
        off = np.flatnonzero(max_axis>200)
        drop = np.flatnonzero(d[:,5]<-100.)
        stats.append(dict(**trial, max_tilt_deg=tilt.max(), max_axis_mm=max_axis.max(),
                          plate_exit_s=(off[0]+1)*.005 if len(off) else None,
                          drop_s=(drop[0]+1)*.005 if len(drop) else None,
                          first_contact_s=(first[0]+1)*.005 if len(first) else None,
                          peak_N=d[:,0].max(),peak_depth_mm=d[:,1].max(),
                          hold_depth_median_mm=np.median(hold[:,1]), hold_depth_peak_mm=hold[:,1].max(),
                          peak_pads=d[3::4,2].max(),hold_pads=hold[:,2].mean(),
                          control_overspeeds=int((d[3::4,3]>1).sum()),peak_arm_rad_s=d[3::4,3].max(),
                          peak_obj_m_s=d[:,6].max(), min_z_change_mm=d[:,5].min(), xy_end_mm=d[-1,4],
                          xy_peak_mm=d[:,4].max()))
    write('trials'+suffix+'.csv',stats)
    return stats



def support():
    rows = list(csv.DictReader((RAW/'support_32.support.csv').open()))
    for tick in (1,2,40):
        r = [t for t in rows if int(t['tick'])==tick]
        assert len(r)==199
        for k in ('min_gap_mm','dz_mm'):
            v = [float(t[k]) for t in r]
            print(tick,k,np.min(v), np.median(v),np.max(v))
    write('support.csv',[t for t in rows if int(t['tick']) in (1,2,40)])


def check_placements():
    initial = np.load(RAW/"aligned"/"trace.npz")
    for name in ("swapped","pieces"):
        candidate = np.load(RAW/name/"trace.npz")
        for key in ("env_origins", "object_initial", "plate"):
            np.testing.assert_allclose(initial[key],candidate[key],rtol=0,atol=1.e-6)


def release_history():
    rows = []
    for name in ("aligned", "pieces"):
        with (RAW/name/"trials.csv").open() as f:
            trials = list(csv.DictReader(f))
        poses = np.load(RAW/name/"trace.npz")["poses"]
        for i, spec in enumerate(trials):
            if spec["mode"] != "grasp" or "mustard" not in spec["asset"]:
                continue
            if spec["offset_mm"] != "5" or spec["hulls"] not in ("32","8"):
                continue
            q = poses[:,i].astype(float)
            up_z = Rotation.from_quat(q[:,[4,5,6,3]]).apply([0.,-1.,0.])[:,2]
            tilt = np.degrees(np.arccos(np.clip(up_z,-1.,1.)))
            # Retain the 50 Hz controller observations from the final hold through release.
            for j in range(1399,len(q),4):
                rows.append(dict(env=i,along_mm=spec["along_mm"],hulls=spec["hulls"],
                                 time_s=(j+1)/200,tilt_deg=tilt[j]))
    write("release.csv",rows)


def compare_pieces(a,b):
    rows = []
    for left,right in zip(a,b,strict=True):
        if left["hulls"] == right["hulls"]:
            continue
        assert left["offset_mm"] == right["offset_mm"] == "5"
        assert left["asset"] == right["asset"] == "ycb_006_mustard_bottle"
        orig,alt = sorted([left,right], key=lambda t:-int(t["hulls"]))
        assert (orig["hulls"],alt["hulls"]) == ("32","8")
        row = {k:orig[k] for k in ("row","mode","along_mm")}
        for k in ("peak_depth_mm","hold_pads","max_tilt_deg","xy_peak_mm","plate_exit_s"):
            row[k+"_32"]=orig[k]
            row[k+"_8"]=alt[k]
        rows.append(row)
    assert len(rows)==12
    write("pieces.csv",rows)


def compare(a,b):
    rows = []
    for left,right in zip(a,b,strict=True):
        for key in ('row','mode','along_mm','asset','hulls','mass_kg'):
            assert left[key]==right[key]
        if left['offset_mm']==right['offset_mm']:
            continue
        old,new = sorted((left,right),key=lambda t:-float(t['offset_mm']))
        assert old['offset_mm']=='20' and new['offset_mm']=='5'
        row = {k:old[k] for k in ('row','mode','along_mm','asset','hulls')}
        for k in ('peak_depth_mm','peak_N','hold_pads','control_overspeeds','max_tilt_deg',
                  'xy_peak_mm','plate_exit_s','drop_s'):
            row[k+'_20']=old[k]
            row[k+'_5']=new[k]
        rows.append(row)
    assert len(rows)==48
    write('pairs.csv',rows)
    for mode in ('grasp','push'):
        for mm in ('20','5'):
            g = [t for t in a+b if t['mode']==mode and t['offset_mm']==mm and
                 ('mustard' not in t['asset'] or t['hulls']=='32')]
            assert len(g)==24
            print(mode, mm,'contact',sum(t['first_contact_s'] is not None for t in g),
                  'drop',sum(t['drop_s'] is not None for t in g),
                  'exit',sum(t['plate_exit_s'] is not None for t in g),
                  'tilt>45',sum(t['max_tilt_deg']>45 for t in g),
                  'over',sum(t['control_overspeeds']>0 for t in g))
            for k in ('peak_depth_mm','hold_pads','control_overspeeds','xy_peak_mm'):
                v = [float(t[k]) for t in g]
                print(k,'avg med max',np.mean(v),np.median(v),np.max(v))


if __name__=='__main__':
    speeds()
    support()
    check_placements()
    release_history()
    aligned = measure_contacts()
    compare(aligned,measure_contacts("swapped","_swapped"))
    compare_pieces(aligned,measure_contacts("pieces","_pieces"))
