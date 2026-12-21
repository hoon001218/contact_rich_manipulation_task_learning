"""Count actual inner-pad contact changes when A increases but the common volume falls."""
import csv
import json
from collections import defaultdict

import h5py
import numpy as np

from compare import OUT
from wrap_enclosure import ROOT
from assess_wrap import read
from finger_sweep import write

def main():
    wins=read(ROOT/'evaluation_discussion/displacement_phase_scenes.csv')
    by_recording=defaultdict(list)
    with (OUT/'contact.csv').open() as f:
        for row in csv.DictReader(f):
            by_recording[row['recording']].append(row)
    transitions=[]
    for rec,rows in by_recording.items():
        m=json.loads((ROOT/rec/'metadata.json').read_text())
        names=m['telemetry']['tactile_pad_names']
        idx=[i for i,p in enumerate(names) if i and not p.endswith('_4' if 'thumb' in p else '_3')]
        assert idx==[1,2,3,5,6,8,9,11,12,14,15]
        with h5py.File(ROOT/rec/'telemetry.h5','r') as f:
            origin=int(f['scene_generation'][0])
            t=np.array([(int(r['scene'])-origin)*m['steps_per_scene']+
                     int(wins[rec,r['scene']]['episode_start_frame'])+int(r['step']) for r in rows])
            flags=f['tactile_blocker_contact'][t].astype(bool)
            assert np.array_equal(flags.sum(1),[int(r['n']) for r in rows])
            assert f['tactile_blocker_valid'][t].all()
            inner=flags[:,idx].sum(1)
            for i,(a,b) in enumerate(zip(rows,rows[1:])):
                if a['scene']!=b['scene'] or t[i+1]-t[i]!=1:
                    continue
                transitions.append(dict(recording=rec,scene=a['scene'],step=a['step'],
                    delta_A=float(b['hand_fill'])-float(a['hand_fill']),
                    delta_I=float(b['intersection_cm3'])-float(a['intersection_cm3']),
                    delta_H=float(b['hand_cm3'])-float(a['hand_cm3']),
                    inner_before=inner[i],inner_after=inner[i+1],total_before=a['n'],total_after=b['n']))
    assert len(transitions)==3557
    write('transitions.csv',transitions)
    for cut in [None,0,.01]:
        rows=[x for x in transitions if cut is None or (x['delta_I']<0 and x['delta_A']>cut)]
        delta=np.array([x['inner_after']-x['inner_before'] for x in rows])
        print(cut, len(rows),len({(x['recording'],x['scene']) for x in rows}), (delta>0).sum(),(delta==0).sum(),(delta<0).sum(),sum(x['inner_after']==0 for x in rows))
if __name__=='__main__':
    main()
