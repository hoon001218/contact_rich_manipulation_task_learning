"""Cross-check frozen assets, CSV counts, web viewer records and each compressed vector figure."""
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from itertools import combinations
from xml.etree import ElementTree

import h5py
import numpy as np

from build_scenes import DIMS, LEVELS, OUT, HERE, REPO, VERSION, table
from draw_footprints import load


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def report():
    assets,scenes,rows=load()
    with (OUT/'allocation.csv').open() as file:
        expected={tuple(r[k] for k in ('split',*DIMS)):int(r['quota']) for r in csv.DictReader(file)}
    assert expected==Counter(tuple(r[k] for k in ('split',*DIMS)) for r in rows)
    html=(OUT/'index.html').read_text()
    viewer=json.loads(html.split('id="archive">')[1].split('</script>')[0])
    assert viewer['scenes']==scenes
    for x,y in zip(viewer['assets'],assets,strict=True):
        assert x['name']==y['name'] and np.array_equal(x['poly'],y['poly'])
    with zipfile.ZipFile(OUT/'footprints.zip') as f:
        assert len(set(f.namelist()))==len(f.namelist())==len(scenes)
        for s in scenes:
            svg=ElementTree.fromstring(f.read(f"{s['split']}/{s['difficulty']}/{s['scene_id']}.svg"))
            assert len(svg.findall('{*}polygon'))==s['object_count']
            assert svg.find('{*}title').text.startswith(s['scene_id'])
    print('Verified manifest, quotas, viewer and SVGs.')
    stats=[]
    interactions=[]
    for split in ('test','dev'):
        sample=[r for r in rows if r['split']==split]
        dimensions=['difficulty','object_count','blocker','near_side']
        for i in range(1,5):
            for cols in combinations(dimensions,i):
                counts=Counter(tuple(r[k] for k in cols) for r in sample)
                assert len(set(counts.values()))==1
                interactions.append(dict(split=split,factors=' * '.join(cols),cells=len(counts),
                                         scenes_per_cell=next(iter(counts.values()))))
        for level in LEVELS:
            for n in ['all',*map(str,range(7,16))]:
                group=[r for r in sample if r['difficulty']==level and n in ('all',r['object_count'])]
                for key in ['shelf_occupancy_pct','nearest_neighbor_mm','access_overlap_pct','obb_overlap_pct','guard_count']:
                    v=np.array([float(r[key]) for r in group])
                    q1,med,q3=np.percentile(v,[25,50,75])
                    stats.append(dict(split=split,difficulty=level,object_count=n,metric=key,
                            scenes=len(group),min=v.min(),q1=q1,median=med,q3=q3,max=v.max(),mean=v.mean()))
    if '--write-protocol' in sys.argv:
        table(OUT/'cross_counts.csv',interactions)
        table(OUT/'distribution.csv',stats)
    src=REPO/'src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement'
    files=[REPO/'USD/manifest.json',HERE/'quota_pilot.csv',HERE/'build_scenes.py',HERE/'draw_footprints.py',
           HERE/'plot_distributions.py', HERE/'viewer.html',HERE/'verify.py',src/'sampling.py',
           src/'layout_generator.py',src/'layout_geometry.py',src/'rules.py']
    with (OUT/'rejections.csv').open() as f:
        rejected=Counter(r['reason'] for r in csv.DictReader(f))
    data=dict(schema=VERSION, stage='frozen CPU layout, pending in-simulation evaluation',
              sizes=Counter(r['split'] for r in rows),objects=sum(s['object_count'] for s in scenes),
              candidates=sum(8 if ('box' in r['blocker'] or 'mug' in r['blocker']) else 4 for r in rows),
              rejected_draws=rejected,python=sys.version.split()[0],numpy=np.__version__,h5py=h5py.__version__,
              sources={str(p.relative_to(REPO)):digest(p) for p in files},
              sha256={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*'))
                      if p.is_file() and p.name not in ('protocol.json','README.md')})
    if '--write-protocol' in sys.argv:
        (OUT/'protocol.json').write_text(json.dumps(data,indent=2)+'\n')
    else:
        stored=json.loads((OUT/'protocol.json').read_text())
        assert stored['sha256']==data['sha256']
    print(data['sizes'],data['candidates'],dict(rejected))


if __name__=='__main__':
    report()

