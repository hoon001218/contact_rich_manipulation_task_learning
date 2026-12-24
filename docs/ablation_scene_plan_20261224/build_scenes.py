"""Make policy-independent Symmetric placement snapshots without a simulator or CUDA."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from collections import Counter
from itertools import combinations

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src/contact_manipulation_symmetric'))
from contact_manipulation_symmetric.placement import sampling as m
from contact_manipulation_symmetric.placement.layout_generator import LayoutGeometryCache
from contact_manipulation_symmetric.placement.layout_geometry import lateral_cut_blocked
from contact_manipulation_symmetric.placement.rules import SCENE_LAYOUTS_BY_DIFFICULTY

OUT = HERE / 'v1'
WORK = REPO / 'outputs/ablation_scene_set_20261224'
VERSION = "shelf-v1-20261224"
SOURCE = REPO / 'outputs/contact_manipulation_symmetric/layout_curriculum/layout_assets.json'
LEVELS = ('easy','medium','hard')
SIDES = {-1:'left', 1:'right'}
DIMS = ('difficulty','object_count','blocker','near_status','far_status','near_side','available_exits')

def dump(o):
    return json.dumps(o, separators=(',',':'), allow_nan=False, default=lambda x:x.tolist())

def table(file, rows):
    with file.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def catalog():
    if not (OUT/'catalog.json').exists():
        raw=json.loads(SOURCE.read_text())
        assets=list({v['asset_name']:dict(v,name=v['asset_name']) for v in raw['geometries']}.values())
        assert len(assets)==10
        rules=raw['rules']|dict(min_objects=15,max_objects=15,min_asset_types=4,spawn_height_offset=.001)
        (OUT/'catalog.json').write_text(dump(dict(assets=assets,rules=rules,copies=4))+'\n')
    cat=json.loads((OUT/'catalog.json').read_text())
    geos=tuple(m.ObjectGeometry(**(v|{'name':v['asset_name']+(f'_copy_{i+1:02}' if i else '')}))
               for v in cat['assets'] for i in range(4))
    return geos,m.SpawnRules(**cat['rules'])

def quotas():
    rows=[]
    with (HERE/'quota_pilot.csv').open() as f:
        for row in csv.DictReader(f):
            d={k:row[k] for k in DIMS}
            d['object_count']=int(d['object_count'])
            rows.append(dict(split='test',**d,quota=int(row['planned_scenes'])))
    labels=list(dict.fromkeys(r['blocker'] for r in rows))
    # Rotate the sparse development rows by count and asset, separately for both sides.
    for bi,name in enumerate(labels):
        for di,paths in enumerate(SCENE_LAYOUTS_BY_DIFFICULTY):
            for n in range(7,16):
                for side in (-1,1):
                    j=((bi*9+n-7)+(1 if di==1 or side==1 else 0))%len(paths)
                    a,b=paths[j]
                    exits='both' if 'blocked' not in (a,b) else SIDES[-side if a=='blocked' else side]
                    rows.append(dict(split='dev',difficulty=LEVELS[di],object_count=n,blocker=name,
                         near_status=a,far_status=b,near_side=SIDES[side],available_exits=exits,quota=1))
    return rows

def draw(row, seed, geos, rules, cache):
    n=row['object_count']
    idx=next(i for i,obj in enumerate(geos) if obj.asset_name==row['blocker'])
    layout=(-1 if row['near_side']=='left' else 1,row['near_status'],row['far_status'])
    return m.sample_sequential_scene(geos,rules,seed=seed,blocker_id=idx,layout=layout,
        initial_neighbors=n-2,background_progress=None if n==15 else 0.,geometry_cache=cache)

def local_polys(geos):
    return [np.asarray(g.collision_footprint_vertices)-.5*(np.array(g.lower[:2])+g.upper[:2]) for g in geos]

def candidates():
    geos,rules=catalog()
    fp=local_polys(geos)
    cache=LayoutGeometryCache()
    reject=[]
    with (WORK/'candidates.jsonl').open('w') as f:
        for j,q in enumerate(quotas()):
            rng=random.Random(VERSION+'/'+dump(q))
            need=q['quota']*(8 if ('box' in q['blocker'] or 'mug' in q['blocker']) else 4)
            options=[]
            for _ in range(need*96):
                seed=rng.randrange(2**62)
                try:
                    s=draw(q,seed,geos,rules,cache)
                except ValueError as e:
                    if 'No constructive' not in str(e): raise
                    reject.append(dict(row=j,seed=seed,reason='geometry'))
                    continue
                if len(s.active_ids)!=q['object_count']:
                    reject.append(dict(row=j,seed=seed,reason='actual_count'))
                    continue
                b=s.blocker_id
                shape=m._sequential_rot(fp[b],s.yaws[b])
                dx,dy=np.ptp(shape,axis=0)
                # Orientation in the shelf frame. For mugs, positive yaw moves +Y towards the rear.
                yaw=math.degrees(s.yaws[b])
                handle=((-yaw+(180 if q['blocker']=='mug_2' else 0))%360)
                dxdy=(s.positions[b][1]-.5*sum(s.access_region[2:]))*(1 if q['near_side']=='right' else -1)
                if dxdy<=0:raise ValueError('Near-side mismatch')
                options.append(dict(seed=seed,target=geos[s.target_id].asset_name,depth=dx*1000,
                         width=dy*1000,yaw=yaw,handle=handle,offset=dxdy*1000))
                if len(options)==need:break
            if len(options)<need: raise ValueError(q)
            f.write(dump(dict(q=q,options=options))+'\n')
            if j%180==179: print('Quota rows',j+1,'rejects',len(reject),flush=True)
    table(OUT/'rejections.csv',reject)


def select(records):
    # Exact quotas with softer secondary criteria. Each move swaps within one quota.
    loads=Counter()
    units=[]
    def features(q,v):
        t=v['target']
        b,d,h=q['blocker'],q['difficulty'],q['near_side']
        yield ('target',t),.10
        yield ('pair',b,t),.58
        yield ('difficulty_target',d,t),.13
        yield ('local',b,d,h,t),.18
        if 'box' in b:
            orientation=v['depth']>v['width']
            angle=int(v['yaw']%180//30)
            yield ('long',b,d,h,orientation),1.7
            yield ('axis',b,d,h,angle),.5
        if b.startswith('mug'):
            quadrant=int((v['handle']+45)%360//90)
            yield ('handle',b,d,h,quadrant),2.3
        yield ('yaw',b,d,h,int(v['yaw']%360//45)),.25
        yield ('offset',b,d,h,min(int(v['offset']//20),3)),.04
    for j,r in enumerate(records):
        choices=[(i,list(features(r['q'],v))) for i,v in enumerate(r['options']) if i not in r.get('bad',())]
        chosen=set()
        units.extend([(j,choices,chosen,None)]*r['q']['quota'])
    rng=random.Random(VERSION+'/secondary')
    order=list(range(len(units)))
    for epoch in range(10):
        rng.shuffle(order)
        changed=False
        for u in order:
            j,choices,chosen,prior=units[u]
            if prior is not None:
                chosen.remove(prior[0])
                for key,w in prior[1]: loads[key]-=1
            def cost(c):
                return sum(loads[k]*w for k,w in c[1])
            opt=min((c for c in choices if c[0] not in chosen),key=cost)
            if prior is not None and cost(prior)<=cost(opt)+1e-8:opt=prior
            if prior!=opt:changed=True
            for key,w in opt[1]: loads[key]+=1
            chosen.add(opt[0])
            units[u]=(j,choices,chosen,opt)
        if not changed:break
    return [(j,choice[0]) for j,_,_,choice in units]

@njit
def clear(a,b,gap):
    # Separating-axis test on convex polygons, with fast rejection by bounds.
    for k in (0,1):
        if a[:,k].min()>=b[:,k].max()+gap or b[:,k].min()>=a[:,k].max()+gap:return True
    for p in (a,b):
        for i in range(len(p)):
            dx=p[i,1]-p[i-1,1]
            dy=p[i-1,0]-p[i,0]
            norm=(dx*dx+dy*dy)**.5
            if norm<1e-12:continue
            lo,hi=1e10,-1e10
            for j in range(len(a)):
                v=a[j,0]*dx+a[j,1]*dy
                lo=min(lo,v); hi=max(hi,v)
            low,high=1e10,-1e10
            for j in range(len(b)):
                v=b[j,0]*dx+b[j,1]*dy
                low=min(low,v); high=max(high,v)
            if max(low-hi,lo-high)>=norm*gap:return True
    return False

@njit
def edge_sq(a,b):
    result=1e6
    for i in range(len(a)):
        x,y=a[i,0],a[i,1]
        u,v=a[i-1,0]-x,a[i-1,1]-y
        den=max(u*u+v*v,1e-24)
        for j in range(len(b)):
            dx,dy=b[j,0]-x,b[j,1]-y
            t=min(1.,max(0.,(u*dx+v*dy)/den))
            result=min(result,(dx-t*u)**2+(dy-t*v)**2)
    return result

def polyarea(p):
    if len(p)<3:return 0.
    return abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))*.5

def overlap(p,region):
    for i,cut in enumerate(region):
        if not len(p):return 0.
        d=(p[:,i//2]-cut)*(1 if i%2==0 else -1)
        if d.min()>=0:continue
        pts=[]
        for j in range(len(p)):
            if (d[j-1]<0)!=(d[j]<0):
                pts.append(p[j-1]+(p[j]-p[j-1])*d[j-1]/(d[j-1]-d[j]))
            if d[j]>=0:pts.append(p[j])
        p=np.asarray(pts)
    return polyarea(p)

def measure(q,s,geos,rules,local):
    ids=s.active_ids
    t,b=s.target_id,s.blocker_id
    cert=s.parameter_certificate
    assert ids[:2]==(t,b) and len(ids)==len(set(ids))==q['object_count']
    assert geos[b].asset_name==q['blocker'] and sum(i//4==t//4 for i in ids)==1
    assert (LEVELS[cert['layout_difficulty']],SIDES[cert['layout_near_side']],cert['layout_near_status'],
            cert['layout_far_status'])==(q['difficulty'],q['near_side'],q['near_status'],q['far_status'])
    mid=sum(s.access_region[2:])*.5
    if q['near_side']!=('left' if s.positions[b][1]<mid else 'right'):return 'near_side'
    polys={i:np.ascontiguousarray(m._sequential_rot(local[i],s.yaws[i])+s.positions[i][:2]) for i in ids}
    access=(rules.x_range[0],*s.access_region[1:])
    for i,p in polys.items():
        if not np.isfinite(p).all():return 'invalid'
        if any(p[:,k].min()<domain[0]-1e-8 or p[:,k].max()>domain[1]+1e-8
               for k,domain in enumerate((rules.x_range,rules.y_range))):return 'off_shelf'
    if not all(clear(polys[i],polys[j],rules.gap-1e-8) for i,j in combinations(ids,2)):
        return 'insufficient_initial_gap'
    obs=[polys[i] for i in ids if i!=b]
    if not all(lateral_cut_blocked((*rules.x_range,*rules.y_range),cut,cert['layout_inscribed_radius_m'],
                                   obs,x_upper=limit) for cut,limit in cert['layout_barriers']):
        return 'barrier'
    exits=[]
    for side,path in cert['layout_paths'].items():
        direction=int(side)
        exits.append(SIDES[direction])
        if not np.allclose(path[0],s.positions[b][:2],atol=1e-9,rtol=0):return 'path_start'
        poses=[m.PlanarPose(x,y,s.yaws[b]) for x,y in path]
        motions=tuple(m.PlanarMotion(a,z) for a,z in zip(poses,poses[1:]))
        for sweep in m._path_sweeps(geos[b],motions):
            if not m._supported(sweep,rules):return 'path_support'
            if any(not clear(np.array(sweep),p,rules.gap-1e-8) for p in obs):return 'path_blocked'
        goal=m.footprint_polygon(geos[b],path[-1],s.yaws[b])
        if min(direction*(y-access[2 if direction<0 else 3]) for x,y in goal)<-1e-9:return 'goal'
    assert ('both' if len(exits)==2 else exits[0])==q['available_exits']
    nearest=math.sqrt(min(min(edge_sq(polys[b],polys[i]),edge_sq(polys[i],polys[b])) for i in ids[2:]))
    areas={i:polyarea(p) for i,p in polys.items()}
    shelf=(rules.x_range[1]-rules.x_range[0])*(rules.y_range[1]-rules.y_range[0])
    initial=overlap(polys[b],access)
    obb=np.array(m.footprint_polygon(geos[b],s.positions[b][:2],s.yaws[b]))
    if initial<=1e-10:return 'no_initial_overlap'
    dx,dy=np.ptp(polys[b],axis=0)*1000
    yaw=math.degrees(s.yaws[b])
    mug=q['blocker'].startswith('mug')
    handle=(-yaw+(180 if q['blocker']=='mug_2' else 0))%360 if mug else ''
    return dict(target=geos[t].asset_name,blocker_yaw_deg=yaw,blocker_depth_mm=dx,blocker_width_mm=dy,
                handle_deg=handle,access_overlap_pct=100*initial/areas[b],obb_overlap_pct=100*overlap(obb,access)/polyarea(obb),
                shelf_occupancy_pct=100*sum(areas.values())/shelf,nearest_neighbor_mm=1000*nearest,
                guard_count=len(cert['layout_guards']),blocker_x_mm=s.positions[b][0]*1000,
                blocker_y_mm=s.positions[b][1]*1000,access_width_mm=1000*(access[3]-access[2]))

def validate():
    geos,rules=catalog()
    fp=local_polys(geos)
    cache=LayoutGeometryCache()
    rows=[json.loads(line) for line in (WORK/'candidates.jsonl').read_text().splitlines()]
    assert [r['q'] for r in rows]==quotas()
    checked={}
    rejects=[]
    for split in ('test','dev'):
        group=[r for r in rows if r['q']['split']==split]
        for attempt in range(12):
            chosen=select(group)
            bad=0
            for j,k in chosen:
                r=group[j]
                seed=r['options'][k]['seed']
                if seed in checked:continue
                sample=draw(r['q'],seed,geos,rules,cache)
                result=measure(r['q'],sample,geos,rules,fp)
                if isinstance(result,str):
                    rejects.append(dict(split=split,seed=seed,reason=result))
                    r.setdefault('bad',[]).append(k)
                    bad+=1
                else:checked[seed]=result
            print(split,'checked',len(checked),'rejects',Counter(t['reason'] for t in rejects),flush=True)
            if not bad:break
        else:raise ValueError('Recheck invalid candidates')
        with (WORK/(split+'.jsonl')).open('w') as f:
            for j,k in chosen:
                r=group[j]
                seed=r['options'][k]['seed']
                f.write(dump(dict(split=split,**{v:r['q'][v] for v in DIMS},seed=seed,**checked[seed]))+'\n')
    if rejects:table(OUT/'qc_rejections.csv',rejects)

def freeze():
    import h5py
    geos,rules=catalog()
    rng=random.Random(VERSION+'/materials')
    buckets=np.array([rng.uniform(.25,.4) for i in range(128)],dtype=np.float32)
    cache=LayoutGeometryCache()
    manifest=[]
    totals=Counter()
    unique=set()
    scenes=[]
    for split,n,exits in [('test',3240,(990,990,1260)),('dev',540,(165,165,210))]:
        rows=list(map(json.loads,(WORK/(split+'.jsonl')).read_text().splitlines()))
        assert len(rows)==n
        assert Counter(r['available_exits'] for r in rows)==dict(zip(('left','right','both'),exits))
        assert set(Counter((r['difficulty'],r['blocker'],r['object_count'],r['near_side']) for r in rows).values())=={n//540}
        random.Random(VERSION+'/'+split+'/order').shuffle(rows)
        for i,r in enumerate(rows,1):
            scene_id=split[0].upper()+f'{i:04d}'
            manifest.append(dict(scene_id=scene_id,row_index=len(manifest),**r))
            totals[tuple(r[k] for k in ('split',*DIMS))]+=1
    assert totals=={tuple(q[k] for k in ('split',*DIMS)):q['quota'] for q in quotas()}
    assert len({r['seed'] for r in manifest})==len(manifest)
    table(OUT/'manifest.csv',manifest)
    table(OUT/'allocation.csv',[dict(row=i,**q) for i,q in enumerate(quotas())])
    n=len(manifest)
    data={'scene_id':np.array([r['scene_id'] for r in manifest],dtype='S5'),
          'pool_ids':np.full((n,15),-1,np.int16),
          'pose_xy_zroot_yaw':np.full((n,15,4),np.nan),
          'root_state':np.zeros((n,15,13)), 'material':np.zeros((n,15,3),np.float32),
          'bucket':np.full((n,15),-1,np.int16),
          'camera_pose':np.empty((n,7)), 'access_region':np.empty((n,4)),
          'spawn_access_region':np.empty((n,4)),
          'layout_seed':np.array([r['seed'] for r in manifest],dtype=np.int64)}
    for i,r in enumerate(manifest):
        s=draw(r,r['seed'],geos,rules,cache)
        ids=s.active_ids
        assert s.blocker_id==ids[1] and s.target_id==ids[0] and geos[s.target_id].asset_name==r['target']
        # Exclude the physical copy index from the duplicate key.
        key=tuple(sorted((k//4,*(round(v,7) for v in s.positions[k]),round(s.yaws[k]%(2*math.pi),7)) for k in ids))
        if key in unique:raise ValueError('Duplicate geometry')
        unique.add(key)
        data['pool_ids'][i,:len(ids)]=ids
        data['camera_pose'][i]=s.camera_pose
        data['spawn_access_region'][i]=s.access_region
        data['access_region'][i]=(rules.x_range[0],*s.access_region[1:])
        materials=random.Random(VERSION+'/'+str(r['seed'])+'/materials')
        for j,k in enumerate(ids):
            x,y,z=s.positions[k]
            a=s.yaws[k]
            data['pose_xy_zroot_yaw'][i,j]=(x,y,z,a)
            g=geos[k]
            offset=m._sequential_rot((np.asarray(g.lower[:2])+g.upper[:2])*.5,a)
            w,u=math.cos(.5*a),math.sin(.5*a)
            rot=np.array((w,-w,-u,u))*math.sqrt(.5) if g.asset_name.startswith('ycb_') else (w,0,0,u)
            data['root_state'][i,j,:7]=(x-offset[0],y-offset[1],z,*rot)
            idx=materials.randrange(len(buckets))
            data['bucket'][i,j]=idx
            data['material'][i,j]=(buckets[idx],buckets[idx]*np.float32(.8),0)
        # This is the sampler's transferable state, excluding packing scratch data.
        state=s.parameter_certificate['sequential_state'].copy()
        state.pop('free_rectangles',None)
        state.pop('protected_layout_rectangles',None)
        scenes.append(dump(state).encode())
    with h5py.File(OUT/'layouts.h5','w') as f:
        f.attrs['schema']=VERSION
        f.attrs['world']='environment-local meters, radians, quaternion wxyz'
        f.attrs['slots']='target, blocker, neighbors. Ignore pool_ids=-1'
        f.attrs['catalog_sha256']=hashlib.sha256((OUT/'catalog.json').read_bytes()).hexdigest()
        f.create_dataset('static_friction_buckets',data=buckets)
        for key,array in data.items():
            f.create_dataset(key,data=array,compression='gzip',compression_opts=3,shuffle=True)
        f.create_dataset('sample_json',data=np.asarray(scenes),chunks=(16,),compression='gzip',compression_opts=4)
    print('Wrote',n,'unique layouts',sum(len(x) for x in unique),'active objects',flush=True)

def read_layout(f,index):
    """Read a frozen SceneSample. Use the same-index material rows in active-ID order."""
    state=json.loads(f['sample_json'][index])
    state['active_ids']=tuple(state['active_ids'])
    state['positions']={int(i):tuple(v) for i,v in state['positions'].items()}
    state['yaws']={int(i):v for i,v in state['yaws'].items()}
    state['pockets']=[tuple(v) for v in state['pockets']]
    state['pocket_front_corridors']=[tuple(v) for v in state['pocket_front_corridors']]
    state['clearance']=tuple(state['clearance'])
    return m.SceneSample(state['active_ids'],state['target_id'],state['blocker_id'],
         state['positions'],state['yaws'],state['clearance'],tuple(state['pocket_goals'][0][:2]),
         clearance_kind='sequential',reserved_regions=tuple(state['pockets']),camera_pose=tuple(state['camera_pose']),
         parameter_certificate=dict(state['metadata'],sequential_state=state))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True,parents=True)
    candidates()
    validate()
    freeze()

