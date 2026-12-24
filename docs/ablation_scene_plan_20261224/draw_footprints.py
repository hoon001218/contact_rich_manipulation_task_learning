"""Draw the frozen layout data. Needs no rendering engine, model or simulator."""
import csv
import hashlib
import math
import zipfile
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib import patheffects as pe

from build_scenes import HERE, OUT, SIDES, catalog, dump, local_polys, read_layout
from plot_distributions import ASSETS, LEVELS, INK, GRAY, COLORS, save

def load():
    with (OUT/'manifest.csv').open() as f:
        rows=list(csv.DictReader(f))
    g,rules=catalog()
    fp=local_polys(g)
    assets=[dict(name=g[i].asset_name,poly=np.round(fp[i]*1e3,4)) for i in range(0,len(g),4)]
    scenes=[]
    seen=set()
    with h5py.File(OUT/'layouts.h5') as f:
        assert f.attrs['catalog_sha256']==hashlib.sha256((OUT/'catalog.json').read_bytes()).hexdigest()
        raw={k:f[k][:] for k in f}
        assert len(rows)==len(raw['scene_id'])==3780
        for i,row in enumerate(rows):
            s=read_layout(raw,i)
            assert i==int(row['row_index']) and raw['scene_id'][i].decode()==row['scene_id']
            assert int(row['seed'])==int(raw['layout_seed'][i])==s.parameter_certificate['sequential_state']['seed']
            ids=raw['pool_ids'][i]
            assert tuple(ids[ids>=0])==s.active_ids and len(s.active_ids)==int(row['object_count'])
            assert g[s.target_id].asset_name==row['target'] and g[s.blocker_id].asset_name==row['blocker']
            assert np.array_equal(raw['camera_pose'][i],s.camera_pose)
            assert np.array_equal(raw['access_region'][i],[rules.x_range[0],*s.access_region[1:]])
            assert np.array_equal(raw['spawn_access_region'][i],s.access_region)
            objects=[]
            for j,k in enumerate(s.active_ids):
                x,y,z,a=raw['pose_xy_zroot_yaw'][i,j]
                assert (x,y,z,a)==(*s.positions[k],s.yaws[k])
                root=raw['root_state'][i,j]
                assert np.isclose(np.linalg.norm(root[3:7]),1) and not root[7:].any()
                cx,cy=(np.asarray(g[k].lower[:2])+g[k].upper[:2])/2
                assert abs(x-root[0]-cx*math.cos(a)+cy*math.sin(a))<1e-10
                assert abs(y-root[1]-cx*math.sin(a)-cy*math.cos(a))<1e-10
                assert z==root[2]
                mu,md,restitution=raw['material'][i,j]
                assert .25<=mu<=.4 and abs(.8*mu-md)<1e-6 and restitution==0
                assert mu==raw['static_friction_buckets'][raw['bucket'][i,j]]
                objects.append([k//4,round(1e3*x,4),round(1e3*y,4),round(math.degrees(a),6)])
            key=tuple(sorted(map(tuple,objects)))
            assert key not in seen
            seen.add(key)
            paths={SIDES[int(k)]:np.round(np.array(p)*1e3,4).tolist() for k,p in s.parameter_certificate['layout_paths'].items()}
            scene={k:row[k] for k in ('scene_id','split','difficulty','blocker','target','near_status','far_status','near_side','available_exits')}
            scene.update(object_count=len(objects),objects=objects,access=np.round(raw['access_region'][i]*1e3,4).tolist(),paths=paths)
            for k in ('shelf_occupancy_pct','nearest_neighbor_mm','access_overlap_pct'):
                scene[k]=round(float(row[k]),4)
            scenes.append(scene)
    print('Frozen data checked:',len(scenes),'scenes,',sum(len(s['objects']) for s in scenes),'objects',flush=True)
    return assets,scenes,rows

def footprint_svg(scene,polys):
    name=scene['scene_id']
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1880" height="924" viewBox="-15 -32 940 462">',
         '<title>'+name+' / '+ASSETS[scene['blocker']]+'</title>',
         '<rect x="-15" y="-32" width="940" height="462" fill="white"/>',
         '<rect width="910" height="400" fill="#F5F8FA"/>']
    x,z,l,r=scene['access']
    out.append(f'<rect x="{l+455:.4f}" y="{x+900:.4f}" width="{r-l:.4f}" height="{z-x:.4f}" fill="#dfecfa" stroke="#6e90b8" stroke-dasharray="6 4"/>')
    out.append('<rect width="910" height="400" stroke="#91a4b7" fill="none"/>')
    for i in range(len(scene['objects'])-1,-1,-1):
        asset,x,y,yaw=scene['objects'][i]
        color,edge=(('#147D75','#105c57'),('#D0692C','#a24e21'),('#b8c8d4','#718ba0'))[min(i,2)]
        out.append(f'<polygon transform="translate({y+455:.4f} {x+900:.4f}) rotate({-yaw})" points="{polys[asset]}" fill="{color}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>')
    out.append('<g fill="#162D42" font-family="DejaVu Sans, sans-serif" font-size="14">')
    out.append(f'<text x="0" y="-10" font-weight="bold">{name}  /  {scene["difficulty"].title()}  /  {scene["object_count"]} objects</text>')
    out.append(f'<text x="604" y="-10" fill="#147D75" text-anchor="end">Target · {ASSETS[scene["target"]]}</text>')
    out.append(f'<text x="910" y="-10" fill="#b54d15" text-anchor="end">Blocker · {ASSETS[scene["blocker"]]}</text>')
    out.append('<path d="M0 412v7M0 415.5h100M100 412v7" stroke="#516779"/><text x="110" y="420" font-size="12">100 mm</text>')
    out.append('<text x="455" y="420" text-anchor="middle" font-size="12">FRONT</text><text x="910" y="420" text-anchor="end" fill="#436599" font-size="12">Access region</text></g></svg>')
    return ''.join(out)

def write_artwork(assets,scenes):
    template=(HERE/'viewer.html').read_text()
    assert template.count('__DATA__')==1
    (OUT/'index.html').write_text(template.replace('__DATA__',dump(dict(assets=assets,scenes=scenes))))
    polys=[' '.join(f'{v:.3f},{u:.3f}' for u,v in a['poly']) for a in assets]
    # Each file is self-contained vector artwork without the witness path.
    with zipfile.ZipFile(OUT/'footprints.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for s in scenes:
            dest=f"{s['split']}/{s['difficulty']}/{s['scene_id']}.svg"
            info=zipfile.ZipInfo(dest,(2026,12,24,0,0,0))
            archive.writestr(info,footprint_svg(s,polys),compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    print('Viewer and SVG files complete.',flush=True)

def preview(assets,scenes):
    fig,axes=plt.subplots(3,3,figsize=(16,9.3))
    fig.subplots_adjust(left=.084,right=.981,bottom=.072,top=.815,hspace=.43,wspace=.074)
    fig.text(.025,.934,'Shelf layouts',fontsize=24,weight='bold')
    fig.text(.025,.893,'Test set   /   Collision footprints viewed from above. The shelf front is at the bottom.',fontsize=12,color=GRAY)
    handles=[Patch(facecolor=c,label=t,edgecolor=e) for c,e,t in [('#147D75','#105c57','Target'),
          ('#D0692C','#a24e21','Blocker'),('#b8c8d4','#718ba0','Neighbor'),('#dfecfa','#6e90b8','Access region')]]
    fig.legend(handles=handles,frameon=False,ncol=4,bbox_to_anchor=(.986,.971),handlelength=1.3,loc='upper right',fontsize=11)
    used=[]
    for i,d in enumerate(LEVELS):
        for j,n in enumerate([7,11,15]):
            ax=axes[i,j]
            name=(('cup_1','ycb_004_sugar_box','mug_2'),('mug_1','ycb_003_cracker_box','can_1'),
                  ('ycb_006_mustard_bottle','cup_2','ycb_005_tomato_soup_can'))[i][j]
            pool=[s for s in scenes if s['split']=='test' and s['difficulty']==d and s['object_count']==n and s['blocker']==name]
            focus=(('both','left','right'),('left','both','right'),('right','left','right'))[i][j]
            s=min(pool,key=lambda r:(r['available_exits']!=focus,abs(r['nearest_neighbor_mm']-(90 if i==0 else 25))))
            used.append(s['scene_id'])
            ax.set(xlim=(-455,455),ylim=(-500,-900),aspect='equal',xticks=[],yticks=[],facecolor='#F5F8FA')
            for spine in ax.spines.values():spine.set_color('#91a4b7')
            x,z,l,r=s['access']
            ax.add_patch(Rectangle((l,x),r-l,z-x,color='#dfecfa',lw=0))
            ax.plot([l,l,r,r],[x,z,z,x],color='#6e90b8',ls=(0,(4,3)),lw=.8)
            for k,(a,u,v,yaw) in enumerate(s['objects']):
                th=math.radians(yaw)
                cs,sn=math.cos(th), math.sin(th)
                pts=assets[a]['poly'] @ np.array([[cs,sn],[-sn,cs]])+[u,v]
                color,edge=(('#147D75','#105c57'),('#D0692C','#a24e21'),('#b8c8d4','#718ba0'))[min(k,2)]
                ax.add_patch(Polygon(pts[:,::-1],facecolor=color,edgecolor=edge,lw=.75))
            for path in s['paths'].values():
                p=np.asarray(path)
                line=ax.plot(p[:,1],p[:,0],color='#365b8e',lw=1.45,solid_capstyle='round')[0]
                line.set_path_effects([pe.Stroke(linewidth=3,foreground='white'),pe.Normal()])
                ax.plot(p[-1,1],p[-1,0],'o',ms=5,mec='white',mew=.9,mfc='#365b8e')
            ax.set_title(s['scene_id']+'   /   '+ASSETS[name],loc='left',fontsize=11.8,weight='bold',pad=7)
            ax.set_title(f'{n} objects',loc='right',fontsize=10.5,color=GRAY,pad=7)
            if not j:ax.set_ylabel(d.title(),fontsize=14,color=COLORS[i],fontweight='bold',labelpad=13)
    fig.text(.084,.031,'Blue lines show feasible paths for the blocker center with the other objects fixed. Each dot marks a possible destination.',fontsize=11,color=GRAY)
    print('Examples',used,flush=True)
    save(fig,OUT/'plots','footprints')

if __name__=='__main__':
    (OUT/'plots').mkdir(exist_ok=True)
    with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':INK,'axes.titlecolor':INK}):
        assets,scenes,rows=load()
        preview(assets,scenes)
        write_artwork(assets,scenes)

