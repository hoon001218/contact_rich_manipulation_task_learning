"""Compare unions of PhysX convex pieces to the triangles used as cooking input.

Project triangles onto yz and integrate the intersections analytically on x
per ray. The union uses a signed winding sum so overlapping hulls are counted
once. Distances use mm; output volumes are converted from mm³ to cm³.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

OUT = Path(__file__).resolve().parent
ORDER = [32, 8, 4, 1]

def oriented_hull(v):
    hull = ConvexHull(v)
    t = v[hull.simplices]
    backwards = np.einsum("ij,ij->i", normals(t), hull.equations[:, :3]) < 0
    t[backwards] = t[backwards, ::-1]
    return t

def normals(t):
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

def read_assets(path):
    with np.load(path) as data:
        src=data['source']*1000.
        f=data['faces']
        origin=np.array([0.,0.,src[:,2].min()])
        triangles = (src-origin)[f]
        if np.sum(triangles[:, 0] * normals(triangles)) < 0:
            triangles = triangles[:, ::-1]
        result = {'source': [triangles]}
        for n in ORDER:
            pts=[data[f'hull{n}_{i}']*1000.-origin for i in range(n)]
            result[n]=[oriented_hull(v) for v in pts]
            if n==32:
                shared=[pts[21],pts[23]]
            if n in (8,4):
                for a,b in zip(shared,pts[-2:]):
                    np.testing.assert_allclose(a,b,atol=1.e-6,rtol=0)
    return result

def cast(t, y, z):
    # One ray per yz sample; use projected triangle bounds to avoid far rays.
    lo=t[:,:,1:].min(axis=1)
    hi=t[:,:,1:].max(axis=1)
    y0,y1=np.searchsorted(y,[lo[:,0],hi[:,0]])
    z0,z1=np.searchsorted(z,[lo[:,1],hi[:,1]])
    ny,nz=y1-y0,z1-z0
    counts=ny*nz
    ray,x,direction,face=[],[],[],[]
    prefix=np.r_[0,np.cumsum(counts)]
    a=t[:,0]
    u,v=t[:,1]-a,t[:,2]-a
    det=normals(t)[:,0]
    l=0
    while l<len(t):
        r=max(l+1,np.searchsorted(prefix, prefix[l]+500000,side='right')-1)
        tri=np.repeat(np.arange(l,r),counts[l:r])
        offset=np.arange(prefix[l],prefix[r])-prefix[tri]
        iz=z0[tri]+offset//ny[tri]
        iy=y0[tri]+offset%ny[tri]
        dy=y[iy]-a[tri,1]
        dz=z[iz]-a[tri,2]
        with np.errstate(divide='ignore',invalid='ignore'):
            b=(dy*v[tri,2]-dz*v[tri,1])/det[tri]
            c=(dz*u[tri,1]-dy*u[tri,2])/det[tri]
            ok=(b>0)&(c>0)&(b+c<1)
        tri=tri[ok]
        ray.append(iz[ok]*len(y)+iy[ok])
        x.append(a[tri,0]+b[ok]*u[tri,0]+c[ok]*v[tri,0])
        direction.append(-np.sign(det[tri]).astype(np.int32))
        face.append(tri)
        l=r
    return tuple(np.concatenate(arr) for arr in (ray,x,direction,face))

def summarize(a,b,y,z,start_z=None):
    # Triangles whose outward normal faces -X enter a solid.
    r=np.r_[a[0],b[0]]
    x=np.r_[a[1],b[1]]
    order=np.lexsort((x,r))
    r,x=r[order],x[order]
    width=np.diff(x,append=x[-1])
    stop=np.r_[r[1:]!=r[:-1],True]
    width[stop]=0
    if start_z is not None:
        width[r//len(y)<np.searchsorted(z,start_z)]=0
    spans=[]
    for step in [np.r_[a[2],np.zeros_like(b[2])],np.r_[np.zeros_like(a[2]),b[2]]]:
        state=np.cumsum(step[order])
        assert not np.any(state[stop]) and state.min()>=0
        spans.append(state>0)
    active_src,active_geom=spans
    area=(y[1]-y[0])*(z[1]-z[0])
    def volume(mask):
        return width[mask].sum()*area*1e-3
    p=volume(active_src)
    extra=volume(active_geom&~active_src)
    miss=volume(active_src&~active_geom)
    overlap=volume(active_src&active_geom)
    return dict(src_cm3=p,union_hulls_cm3=overlap+extra,extra_cm3=extra,miss_cm3=miss,
                extra_pct=100*extra/p,miss_pct=100*miss/p,iou_pct=100*overlap/(p+extra))

def profile(a,y,z):
    r,x=a[:2]
    i=r//len(y)
    lo=np.full(len(z),np.inf)
    hi=-lo
    np.minimum.at(lo,i,x)
    np.maximum.at(hi,i,x)
    return np.column_stack([lo,hi])

def all_results(meshes,delta):
    # Our small offsets prevent ray hits exactly on triangle edges.
    y=np.arange(-40,40,delta)+0.5*delta+0.000003
    z=np.arange(-5,200,delta)+0.5*delta+0.000011
    src=np.vstack(meshes['source'])
    a=cast(src,y,z)
    p=profile(a,y,z)
    waists=(z>65)&(z<72)
    src_volume=np.sum(src[:,0]*normals(src))/6e3
    print(delta,'reference signed volume',src_volume,'cm³',flush=True)
    rows=[]
    current=cast(np.vstack(meshes[32]),y,z)
    for n,comp in meshes.items():
        if n=='source':continue
        t=np.vstack(comp)
        c=cast(t,y,z)
        row=summarize(a,c,y,z)
        assert abs(row['src_cm3']/src_volume-1)<0.0005
        pc=profile(c,y,z)
        upper=summarize(a,c,y,z,start_z=138.352)
        against_current=summarize(current,c,y,z)
        row.update(upper_iou_pct=upper['iou_pct'],upper_extra_cm3=upper['extra_cm3'],
                   upper_miss_cm3=upper['miss_cm3'],iou_to_32_pct=against_current['iou_pct'],
                   added_to_32_cm3=against_current['extra_cm3'],lost_from_32_cm3=against_current['miss_cm3'])
        body=(z>15)&(z<120)&np.isfinite(pc[:,0])
        gap=np.full_like(p,np.nan)
        gap[body]=(pc[body]-p[body])*[-1,1]
        row.update(min_z_mm=t[:,:,2].min(),max_z_mm=t[:,:,2].max())
        row.update(waist_width_mm=np.diff(pc[waists]).mean(),waist_left_extra_mm=gap[waists,0].mean(),
                   waist_right_extra_mm=gap[waists,1].mean(),waist_max_extra_mm=gap[waists].max(),
                   body_peak_profile_error_mm=np.abs(gap[body]).max(),
                   body_mean_abs_profile_error_mm=np.abs(gap[body]).mean())
        row=dict(hulls=n,spacing_mm=delta,**row)
        rows.append(row)
        print(*[f'{k}={v:.3f}' for k,v in row.items()],flush=True)
    return rows

def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def hull_summary(meshes):
    rows=[]
    for n in ORDER:
        for i,t in enumerate(meshes[n]):
            v=np.unique(t.reshape(-1,3),axis=0)
            same=next((j for j,ref in enumerate(meshes[32]) if t.shape==ref.shape and np.allclose(t,ref,rtol=0,atol=1.e-6)),None)
            rows.append(dict(hulls=n,piece=i,identical_piece_in_32=same,vertices=len(v),
                             volume_cm3=ConvexHull(v).volume/1000,
                             min_z_mm=v[:,2].min(),max_z_mm=v[:,2].max()))
    return rows

def silhouette(parts,x,z):
    # Looking in from positive y. Obtain nearest visible face in each pixel.
    t=np.vstack(parts)[:,:,[1,0,2]]*[-1.,1.,1.]
    faces_by_piece=np.repeat(np.arange(len(parts)),[len(q) for q in parts])
    ray,depth,_,tri=cast(t,x,z)
    order=np.lexsort((depth,ray))
    first=order[np.r_[True,np.diff(ray[order])!=0]]
    n=normals(t)
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-20)
    light=np.array([-.84,-.34,.42])
    intensity=0.52+0.48*np.clip(n@light,0,1)
    palette=np.array([[48,111,151],[100,179,195],[45,144,151],[200,146,68],[126,113,172],[39,122,175],
                      [93,170,145],[80,113,146],[221,146,104],[153,142,186],[26,157,153],[67,147,183]])
    if len(parts)==1:
        palette= np.array([[222,159,46]]) if len(t)>1000 else np.array([[48,130,155]])
    if len(parts) in (32,8,4):
        colors=palette[(np.arange(len(parts))+2)%len(palette)]
        base=[21,23] if len(parts)==32 else [-2,-1]
        colors[base]=palette[:2]
    else:
        colors=palette[:1]
    pixel=ray[first]
    nearest=tri[first]
    face=faces_by_piece[nearest]
    shade=intensity[nearest,None]
    im=np.full((len(z)*len(x),3),255,dtype=np.uint8)
    im[pixel]=(colors[face]*shade).astype(np.uint8)
    return im.reshape(len(z),len(x),3)

def section(parts,y,z,x):
    # Intersect horizontal rays at one elevation. The cumulative winding
    # includes overlapping pieces once, as in the 3D volume calculation.
    t=np.vstack(parts)
    r,pos,d,_=cast(t,y,np.array([z]))
    winding=np.zeros((len(y),len(x)+1),dtype=np.int32)
    np.add.at(winding,(r,np.searchsorted(x,pos)),d)
    inside=winding.cumsum(axis=1)
    assert inside.min()==0 and not np.any(inside[:,-1])
    return inside[:,:-1]>0

def figures(meshes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap
    from matplotlib import font_manager
    # One font family for Korean and Latin labels.
    plt.rcParams.update({'font.family':'NanumGothic' if any(f.name=='NanumGothic' for f in font_manager.fontManager.ttflist) else 'sans-serif',
                         'axes.unicode_minus':False,'font.size':11,'text.color':'#18364c',
                         'xtick.color':'#546c7d','ytick.color':'#546c7d','axes.labelcolor':'#546c7d',
                         'axes.edgecolor':'#9cb1bd'})
    def grid(lo,hi,d):
        return np.arange(lo,hi,d)+d/2+0.000003
    fig,axes=plt.subplots(1,5,figsize=(14.8,6.0),sharey=True)
    fig.subplots_adjust(left=.065,right=.98,top=.86,bottom=.075,wspace=.068)
    x,z=grid(-55,55,.125),grid(-5,195,.125)
    for i,(ax,(n,parts)) in enumerate(zip(axes,meshes.items())):
        image=silhouette(parts,x,z)
        ax.imshow(image,extent=(-55,55,-5,195),origin='lower',interpolation='antialiased')
        title='원본 메시' if n=='source' else {32:'32개  ·  현재',8:'8개',4:'4개',1:'1개'}[n]
        ax.set_title(title,fontsize=15,fontweight='bold',pad=8)
        ax.set_xticks([])
        ax.set_yticks([0,68,138.35,165,191.3],['0','68','138.35','165','191.3'])
        ax.spines[:].set_visible(False)
        if i==0:
            ax.spines['left'].set_visible(True)
            ax.set_ylabel('원본 바닥 기준 높이 (mm)',labelpad=10,fontsize=12)
        else:
            ax.tick_params(left=False)
        for level in [68,138.35,165]:
            if level==138.35:
                ax.axhline(level,color='#c14821',lw=1.25,ls=(0,(4,3)),alpha=.96)
            else:
                ax.hlines(level,-55,-48,color='#51677a',lw=1)
        ax.axhline(0,color='#78909c',lw=.7,ls=(0,(3,2)))
    fig.savefig(OUT/'hulls.png',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    over='#EF8633'
    miss='#1C8BAD'
    both='#D3DFE6'
    palette=ListedColormap(['white',miss,over,both])
    fig,axes=plt.subplots(2,4,figsize=(14.5,6.5))
    fig.subplots_adjust(left=.106,right=.995,top=.885,bottom=.13,hspace=.17,wspace=.095)
    section_rows=[]
    for i,(level,width,height) in enumerate([(68.,54.,34.),(165.,30.,26.)]):
        delta=.0625
        x,y=grid(-width,width,delta),grid(-height,height,delta)
        src=section(meshes['source'],y,level,x)
        for j,n in enumerate(ORDER):
            ax=axes[i,j]
            mask=section(meshes[n],y,level,x)
            im=src.astype(int)+2*mask.astype(int)
            ax.imshow(im,cmap=palette,vmin=0,vmax=3,extent=(-width,width,-height,height),origin='lower',interpolation='none')
            ax.contour(x,y,src.astype(float),levels=[.5],colors=['#335162'],linewidths=.85)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if i==0:
                ax.set_title({32:'32개  ·  현재',8:'8개',4:'4개',1:'1개'}[n],fontsize=15,pad=10,fontweight='bold')
            if j==0:
                ax.set_ylabel('허리\n68 mm' if i==0 else '병목\n165 mm',fontsize=13,
                              rotation=0,ha='center',va='center',labelpad=40,fontweight='bold')
            size=20 if i==0 else 10
            start=-width+1
            base=-height+4
            ax.plot([start,start+size],[base,base],lw=1.8,color='#18364c',solid_capstyle='butt')
            ax.text(start+size/2,base-1,f'{size} mm',fontsize=9,ha='center',va='top')
            area=delta**2
            section_rows.append(dict(height_mm=level,hulls=n,sample_mm=delta,source_mm2=src.sum()*area,
                                    extra_mm2=(mask&~src).sum()*area,miss_mm2=(src&~mask).sum()*area,
                                    iou_pct=100*(src&mask).sum()/(src|mask).sum()*1.0))
    fig.legend(handles=[Patch(facecolor=both,edgecolor='#335162',label='공통 단면'),
                        Patch(facecolor=over,label='충돌 형상이 더 큰 부분'),
                        Patch(facecolor=miss,label='충돌 형상이 놓친 부분')],
               ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.545,.005),fontsize=12)
    fig.savefig(OUT/'sections.png',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    write_csv(OUT/'sections.csv',section_rows)

def base_plot(meshes, gap=1.0):
    """Lower envelope in the XZ projection after the nominal spawn offset."""
    import matplotlib.pyplot as plt
    x=np.arange(-50.,50.,.05)+.0250003
    y=np.arange(-32.,32.,.05)+.0250001
    fig,axes=plt.subplots(1,3,figsize=(13.3,3.4),sharey=True)
    fig.subplots_adjust(left=.065,right=.993,top=.82,bottom=.195,wspace=.095)
    for ax,n,title in zip(axes,['source',32,1],['원본 메시','충돌 형상 32개 · 8개 · 4개','충돌 형상 1개']):
        t=np.vstack(meshes[n])
        ray,h,_,_=cast(t[:,:,[2,0,1]],x,y)
        low=np.full(len(x),np.inf)
        np.minimum.at(low,ray%len(x),h)
        z=low+gap
        low_min=t[:,:,2].min()+gap
        color='#AD6811' if n=='source' else '#295F83'
        ax.set_xlim(-50,50)
        ax.set_ylim(-1.55,4.)
        ax.axhspan(-2,0,facecolor='#e7eef2')
        ax.fill_between(x,z,5,where=np.isfinite(z),fc=color,alpha=.13)
        ax.fill_between(x,z,0,where=z<0,fc='#E97338')
        ax.plot(x,z,color=color,lw=1.8)
        ax.axhline(0,color='#354d60',lw=1)
        ax.axhline(1,color='#678193',lw=.85,ls='--')
        ax.set_title(title,fontsize=13,weight='bold',pad=10)
        ax.spines[:].set_visible(False)
        ax.set_xticks([-40,-20,0,20,40])
        ax.tick_params(axis='both',length=0,pad=7)
        ax.set_xlabel('가로 위치 (mm)',fontsize=10,labelpad=6)
        ax.text(0,3.15,('-' if low_min<0 else '+')+f'{abs(low_min):.3f} mm',
                ha='center',va='center',fontweight='bold',fontsize=14,
                color='#b44612' if low_min<0 else color)
        if n=='source':
            ax.text(-46,-.82,'선반',ha='left',va='center',fontsize=11,color='#52687a')
            ax.set_ylabel('선반 기준 높이 (mm)',fontsize=11)
    fig.savefig(OUT/'base.png',dpi=200,facecolor='white',bbox_inches='tight',pad_inches=.15)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=OUT/'mesh_inputs.npz')
    args=parser.parse_args()
    meshes=read_assets(args.input)
    rows=[]
    for delta in (0.25,0.125):
        rows.extend(all_results(meshes,delta))
    write_csv(OUT/'volume.csv',rows)
    write_csv(OUT/'pieces.csv',hull_summary(meshes))
    figures(meshes)
    base_plot(meshes)
