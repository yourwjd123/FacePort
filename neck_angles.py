"""Offline measurements of neck geometry in exported A.npz files. No game access."""
from pathlib import Path
import json, argparse
import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
REF=HERE/'assets'
# Use canonical R1 native body and head, not trial-generated body assets.
TOL=1e-5
SLOPE=.557
CENTER=np.array([0.,0.,-.045])

def unit(v):return v/np.maximum(1e-20,np.linalg.norm(v,axis=-1,keepdims=True))
def deg(x,y):return np.degrees(np.arccos(np.clip((unit(x)*unit(y)).sum(-1),-1,1)))
def height(p):return p[...,1]+SLOPE*p[...,2]
def regions(z):
    return dict(all=np.ones(len(z),bool),front=z>.17,side=np.abs(z)<=.17,rear=z<-.17)
def stats(x,w=None):
    if not len(x):return None
    return dict(avg=float(np.average(x,weights=w)),p95=float(np.quantile(x,.95)),peak=float(np.max(x)))
def normal(p,t):
    a,b,c=p[t].transpose(1,0,2)
    return unit(np.cross(b-a,c-a))

def table(f,ids):
    """Edge -> [(face index, oriented vertex pair)]. Pair order uses geometric ids."""
    z={}
    for j in range(3):
        i,k=f[:,j],f[:,(j+1)%3]
        for l in np.where((ids[i]>=0)&(ids[k]>=0)&(ids[i]!=ids[k]))[0]:
            a,b=i[l],k[l]
            if ids[a]>ids[b]:a,b=b,a
            z.setdefault((ids[a],ids[b]),[]).append((l,[a,b]))
    return z

def correspond(p,to,tol):
    d,idx=cKDTree(to).query(p)
    idx[d>tol]=-1
    return idx

def measure(surf0,surf1,keys=None):
    """Side 0 = skin or body, side 1 = generated band."""
    (_,_,_,edges0),(_,_,_,edges1)=surf0,surf1
    if keys is None:keys={k for k,e in edges1.items() if len(e)==1}
    pairs=sorted(k for k in keys if len(edges0.get(k,()))==len(edges1.get(k,()))==1)
    out={'expected':len(keys),'matched':len(pairs)}
    if not pairs:return out
    def take(s):
        p,n,fn,e=s
        j,v=[np.asarray(k) for k in zip(*(e[k][0] for k in pairs))]
        return p[v],n[v],fn[j]
    a,an,af=take(surf0);b,bn,bf=take(surf1)
    m=b.mean(1)
    length=np.linalg.norm(b[:,0]-b[:,1],axis=1)
    angles=deg(af,bf)
    bend0=deg(af,an.mean(1));bend1=deg(bf,bn.mean(1))
    for label,sel in regions(m[:,2]).items():
        if not sel.any():continue
        w=length[sel]
        out[label]=dict(edges=int(sel.sum()),length=float(w.sum()),
            max_gap=float(np.linalg.norm(a[sel]-b[sel],axis=-1).max()),
            max_normal_delta=float(deg(an[sel],bn[sel]).max()),
            angle=stats(angles[sel],w),outside_error=stats(bend0[sel],w),band_error=stats(bend1[sel],w),
            max_at=m[sel][angles[sel].argmax()].tolist())
    return out

def sections(p,f,samples=72):
    """Oriented intersections of the transition band with radial half planes.

    Score y and native oblique height y+.557z separately. A reversed segment
    is evidence of a fold or overhang, not in itself proof of self-intersection.
    """
    X=p[f]-CENTER
    fn=normal(p,f)
    rows=[]
    for k in range(samples):
        a=2*np.pi*(k+.413)/samples
        rad=np.array([np.sin(a),0,np.cos(a)])
        cut=np.array([rad[2],0,-rad[0]])
        d=X@cut
        d2=np.roll(d,-1,1)
        r,c=np.where((d>0)!=(d2>0))
        if not len(r):continue
        i=r[::2];assert np.array_equal(i,r[1::2])
        v=X[r,c];w=X[r,(c+1)%3]
        hits=v+(w-v)*(d[r,c]/(d[r,c]-d2[r,c]))[:,None]
        x,y=hits.reshape(-1,2,3).transpose(1,0,2)
        keep=(x@rad>0)&(y@rad>0)
        if not keep.any():continue
        x,y,i=x[keep],y[keep],i[keep]
        reverse=((y-x)*np.cross(fn[i],cut)).sum(1)<0
        x[reverse],y[reverse]=y[reverse],x[reverse]
        low=x[np.argmin(height(x))]
        ds=height(y-x);dy=(y-x)[:,1]
        dr=(y-x)@rad
        length=np.linalg.norm(y-x,axis=1)
        if np.sum(length)<1e-9:continue
        rows.append(dict(degrees=float(np.rad2deg(a)),z=float(low[2]+CENTER[2]),
            negative_s=float(np.maximum(-ds,0).sum()),negative_y=float(np.maximum(-dy,0).sum()),
            net_s=float(ds.sum()),net_y=float(dy.sum()),net_r=float(dr.sum()),
            excess_r=float(abs(dr).sum()-abs(dr.sum())),length=float(length.sum()),
            min_slope=float((ds/np.maximum(1e-12,length)).min())))
    out={'sampled':samples,'intersections':len(rows)}
    for key,sel in regions(np.array([v['z'] for v in rows])).items():
        if not sel.any():continue
        arr=lambda s: np.array([v[s] for v in rows])[sel]
        out[key]=dict(count=int(sel.sum()),nonmonotone_s=int((arr('negative_s')>TOL).sum()),
                    nonmonotone_y=int((arr('negative_y')>TOL).sum()),worst_reverse_s=float(arr('negative_s').max()),
                    min_net_s=float(arr('net_s').min()),mean_net_s=float(arr('net_s').mean()),
                    min_net_y=float(arr('net_y').min()),radial_excess=stats(arr('excess_r')),
                    worst_reverse_at=float(arr('degrees')[arr('negative_s').argmax()]))
    return out

def near_upper(p,f,n,ids,top):
    """Source triangles immediately incident to the upper border."""
    touched=np.isin(ids,np.array(list(top)).ravel())
    near=f[touched[f].any(1)]
    if not len(near):return {}
    fn=normal(p,near)
    m=p[near].mean(1)
    err=deg(fn,n[near].mean(1))
    area=np.linalg.norm(np.cross(p[near[:,1]]-p[near[:,0]],p[near[:,2]]-p[near[:,0]]),axis=1)
    out={'profiles':sections(p,near)}
    for name,mask in regions(m[:,2]).items():
        if not mask.any():continue
        out[name]=dict(triangles=int(mask.sum()),opposing=int((err[mask]>=90).sum()),
                       area_weighted_frame_error=stats(err[mask],area[mask]),
                       max_at=m[mask][np.argmax(err[mask])].tolist())
    return out

def metrics(p,f,n,ring,band):
    R=p[ring]
    t=f[band];base=f[~band]
    # Snap coincident UV seam copies only for adjacency; geometry is unchanged.
    unique=np.unique(p[np.unique(t)],axis=0)
    ids=correspond(p,unique,1e-6)
    outer=correspond(unique,R,TOL)>=0
    ed=table(t,ids)
    top={k for k,v in ed.items() if len(v)==1 and not outer[list(k)].all()}
    upper=measure((p,n,normal(p,base),table(base,ids)),(p,n,normal(p,t),ed),top)
    bp,bt,_,bn=np.load(REF/'neck.npz').values()
    bi=correspond(bp,R,TOL)
    # Body also has a hidden inward skirt. Select the triangle extending down.
    keep=(bi[bt]>=0).sum(1)==2
    third=np.argmin(bi[bt],axis=1)
    y=height(bp[bt]);other=y[np.arange(len(bt)),third]
    keep &= other<(y.sum(1)-other)/2
    body=bt[keep]
    h=correspond(p,R,TOL)
    bottom=measure((bp,bn,normal(bp,body),table(body,bi)),
                   (p,n,normal(p,t),table(t,h)),{tuple(sorted((i,(i+1)%len(R)))) for i in range(len(R))})
    internal=[v for v in ed.values() if len(v)==2]
    j,k=np.array([[x[0],y[0]] for x,y in internal]).T
    fn=normal(p,t)
    at=p[np.array([v[0][1] for v in internal])]
    angle=deg(fn[j],fn[k]);length=np.linalg.norm(at[:,1]-at[:,0],axis=1)
    core={name:stats(angle[s],length[s]) for name,s in regions(at.mean(1)[:,2]).items()}
    return dict(upper=upper,lower=bottom,band_internal=core,sections=sections(p,t),skin_patch=near_upper(p,base,n,ids,top),
                opposing_band_faces=int(((fn*n[t].mean(1)).sum(1)<=0).sum()))

def analyze(filename):
    with np.load(filename,allow_pickle=False) as a:
        return metrics(a['p'],a['t'],a['n'],a['ring'],a['group']==1)
