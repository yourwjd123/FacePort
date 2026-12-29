"""Static nearest-collar constraints in PlayHome head-local metres.

Independent from clear.bin, the moving torso/clothing field. Use the final
float32 streams so an offline audit and an ordinary build have identical input.
"""
from pathlib import Path
import json,struct
import numpy as np
from scipy.spatial import cKDTree

RANGE=.025

def _read(path):
    with path.open('rb') as f:
        magic,n,t=struct.unpack('<8sii',f.read(16))
        if (magic!=b'FPHEAD01' or not 0<n<=500000 or not 0<t<=1000000 or
            path.stat().st_size!=16+40*n+12*t):
            raise ValueError('头模二进制数据尺寸异常，请重新计算。')
        p=np.fromfile(f,'<f4',n*3).reshape(n,3).astype(float)
        f.seek(20*n,1)
        faces=np.fromfile(f,'<i4',3*t).reshape(t,3)
        f.seek(4*n,1)
        weight=np.fromfile(f,'<f4',n)
    assert np.isfinite(p).all() and np.isfinite(weight).all()
    assert faces.min()>=0 and faces.max()<n
    return p,faces,weight

def _dot(a,b):return np.einsum('ij,ij->i',a,b)

def _nearest(q,tri):
    """Orthogonal projection on each face, or on its three closed edges."""
    a,b,c=tri.transpose(1,0,2)
    x=b-a;y=c-a;d=q-a
    xx=_dot(x,x);xy=_dot(x,y);yy=_dot(y,y)
    xd=_dot(x,d);yd=_dot(y,d)
    det=xx*yy-xy*xy
    safe=det>1.e-14*xx*yy
    inv=np.divide(1.,det,where=safe,out=np.zeros_like(det))
    u=(xd*yy-yd*xy)*inv;v=(yd*xx-xd*xy)*inv
    inside=safe&(u>=0)&(v>=0)&(u+v<=1)
    sep=d-x*u[:,None]-y*v[:,None]
    best=np.where(inside,_dot(sep,sep),np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        e=end-start
        f=q-start
        w=np.clip(_dot(e,f)/np.maximum(1.e-30,_dot(e,e)),0.,1.)
        residual=f-e*w[:,None]
        d2=_dot(residual,residual)
        take=d2<best
        sep[take]=residual[take];best[take]=d2[take]
    return best,sep

def field(hp,w,tri):
    gap=np.zeros(len(hp))
    axis=np.tile([0.,0.,1.],(len(hp),1))
    center=tri.mean(axis=1)
    radius=np.linalg.norm(tri-center[:,None,:],axis=2).max(axis=1)
    tree=cKDTree(center)
    outer=cKDTree(tri.reshape(-1,3))
    ids=np.flatnonzero((w>0)&(hp>=tri.min((0,1))-RANGE).all(1)&(hp<=tri.max((0,1))+RANGE).all(1))
    for block in range(0,len(ids),256):
        ix=ids[block:block+256]
        pts=hp[ix]
        # The closest triangle cannot be farther than its closest vertex.
        # A triangle outside this distance plus its radius cannot contribute.
        bound=np.minimum(outer.query(pts)[0],RANGE)+1.e-10
        near=tree.query_ball_point(pts,bound+radius.max(),return_sorted=True)
        rows=np.repeat(np.arange(len(ix)),list(map(len,near)))
        if not len(rows):continue
        cols=np.concatenate(near).astype(int)
        d=pts[rows]-center[cols]
        keep=_dot(d,d)<=(radius[cols]+bound[rows])**2
        rows=rows[keep];cols=cols[keep]
        dist2,sep=_nearest(pts[rows],tri[cols])
        best=np.full(len(ix),np.inf)
        np.minimum.at(best,rows,dist2)
        take=(dist2==best[rows])&(dist2<RANGE**2)&(dist2>1.e-20)
        chosen=ix[rows[take]]
        gap[chosen]=np.sqrt(dist2[take])
        axis[chosen]=sep[take]/gap[chosen,None]
    assert np.isfinite(axis).all() and np.allclose(np.linalg.norm(axis,axis=1),1.)
    assert not gap[w<=0].any()
    return axis,gap

def write(stage):
    stage=Path(stage)
    m=json.loads((stage/'metrics.json').read_bytes())
    if not m['clearance'].get('partial'):return
    hp,_,weights=_read(stage/'hair.bin')
    p,t,_=_read(stage/'head.bin')
    mesh=m['mesh']
    collar=t[(t.min(1)>=mesh['sourcePoints'])&(t.max(1)<mesh['points'])]
    assert len(collar)==mesh['bridgeTris'] and len(collar)>0
    n,gap=field(hp,weights,p[collar])
    with (stage/'neckguard.bin').open('wb') as f:
        f.write(struct.pack('<i',len(hp)))
        f.write(n.astype('<f4').tobytes())
        f.write(gap.astype('<f4').tobytes())
    return dict(collar=len(collar),points=len(hp),active=int((gap>0).sum()),
                inner=int(((gap>0)&(gap<=.016)).sum()),nearMM=float(gap[gap>0].min()*1e3) if gap.any() else None)

