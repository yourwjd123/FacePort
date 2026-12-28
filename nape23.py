"""Reduce an inward step above the game nape, preserving the oblique level.

Only skin connected to a real posterior edge is eligible. The native skirt,
anterior face, painted hair anchors and detached geometry are immutable.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geometry import R, unit, smooth
from native22 import height
from capture import RAD, SLOPE
from sleeve import turn,weld

def field(v):
    x,_,z=v.T
    h=height(v)/RAD
    # Depth of the posterior half of the actual game interface at this x.
    rim=R[R[:,2]<-.045]
    rim=rim[np.argsort(rim[:,0])]
    base=np.interp(x,rim[:,0],rim[:,2])
    # A short extrapolation of the original outward slope. Confine the
    # effect to a recessed upper neck and release before reaching the skull.
    d=np.maximum(0,z-base+.035*RAD*smooth(h/.55))
    w=smooth((h-.115)/.16)*smooth((.91-h)/.34)
    w*=smooth((.89-np.abs(x)/RAD)/.36)*smooth((-z/RAD-.32)/.35)
    return w*np.minimum(.42*RAD,d)*smooth(d/(.075*RAD))

def soften(p,f,k,rigid,native):
    from geometry import N,angle,around
    # Recover the radial lighting frame only in the compressed strip.
    ind,ix=weld(p[:,:3])
    v=p[ind,:3];n=p[ind,3:6]
    free=np.ones(len(ind),bool)
    free[ix[:k][rigid]]=False
    free[ix[native]]=False
    ids=np.flatnonzero(free&(height(v)<1.1*RAD))
    if len(ids)==0:return 0
    q=angle(v[ids]);h=height(v[ids])/RAD
    axis=unit(around(R,q,N))
    facing=(axis*n[ids]).sum(1)
    back=smooth((-np.cos(q)-.25)/.45)
    w=(1.-smooth((h-.29)/.57))*smooth((h-.035)/.14)*smooth((facing-.10)/.60)
    locked=np.zeros(len(ind),bool)
    locked[ix[:k][rigid]]=True
    if not np.any(locked):return 0
    weight=cKDTree(v[locked]).query(v[ids])[0]
    w*=(.78+.17*back)*smooth(weight/(.24*RAD))
    delta=np.zeros_like(n);delta[ids]=(axis-n[ids])*w[:,None]
    live=np.linalg.norm(delta,axis=1)>1.e-8
    local=f[live[ix[f]].any(1)]
    fn=unit(turn(p[:,:3],local))
    old=(fn*p[local,3:6].mean(1)).sum(1)
    for _ in range(12):
        use=live[ix]
        proposed=p[:,3:6].copy()
        proposed[use]=unit(n[ix[use]]+delta[ix[use]])
        after=(fn*proposed[local].mean(1)).sum(1)
        bad=after<np.minimum(.1,old-.01*np.abs(old))-1.e-10
        if not bad.any():
            p[use,3:6]=proposed[use]
            return int(use.sum())
        live[np.unique(ix[local[bad]])]=False
    return 0

def finish(mesh,locks,tr):
    result=ease(mesh,locks,tr)
    if not tr.get('missing') and (tr['fit'].get('nape23') or tr['fit'].get('compression',0)>0):
        p,f,r,b,_=result
        base=tr['native']
        fixed=np.r_[r,base['target'],base['top'],np.asarray(base['layers']).ravel()]
        tr['fit']['neckFrame23']=soften(p,f,int(np.flatnonzero(b)[0]),tr['rigid'],fixed)
    return result

def ease(mesh,locks,tr):
    from neck20 import crossings, folded
    p,f,r,b,U=mesh
    if tr.get('missing'):return mesh
    k=int(np.flatnonzero(b)[0])
    upper=k+np.arange(len(U))
    v=p[:,:3]
    ids=np.flatnonzero((v[:,2]<-.32*RAD)&(np.abs(v[:,0])<.89*RAD)&(height(v)<.91*RAD))
    d=field(v[ids])
    if d.max(initial=0.)<.08*RAD:return mesh
    # Use welded connectivity so UV splits receive exactly the same change.
    ind,ix=weld(v)
    edges=ix[f]
    graph=coo_matrix((np.ones(edges.size),(edges.ravel(),np.roll(edges,1,axis=1).ravel())),shape=(len(ind),)*2)
    component=connected_components(graph,directed=False)[1][ix]
    ids=ids[(d>1.e-10)&np.isin(component[ids],component[upper])]
    if not len(ids):return mesh
    if np.intersect1d(ids,np.r_[r,tr['native']['target'],tr['native']['top']]).size:return mesh
    if locks is not None and cKDTree(locks[0][:,:3]).query(v[ids])[0].min()<2.e-5:return mesh
    active=np.zeros(len(p),bool);active[ids]=True
    touched=active[f].any(1)
    faces=f[touched]
    current=turn(v,faces)
    # The shear maps (y,z) -> (y+slope*d,z-d); oblique level is
    # invariant. Transport authored normals by the same Jacobian.
    axis=np.array([0.,SLOPE,-1.])
    eps=RAD*1.e-6
    x=v[ids];d=field(x)
    gradient=np.stack([(field(x+a)-field(x-a))/(2*eps) for a in np.eye(3)*eps],axis=1)
    old=p[ids,3:6]
    original=folded(p,f,np.flatnonzero(touched))
    if len(original):return mesh
    for strength in (.91,.8,.65,.48,.32):
        det=1.+strength*(gradient@axis)
        if det.min()<.055:continue
        q=p.copy()
        q[ids,:3]+=strength*d[:,None]*axis
        q[ids,3:6]=unit(old-gradient*(strength*(old@axis)/det)[:,None])
        geom=turn(q[:,:3],faces)
        if np.any((geom*current).sum(1)<=0.):continue
        if len(folded(q,f,np.flatnonzero(touched))):continue
        if crossings(q,f,touched):continue
        if locks is not None:
            # The safety check is deliberately conservative around hair.
            from neck_intersections import contacts
            hair=locks[0][locks[1],:3]
            near=q[faces,:3]
            local=hair[(hair.max(1)>=near.min((0,1))).all(1)&(hair.min(1)<=near.max((0,1))).all(1)]
            if len(local) and any(True for _ in contacts(np.concatenate([near,local]),np.arange(len(near)+len(local))<len(near),len(near))):continue
        tr['rigid'][active[:k]]=False
        count=int((~tr['rigid']).sum())
        tr['fit'].update(nape23=dict(adjusted=len(ids),strength=strength,depth=float(d.max()*strength)),
                         rigid_count=k-count,compressedPoints=count,protected_count=k-count)
        return q,f,r,b,q[upper,:3].copy()
    return mesh
