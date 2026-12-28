"""Residual clearance against the calibrated bust and the side of the collar."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from geometry import R,height,smooth,angle,around
from hairclear21 import RADIUS as rb,_envelope,_expand,_preserve_shape,clearance


@lru_cache(maxsize=1)
def _bust():
    from miwa24 import body
    p,t,_,n=body()
    q=[];u=[]
    for j in range(6):
        for k in range(6-j):
            b=np.array([j,k,5-j-k])/5.
            q.append(b@p[t])
            u.append(b@n[t])
    return cKDTree(np.vstack(q)),np.vstack(u),float(p[:,1].min())


def gap(x):
    # An open crop must not act like a solid wall below the chest.
    tree,n,y=_bust()
    d,k=tree.query(x,k=5)
    w=1./(d**2+(.025*rb)**2)
    w/=w.sum(1,keepdims=True)
    c=np.einsum('ij,ijk->ik',w,tree.data[k])
    normal=np.einsum('ij,ijk->ik',w,n[k])
    normal/=np.maximum(1.e-10,np.linalg.norm(normal,axis=1)[:,None])
    g=((x-c)*normal).sum(1)
    near=(d[:,0]<rb*1.25)&(x[:,1]>y-.52*rb)
    return np.where(near,g,3.*rb),normal


def _accept(raw,v,t,free,field):
    affected=np.linalg.norm(field,axis=1)>1e-12
    if not affected.any():return v
    check=affected&free
    if check.any():
        base=clearance(v[check])[0]
        before=gap(v[check])[0]
    for factor in (1.,.72,.42,.21):
        d=v-raw+factor*field
        d*=np.minimum(1.,1.08*rb/np.maximum(1.e-10,np.linalg.norm(d,axis=1)))[:,None]
        d[~affected]=(v-raw)[~affected]
        if _preserve_shape(raw,t,d)!=1.:continue
        p=raw+d
        if check.any():
            # Keep both sets of shoulder contacts no worse than the original pass.
            if np.count_nonzero(clearance(p[check])[0]<0)>np.count_nonzero(base<0):continue
            if np.count_nonzero(gap(p[check])[0]<0)>np.count_nonzero(before<0):continue
        return p
    return v


def _lower(raw,v,t,w,i,free,o,move):
    q=v[free]
    g,n=gap(q)
    sweep=_envelope(q,w[free],i[free],n)
    depth=height(raw[free]-move,o)-(raw[free]-move)[:,1]
    need=sweep+.07*rb-g
    hot=(need>0)&(depth>.32*rb)&(g<.95*rb)
    if not hot.any():return v
    step=_expand(q,q[hot],n[hot]*np.minimum(need[hot],.53*rb)[:,None])
    step*=smooth(depth/(1.1*rb))[:,None]
    full=np.zeros_like(raw)
    full[free]=step
    return _accept(raw,v,t,free,full)


def _neck(raw,v,t,free,hold,rim):
    # Estimate the oblique neck wall from the same radial stations as the
    # native attachment. Leave the entire scalp and shared interface fixed.
    lip=around(R,angle(raw),R)
    axis=np.array([0.,0.,-.045])
    rho=np.linalg.norm((raw-axis)[:,[0,2]],axis=1)
    edge=rho-np.linalg.norm((lip-axis)[:,[0,2]],axis=1)
    dy=abs(raw[:,1]-lip[:,1])/rb
    k=np.flatnonzero((edge<.20*rb)&(edge>-.25*rb)&(dy<.44))
    if not len(k):return v
    q=raw[k]
    dist=cKDTree(hold).query(q)[0]
    radial=q-axis
    radial[:,1]=0.
    radial/=np.maximum(1.e-12,np.linalg.norm(radial,axis=1)[:,None])
    correction=(.045*rb-edge[k]).clip(0.,.105*rb)
    correction*=smooth((.42-dy[k])/.21)
    correction*=smooth((dist-2e-5)/(.13*rb))
    # A compressed sleeve can separate a thin paint-selected side ribbon
    # from the skin. Allow a rest-only correction at straddling faces.
    # These vertices stay attached to the skull with their original weights.
    bounds=edge[t]
    cross=(bounds.min(1)<=0)&(bounds.max(1)>0)&(~free[t]).all(1)&(dy[t].min(1)<.44)
    if cross.any():
        near=cKDTree(raw[np.unique(t[cross])]).query(q)[0]
        correction[~free[k]]*=smooth((.36*rb-near[~free[k]])/(.16*rb))
    else:
        correction[~free[k]]=0.
    near=cKDTree(rim).query(q)[0]
    lift=.014*rb*smooth(1.-near/(.16*rb))*smooth((dist-2e-5)/(.10*rb))*free[k]
    field=np.zeros_like(v)
    field[k]=radial*np.maximum(lift,correction)[:,None]
    return _accept(raw,v,t,free,field)


def supplement(locks,raw,o,move,hold,rim,info):
    v,t,_,_,w,i,_=locks
    free=(w*(i!=15)).sum(1)>0.
    if not free.any():return
    q=_lower(raw,v,t,w,i,free,o,move)
    q=_neck(raw,q,t,free,hold,rim)
    total=np.linalg.norm(q-raw,axis=1)
    assert total.max()<=1.08*rb+1.e-9
    rest=total[~free]
    assert rest.max(initial=0.)<=.105*rb+1.e-9
    info.update(miwaExtra=float(np.linalg.norm(q-v,axis=1).max()),
                restSidePoints=int(np.count_nonzero(rest>1e-9)),
                restSideMax=float(rest.max(initial=0.)),
                shifted=int(np.count_nonzero(total>1e-6)),maxShift=float(total.max()),
                insideAfter=int(np.count_nonzero(clearance(q[free])[0]<0)))
    v[:]=q

