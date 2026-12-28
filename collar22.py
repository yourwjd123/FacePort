"""Adapt the lower source neck to the native ring in oblique coordinates."""
import numpy as np
from geometry import require, unit, smooth, R
from native22 import height

def shorten(S,F,U,real,move,fit):
    from capture import SLOPE, RAD
    from neck16 import shorten as axial
    from sleeve import turn
    if real<len(U):
        return axial(S,F,U,real,move,fit)
    start=height(U)
    V=S[:,:3]
    require(start.min()>-1.25*RAD,'裁线过低，请抬高到衣领以上。')
    floor=RAD*(.17+.07*smooth(.8-(U[:,2]+.045)/RAD))
    # Positive part with a quadratic shoulder and a continuous derivative.
    # A second inclination gives the nape room without moving the jaw.
    front=V[V[:,2]>R[:,2].max()+.49*RAD]
    limit=np.min(height(front)+.24*(front[:,2]+.045),initial=.84*RAD)-.01*RAD
    # Pivot about the protected anterior half-space. Retain the original
    # reach at the nape, where the neck must reverse into the occiput.
    pivot=R[:,2].max()+.49*RAD
    tilt=min(.42,6.*(.83*RAD-limit)/(pivot-R[:,2].min()))
    def depth(x):
        d=limit-height(x)-.24*(x[:,2]+.045)+tilt*(pivot-x[:,2])
        eps=.12*RAD
        return np.where(d>eps,d-eps*.5,np.maximum(0.,d)**2/(2*eps))
    gap=depth(U)
    gain=np.max((floor-start)/np.maximum(.04*RAD,gap))
    if gain<=0:
        fit.update(compression=0.,compressedPoints=0)
        return np.zeros(len(S),bool)
    back=R[:,2].min()-U[:,2].min()
    dz=np.clip(back/np.max(floor-start),-.84,0.)
    factor=np.clip((np.ptp(R[:,0])/np.ptp(U[:,0])-1),-.12,.24)
    forward=R[:,2].max()+.25*RAD
    zmin=U[:,2].min()
    require(forward-zmin>.15*RAD,'颈圈偏离身体中心，请校正头模的前后位置。')
    def displace(x):
        u=depth(x)*gain
        z=dz*u*np.clip((forward-x[:,2])/(forward-zmin),0.,1.3)
        dx=.68*factor*x[:,0]*u/(.31*RAD)
        return np.c_[dx,u-SLOPE*z,z]
    amount=gain*depth(V)
    change=amount>0
    require(not np.any(change&(V[:,2]>R[:,2].max()+.49*RAD)),'颈部调整触及下颌，请校正头部比例或抬高裁线。')
    require(gain<.93 and np.all(gap[start<floor]>0),'截面过低，请上移至衣领上方。')
    before=turn(V,F)
    pts=V[change].copy()
    eps=1e-6*RAD
    J=np.stack([(displace(pts+a)-displace(pts-a))/(2*eps) for a in np.eye(3)*eps],axis=1)+np.eye(3)
    # Inverse transpose of the same continuous field for every UV copy.
    require(np.all(np.linalg.det(J)>.02),'颈带局部空间不足，请抬高裁线或微调前后位置。')
    S[change,3:6]=unit(np.linalg.solve(J,S[change,3:6,None])[:,:,0])
    V[change]+=displace(pts)
    U+=displace(U)
    after=turn(V,F)
    valid=(before*before).sum(1)>1.e-25
    require(np.all((before*after).sum(1)[valid]>0),'颈部局部压缩会造成翻面，请抬高侧后方裁线。')
    fit.update(compression=float(amount.max()),compressedPoints=int(change.sum()),neckDepth=float(dz),gain=float(gain))
    return change

def lighting(out,faces,skin,start,h,rigid,first,rad):
    """Share the light gradient across both charts of the compressed neck.

    Only the connected deformed skin and generated taper participate. Keep
    sharp folds and protected vertices out of the stencil. The original
    lower frame, UVs and every position remain fixed.
    """
    from geometry import N,around,angle
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from sleeve import weld,turn
    ind,ix=weld(out[:,:3])
    x=out[ind,:3];n=out[ind,3:6]
    a=ix[start:start+h]
    t=ix[faces[:skin]]
    ok=np.zeros(len(x),bool)
    ok[ix[:start][~rigid]]=True
    ok[ix[:start][rigid]]=False
    edge=np.unique(np.sort(np.c_[t.ravel(),np.roll(t,1,axis=1).ravel()],axis=1),axis=0)
    edge=edge[ok[edge].all(1)]
    if not len(edge):return 0
    cost=np.linalg.norm(x[edge[:,0]]-x[edge[:,1]],axis=1)
    graph=coo_matrix((cost,edge.T),shape=(len(x),len(x))).tocsr()
    width=.29*rad
    dist=dijkstra(graph,directed=False,indices=a,min_only=True,limit=width)
    keep=np.flatnonzero((dist<width)&ok)
    q=angle(x[keep])
    axis=unit(around(R,q,N))
    facing=(axis*n[keep]).sum(1)
    gain=(.88-.54*smooth((np.cos(q)-.28)/.55))*smooth((facing+.06)/.57)
    gain*=1-smooth(dist[keep]/width)
    delta=np.zeros_like(n)
    delta[keep]=(axis-n[keep])*gain[:,None]
    tail=ix[first+5*h:first+6*h]
    upper=n[a]+delta[a]
    span=height(x[a])-height(x[tail])
    for j in range(5):
        ids=ix[first+j*h:first+(j+1)*h]
        weight=np.clip((height(x[ids])-height(x[tail]))/np.maximum(.005*rad,span),0.,1.)
        # Rotate the radial frame with the actual azimuth. A uniform
        # row index would compress the gradient near the two end rings.
        weight=smooth(weight)[:,None]
        q=angle(x[ids])
        target=around(x[a],q,upper)*weight+around(x[tail],q,n[tail])*(1-weight)
        delta[ids]=unit(target)-n[ids]
    live=np.linalg.norm(delta,axis=1)>1.e-10
    local=faces[live[ix[faces]].any(1)]
    if not len(local):return 0
    fn=unit(turn(out[:,:3],local))
    before=(fn*out[local,3:6].mean(1)).sum(1)
    for _ in range(16):
        use=live[ix]
        proposed=out[:,3:6].copy()
        proposed[use]=unit(n[ix[use]]+delta[ix[use]])
        after=(fn*proposed[local].mean(1)).sum(1)
        bad=after<np.minimum(.10,before-.01*np.abs(before))-1.e-10
        if not bad.any():
            out[use,3:6]=proposed[use]
            return int(use.sum())
        blocked=np.unique(ix[local[bad]])
        live[blocked]=False
    return 0
