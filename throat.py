"""Follow the visible anterior neck surface past both UV boundaries.

All distances use the radius of the native opening. Never infer a source
vertex id from the particular input. V,T are temporarily welded for adjacency.
"""
import numpy as np
from geometry import angle,unit,smooth,around,R,N,require
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def sections(V,T,bottom,scale):
    # March on connected section edges starting at the actual body opening.
    # An extremum of the entire mesh would mix the jaw, hair, and hidden skirt.
    in_band=(V[:,2]>-.2*scale)&(V[:,1]<R[:,1].max()+.55*scale)
    tri=T[in_band[T].any(1)]
    on_lip=np.zeros(len(V),bool)
    on_lip[bottom]=True
    pos=V+[0,0,.045]
    dst=.45*scale
    values=[]
    for a in range(-60,61,5):
        # Avoid planes running exactly along central edges of symmetrical meshes.
        t=np.deg2rad(a+.004)
        side=pos[:,0]*np.cos(t)-pos[:,2]*np.sin(t)
        radius=pos[:,0]*np.sin(t)+pos[:,2]*np.cos(t)
        right=side[tri]>0
        keep=right.any(1)&~right.all(1)&(radius[tri].max(1)>0)
        f=tri[keep]
        if not len(f):continue
        u,v=f.ravel(),np.roll(f,1,axis=1).ravel()
        cross=(side[u]>0)!=(side[v]>0)
        u,v=u[cross],v[cross]
        lip=np.flatnonzero(on_lip[u]&on_lip[v])
        if len(lip)!=1:continue
        keys=np.minimum(u,v)*np.int64(len(V))+np.maximum(u,v)
        adj={}
        for i,key in enumerate(keys):adj.setdefault(key,[]).append(i)
        w=side[u]/(side[u]-side[v])
        r=radius[u]+w*(radius[v]-radius[u])
        y=V[u,1]+w*(V[v,1]-V[u,1])
        i=int(lip[0])
        high=r[i]
        length=drop=0.
        for _ in range(len(f)):
            j=i^1
            ds=np.hypot(y[i]-y[j],r[i]-r[j])
            next_r=r[i]+(r[j]-r[i])*min(1.,(dst-length)/max(ds,1.e-12))
            high=max(high,next_r)
            drop=max(drop,high-next_r)
            length+=ds
            if length>=dst:break
            others=adj[keys[j]]
            if len(others)!=2:break
            i=others[0] if j==others[1] else others[1]
        if length>=dst:
            values.append((a,float(drop)))
    if len(values)<21 or not any(a==0 for a,d in values):
        return dict(count=len(values),samples=values,unresolved=True)
    data=np.array([v for a,v in values])
    return dict(count=len(values),center=dict(values)[0],peak=float(data.max()),
                p90=float(np.quantile(data,.9)),mean=float(data.mean()),samples=values)


def repair(V,T,flag,upper,bottom,scale):
    before=sections(V,T,bottom,scale)
    info=dict(radius=scale,before=before,after=before,active=False)
    if before.get('unresolved') or (before['p90']<.03*scale and before['peak']<.055*scale):
        return V,info
    best=V
    # A long smoothing kernel can pull a narrow strip towards fixed jaw anchors.
    # If that leaves an excessive dip, retry with shorter spatial support.
    for spread,decay in ((.07,.072),(.04,.052)):
        candidate,trial=solve(V,T,flag,upper,bottom,scale,spread,decay,before)
        after=trial['after']
        if (after['peak']+after['p90'])<(info['after']['peak']+info['after']['p90']) or acceptable(after,scale):
            best,info=candidate,trial
        if acceptable(after,scale):break
    return best,info

def acceptable(profile,scale):
    return (not profile.get('unresolved') and profile['p90']<.035*scale
            and profile['peak']<.055*scale)

def solve(V,T,flag,upper,bottom,scale,spread,decay,before):
    from sleeve import star,turn
    info=dict(radius=scale,before=before,after=before,active=False,spread=spread,decay=decay)
    # Only use vertices belonging to the existing movable source neck patch.
    # Preserve the body ring, generated band, face, rigid hair and UV copies.
    q=angle(V)
    front=np.cos(q)
    ray=np.c_[np.sin(q),np.zeros(len(q)),front]
    anchor=around(V[upper],q,V[upper])
    h=(V[:,1]-anchor[:,1])/scale
    radial=((V-anchor)*ray).sum(1)/scale
    normal=unit(around(R,q,N))
    slope=np.clip(-normal[:,1]/np.maximum(.5,(normal*ray).sum(1)),0.,.42)
    height=np.clip(h,0.,1.)
    floor=slope*(.05*height+.95*decay*(-np.expm1(-height/decay)))
    window=smooth((front+.075)/.49)*(1-smooth((h-.32)/.21))*smooth((radial+.27)/.12)*smooth(h/.065)
    window[~flag]=0.
    deficit=floor-radial
    # Rounded positive part avoids introducing a hard contour at zero.
    b=.05
    added=.99*window*np.where(abs(deficit)<b,(deficit+b)**2/(4*b),np.maximum(0.,deficit))
    ids=np.flatnonzero((window>.005)&(radial<.14))
    require(len(ids)>2,'颈前回缩且可用的过渡面不足，请降低裁线或减小头部下移量。')
    goal=V+ray*(added*scale)[:,None]
    # Minimize integrated squared curvature in a strip on the actual surface.
    # Keep positions outside it fixed, including neighbours across both ends.
    L,area=star(goal,T)
    mass=np.maximum(area,(scale*.005)**2)
    rows=np.flatnonzero((np.abs(L[:,ids]).sum(1).A1>0))
    L=L[rows]
    H=L.T@diags((scale*spread)**4/mass[rows])@L
    K=H[ids][:,ids]+diags(mass[ids]/np.maximum(window[ids],.01)**2)
    goal[ids]+=spsolve(K.tocsc(),-(H[ids]@goal))
    moving=np.linalg.norm(goal-V,axis=1)
    require(np.isfinite(moving).all() and moving.max()<.19*scale,
            '源颈与身体的截面差过大，请调整头部比例或前后位置。')
    # Backtrack instead of permitting an inverted triangle on a sparse input.
    local=T[(moving[T]>0).any(1)]
    original=turn(V,local)
    best=V
    for frac in (1.,.85,.7,.55):
        candidate=V+frac*(goal-V)
        if np.any((turn(candidate,local)*original).sum(1)<.08*(original**2).sum(1)):continue
        after=sections(candidate,T,bottom,scale)
        if not after.get('unresolved') and after['peak']<before['peak'] and after['p90']<=before['p90']:
            best=candidate
            info.update(active=True,after=after,blend=frac,moved=int(np.count_nonzero(moving)),
                        maxShift=float(moving.max()*frac))
            break
    return best,info

def check_final(profile,scale):
    require(not profile.get('unresolved'),
            '无法从身体接口连续追踪到颌下，请调整裁线，避开衣领、头发和网格开口。')
    require(acceptable(profile,scale),
            '前颈仍有明显凹折。请先降低前侧裁线，或在「校正朝向、大小与位置」中略向前移动头模。')

