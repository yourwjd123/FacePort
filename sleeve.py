"""Fair a single sleeve from the body interface to the user's jaw.
Separate UV charts do not define surface breaks. All units relative to the body rim.
"""
from fit4 import *
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import CubicSpline

def periodic(theta,v,q):
    order=theta.argsort()
    xx=theta[order];yy=v[order]
    return CubicSpline(np.r_[xx,xx[0]+2*np.pi],np.concatenate([yy,yy[:1]]),bc_type='periodic')(q)

def weld(P):
    _,ind,ids=np.unique(P.round(6),axis=0,return_index=True,return_inverse=True)
    return ind,ids.ravel()

def star(P,F):
    # FEM gradient energy on the resting triangle mesh. Do not weld UV charts in the deliverable.
    x,y,z=P[F].transpose(1,0,2)
    twice=np.linalg.norm(np.cross(x-y,x-z),axis=1)
    w=[]
    for k in range(3):
        a,b,c=np.roll(P[F],-k,axis=1).transpose(1,0,2)
        w.append(np.sum((a-c)*(b-c),axis=1)/np.maximum(twice,1.e-12))
    area=np.bincount(F.ravel(),np.repeat(twice/6,3),minlength=len(P))
    ia=F.ravel();ib=np.roll(F,-1,axis=1).ravel()
    L=coo_matrix((.5*np.stack(w,axis=1).ravel(),(ia,ib)),shape=(len(P),)*2).tocsr()
    L=L+L.T
    return diags(L.sum(1).A1)-L,area

def sheet(P,F,eligible,iscut,cutid,newU,oldU,n0,scale):
    ind,ix=weld(P)
    T=ix[F]
    V=P[ind].copy()
    fix=~eligible[ind]
    fix[ix[~eligible]]=True
    a=ix[iscut];b=cutid[iscut]
    mask=np.zeros(len(V),bool);mask[a]=True
    E=np.unique(np.sort(np.c_[T.ravel(),np.roll(T,1,axis=1).ravel()],axis=1),axis=0)
    D=np.linalg.norm(V[E[:,0]]-V[E[:,1]],axis=1)
    G=coo_matrix((D,(E[:,0],E[:,1])),shape=(len(V),)*2).tocsr()
    dist=dijkstra(G,directed=False,indices=np.flatnonzero(mask),min_only=True)
    # Limit reach to the connected neck surface, with less freedom near a protected jaw.
    stop=dijkstra(G,directed=False,indices=np.flatnonzero(fix),min_only=True)
    width=np.clip(.82*stop[a],.17*scale,.28*scale)
    span=around(oldU[b],angle(V),width[:,None])[:,0]
    active=(dist<span)&~fix
    fade=smooth(1-dist/span)
    fade[~active]=0
    offset=around(oldU,angle(V),newU-oldU)
    target=V+offset*fade[:,None]
    target[a]=newU[b]
    V0=V.copy()
    # Move the first neighbouring source rows into the tangent plane, then release
    # smoothly toward the rest surface, including the jaw's natural curvature.
    t=angle(V);q=around(newU,t,newU);n=unit(around(newU,t,n0))
    weight=1-smooth((dist/span-.04)/.31)
    weight[~active|mask]=0
    target-=1.0*n*((target-q)*n).sum(1)[:,None]*weight[:,None]
    L,area=star(V0,T)
    loose=active & ~mask
    f=np.where(loose)[0]
    # Screened thin-plate fairing, direct position constraints on both boundaries.
    # A finite ring outside the solved domain constrains tangent at the source end.
    rows=np.flatnonzero((np.abs(L[:,f]).sum(1).A1>0)&~mask)
    L=L[rows]
    D=diags(1/np.maximum(area[rows],(scale*.001)**2))
    stiff=(scale*.007)**4
    H=stiff*(L.T@D@L)
    fidelity=np.maximum(area[f],(scale*.002)**2)
    V=target.copy()
    V[f]+=spsolve((H[f][:,f]+diags(fidelity)).tocsc(),-(H[f]@(V-V0*.99)))
    V[~active&~mask]=V0[~active&~mask]
    # Ensure oriented extension, even when the old surface curled back under the rear cut.
    theta=angle(V);foot=around(newU,theta,newU);normal=unit(around(newU,theta,n0))
    rise=V-foot
    t=np.array([0.,1.,0.])-normal*normal[:,1:2]
    t=unit(t)
    x=np.maximum((rise*t).sum(1),.46*dist)
    close=loose&(dist<.115*scale)
    V[close]+=(foot+x[:,None]*t-V)[close]*(1-smooth((dist[close]/scale-.035)/.08))[:,None]
    V[a]=newU[b]
    # Ease the first row in the local chart. Extremely oblique cut triangles
    # should not force an ear or nape point onto the plane of the cut.
    ringEdges=mask[T].sum(1)==2
    rim=T[ringEdges]
    third=rim[~mask[rim]]
    edge=rim[mask[rim]].reshape(-1,2)
    travel=np.zeros(len(V))
    np.maximum.at(travel,third,np.linalg.norm(V[edge[:,0]]-V[edge[:,1]],axis=1))
    neighbours=coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(V),)*2).tocsr()
    neighbours=neighbours+neighbours.T
    J=diags(1./np.maximum(neighbours.sum(1).A1,1))@neighbours
    near=loose & (dist<.122*scale)
    nn=np.flatnonzero(near)
    Rho=angle(newU)
    for it in range(5):
        avg=J[nn]@V
        prev=V[nn]
        alpha=.26*(1-smooth(dist[nn]/(.122*scale)))
        dest=prev+(avg-prev)*alpha[:,None]
        axis=angle(dest)
        origin=around(newU,axis,newU)
        norm=unit(periodic(Rho,n0,axis))
        direct=np.stack([np.sin(axis),np.zeros(len(axis)),np.cos(axis)],1)
        slope=-norm[:,1]/np.maximum(.4,(direct*norm).sum(1))
        d=np.array([0.,1.,0.])+direct*slope[:,None]
        height=np.maximum(dest[:,1]-origin[:,1],.17*travel[nn])
        mix=1-smooth((dist[nn]/scale-.047)/.075)
        V[nn]=dest+(origin+d*height[:,None]-dest)*mix[:,None]
    result=P.copy()
    result[active[ix]|iscut]=V[ix][active[ix]|iscut]
    return result,fade[ix],dist[ix]

def turn(a,t):
    x,y,z=a[t].transpose(1,0,2)
    return np.cross(y-x,z-x)

def sleeve(p,f,r,band,U,locks,o,trace):
    if o.get('capture')=='force' and not trace.get('nativeSurface'):
        from capture import join
        return join(p,f,r,band,U,locks,o,trace)
    # Use the same rigid registration as N4A/C, and an area-preserving initial estimate.
    start=int(np.flatnonzero(band)[0])
    ref=native();scale=radius()
    base=p.copy()
    candidate,F,_,_,_=bridge4(p,f,r,band,U,locks,dict(o,mode4='height'),trace)
    F=F[(F<start).all(1)]
    A=candidate[:start].copy()
    dist,cut=cKDTree(U).query(A[:,:3])
    iscut=dist<1.e-5
    h=len(U);theta=angle(U)
    # Work in the slanted body rim's coordinate frame.
    q=angle(R); q0=angle(ref['p'][ref['rim']])
    plane=np.linalg.lstsq(np.c_[R[:,0],R[:,2],np.ones(len(R))],R[:,1],rcond=None)[0]
    H=np.array([-plane[0],1.,-plane[1]])
    ray=np.c_[np.sin(q),np.zeros(len(q)),np.cos(q)]
    step=np.tile([0.,1.,0.],(len(N),1))-ray*(N[:,1]/np.maximum(.5,(N*ray).sum(1)))[:,None]
    step/=np.maximum(.5,step@H)[:,None]
    gap=np.clip(((U-around(R,theta,R))@H),scale*.055,scale*.12)
    reach=around(U,q,gap[:,None])[:,0]*.83
    # The boundary chart is native. Its knot positions are evaluated on the same surface as the rest.
    L0=around(R,q0,R)*.65+periodic(q,R,q0)*.35
    D=periodic(q,step*reach[:,None],q0)
    Ln=unit(periodic(q,N,q0))
    fraction=.48
    # Estimate available outward motion at a short distance into the retained
    # contour. Avoid overshoot where the jaw already meets the neck very low.
    az=angle(A)
    reach0=(A[:,:3]-around(R,az,R))@H
    radial=np.c_[np.sin(az),np.zeros(len(az)),np.cos(az)]
    delta=((A[:,:3]-around(R,az,R))*radial).sum(1)
    keep=(reach0>scale*.19)&(reach0<scale*.285)&(dist<scale*.24)&trace['eligible']
    slopes=np.array([np.median(delta[j]/reach0[j]) if len(j) else 0 for j in
              [np.flatnonzero(keep&(np.cos(az-z)>.961)) for z in q]])
    slopes=(2*slopes+np.roll(slopes,1)+np.roll(slopes,-1))*.25
    limit=np.clip(slopes/np.maximum(abs((step*ray).sum(1)),.14),0,1)
    ratio=periodic(q,.45+.41*limit,q0).clip(.38,.90)
    axis=np.array([0.,1.,0.])
    horizontal=D-(D@H)[:,None]*axis
    taper=horizontal*(1-ratio[:,None])
    def profile(v):
        return L0+v*D-.5*v*v*taper
    L=profile(fraction)
    high=profile(1)
    newU=around(L0,theta,high)
    up=unit(D-taper)
    slopeNormal=unit(Ln-up*(Ln*up).sum(1)[:,None])
    highN=unit(around(L0,theta,slopeNormal))
    A[:,:3],blend,gd=sheet(A[:,:3],F,trace['eligible']|iscut,iscut,cut,newU,U,highN,scale)
    ids=ref['ids'];src=ref['rim'];m=len(src);s=start+h
    rr=s+np.arange(len(R))
    dst=s+np.arange(len(ids))
    top=s+len(ids)+np.arange(m)
    center=np.array([.5,.938])
    def row(pts,nr,a):
        uv=center+np.stack([np.sin(angle(pts)),np.cos(angle(pts))],1)*(.042*(.43+.57*a))
        return np.c_[pts,nr,uv]
    nativePts=ref['p'][ids].copy();nativeNormals=ref['n'][ids].copy()
    dd,jj=cKDTree(ref['p'][src]).query(nativePts); upper=dd<1e-6
    nativePts[upper]=L[jj[upper]];nativeNormals[upper]=Ln[jj[upper]]
    parts=[A,row(newU,highN,1.),row(nativePts,nativeNormals,0.),row(L,Ln,.34)]
    prev=start+np.arange(h);ph=theta
    edges=[F,ref['skirt']+s];layers=[]
    for i in (3,2,1):
        u=i/4
        v=profile(fraction+(1-fraction)*u)
        nxt=sum(map(len,parts))+np.arange(m)
        parts.append(row(v,Ln,.34+.66*u))
        edges.append(np.array(strip(prev,nxt,ph,q0)))
        prev=nxt;ph=q0;layers.append(nxt.tolist())
    edges.append(np.array(strip(prev,top,ph,q0)))
    out=np.vstack(parts);ff=np.vstack(edges).astype(int)
    # Match the frames across all chart boundaries using the actual deployed positions.
    ind,ix=weld(out[:,:3])
    v=out[ind,:3];tri=ix[ff]
    from fair import fair
    locked=np.ones(len(v),bool)
    locked[ix[:start][(trace['eligible']|iscut)&(gd<scale*.105)]]=False
    locked[ix[start:start+h]]=False
    locked[ix[:start][~(trace['eligible']|iscut)]]=True
    dis=np.r_[gd,np.zeros(len(out)-start)]
    dstDist=dis[ind]
    v=fair(v,tri,locked,dstDist,scale,newU,highN,len(F))
    out[~locked[ix],:3]=v[ix[~locked[ix]]]
    from throat import repair
    allowed=(gd<scale*.65)&trace['eligible']&~(trace['rigid']&(blend==0))&~iscut
    movable=np.zeros(len(v),bool)
    movable[ix[:start][allowed]]=True
    movable[ix[:start][~allowed]]=False
    movable[ix[start:]]=False
    prior=v
    v,profile_check=repair(v,tri,movable,ix[start:start+h],ix[rr],scale)
    trace['fit']['throat']=profile_check
    changed=np.linalg.norm(v-prior,axis=1)>1.e-10
    out[changed[ix],:3]=v[ix[changed[ix]]]
    newU=out[start:start+h,:3].copy()
    nn=normals(v,tri)
    # Preserve fixed interface exact. Use area-weighted normals and a gradual release into the source.
    # Diffuse the normal field only over connected triangles, with Dirichlet
    # boundaries at the exact body lip and the unmodified source.
    skinDistance=np.minimum(dis[ind],scale)
    mobile=skinDistance<scale*.34
    mobile[ix[:start][~(trace['eligible']|iscut)]]=False
    bottom=ix[dst[~upper]]
    mobile[bottom]=False
    strength=np.zeros(len(v))
    if changed.any():
        # Extend normal reconstruction one neighbourhood beyond every moved row.
        from scipy.sparse.csgraph import dijkstra
        x,y=tri.ravel(),np.roll(tri,1,axis=1).ravel()
        edges=np.unique(np.sort(np.c_[x,y],axis=1),axis=0)
        lengths=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
        graph=coo_matrix((lengths,edges.T),shape=(len(v),)*2).tocsr()
        gap=dijkstra(graph,indices=np.flatnonzero(changed),directed=False,min_only=True,limit=.16*scale)
        strength=(1-smooth(gap/(.16*scale)))*movable
        mobile|=strength>0
    nn[bottom]=ref['n'][ids[~upper]]
    mass0,area0=star(v,tri)
    # Implicit two-step surface diffusion. Transfer the full field at UV copies.
    keep=np.flatnonzero(mobile)
    W=mass0[keep]*(scale*.045)**2
    inertia=diags(np.maximum(area0[keep],scale**2*1.e-6))
    system=(W[:,keep]+inertia).tocsc()
    for _ in range(2):
        nn[keep]=unit(nn[keep]+spsolve(system,-W@nn))
    dest=nn[ix]
    w=np.r_[1-smooth((gd/scale-.18)/.27),np.ones(len(out)-start)]
    w[:start][~(trace['eligible']|iscut)]=0
    w=np.maximum(w,strength[ix])
    w[np.linalg.norm(dest,axis=1)<.8]=0
    updated=unit(out[:,3:6]*(1-w[:,None])+dest*w[:,None])
    out[w>0,3:6]=updated[w>0]
    out[dst[~upper],3:6]=ref['n'][ids[~upper]]
    if o.get('kind') == 'bald':
        from bald_band import condition
        trace['fit']['baldBand'] = condition(out, ff, (ind, ix), top, layers, rr, start, scale)
    require(len(out)<200000 and np.all(np.isfinite(out)),'颈带超出顶点限制或数值无效，请核对输入与裁线')
    trace['native']=dict(target=dst,source=ids,top=top,topSource=src,
                      layers=np.asarray(layers),firstFace=len(F),faceCount=len(ref['skirt']))
    trace['rigid'] &= blend==0
    trace['fit'].update(translation=[0.,trace['fit']['dy'],0.],nativeSurface=True)
    q0=turn(base[:,:3],F);q1=turn(out[:,:3],F)
    dots=np.sum(q0*q1,1)
    trace['fit'].update(finalTurn=int((dots<=0).sum()),minArea=float(np.min(np.linalg.norm(q1,axis=1)/np.maximum(1e-16,np.linalg.norm(q0,axis=1)))),
                        solved=int(np.sum(blend>0)),rigid_count=int(trace['rigid'].sum()))
    return out,ff,rr,np.r_[np.zeros(start),np.ones(len(out)-start)],newU


