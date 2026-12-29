"""Local post-check on an unresolved head-local rest pose. Dimensions are ring-relative."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates,spline_filter,distance_transform_edt
import ph31_neck as neck, ph31_clear as clear
from neck_intersections import edge_hits

def distance_field(hit,r):
    # Smooth the distance transform to remove Voronoi cusps between garment
    # panels. A continuous derivative matters on fine ribbons and UV seams.
    cell=max(r*.15,np.ptp(hit,axis=0).max()/56.)
    lo=hit.min(0)-3.1*r
    size=np.ceil((hit.max(0)-lo+3.1*r)/cell).astype(int)+2
    occupied=np.zeros(size,np.uint8)
    np.maximum.at(occupied,tuple(np.rint((hit-lo)/cell).astype(int).T),1)
    dist=distance_transform_edt(1-occupied)*(cell/r)
    coverage=1.-neck.smooth((dist-.22)/2.62)
    grid=spline_filter(gaussian_filter(coverage,.19*r/cell),order=3)
    return lambda q: map_coordinates(grid,((q-lo)/cell).T,order=3,prefilter=False,cval=0.)

def basis(q,d,field,r,c,ax,ay,az,bias,flare):
    x,y,z=((q-c)/r).T
    dep=np.maximum(0,d/r)
    gate=neck.smooth((z+.85)/1.7)
    local=field(q)
    # Lower ends of a lock crossing the shoulder can start inside the chest,
    # below the last actual crossing. Propagate support to that free length.
    front=np.clip(-y*.42,0,1.10)
    amp=dep/np.sqrt(1.43**2+dep**2)
    strength=amp*(local*(1.-gate)+np.maximum(local,front)*gate)
    # Radial spread near the nape, then a nearly vertical curtain.
    side=ax+flare*(1.-neck.smooth(dep/1.44))
    return np.c_[side*x,ay+0*x,az*np.tanh((z+bias)*.91)]*strength[:,None]*r

def resolve(h,r,v,ct):
    P=h['hair_p'];w=h['hair_w'];t=h['hair_t'];d=h['hair_depth']
    radius=clear.RADIUS=.5*np.ptp(r.r[:,0])
    Y=np.vstack([r.b['v'],v]);T=np.vstack([r.b['f'],len(r.b['v'])+ct])
    c=r.r.mean(0)
    F=h['t'][np.isin(h['t'],h['guard']).all(1)]
    hit=overlaps(P,t,Y,T)
    already=len(overlaps(P,t,h['p'],F))
    if not len(hit) or not (w>0).any():return
    field=distance_field(hit,radius)
    # Gentle spread plus lift, with a second depth-biased option on denser bundles.
    candidates=[(.063,.73,.72,.26,.42),(.19,.64,.78,.30,.25)]
    for args in candidates:
        delta=basis(P,d,field,radius,c,*args)
        for factor in (.92,1.06,1.15):
            D=factor*delta
            if clear._preserve_shape(P,t,D)!=1.:break
            move=np.linalg.norm(D,axis=1)
            if move.max()>1.25*radius:break
            assert not D[w==0].any()
            q=P+D
            if len(overlaps(q,t,Y,T)) or len(overlaps(q,t,h['p'],F)):continue
            ids=np.where(move>1.e-9)[0]
            rot=h['rot'];k=h['cutSlope']
            grad=np.array([0.,-1.,-k])/(rot[1,1]+rot[1,2]*k)
            def at(e):
                return factor*basis(P[ids]+e,d[ids]+e@grad,field,radius,c,*args)
            step=radius*1.e-4
            J=np.eye(3)+np.stack([(at(e)-at(-e))/(2*step) for e in np.eye(3)*step],axis=2)
            det=float(np.linalg.det(J).min())
            # Require positive local volumes even on thin strips and bound the
            # conditioning of the normal transform over the entire free shell.
            det1=float(np.percentile(np.linalg.det(J),1.))
            if det<.12 or det1<.25:continue
            # Confirm actual exported float32 contact, not only solver precision.
            f=q.astype('f').astype(float)
            if len(overlaps(f,t,Y,T)) or len(overlaps(f,t,h['p'].astype('f').astype(float),F)):continue
            span=np.ptp(P,axis=0)
            ratio=np.ptp(q,axis=0)/np.maximum(span,1.e-8)
            i=t.ravel();j=np.roll(t,1,axis=1).ravel()
            base=np.linalg.norm(P[i]-P[j],axis=1)
            valid=base>1.e-7*radius
            strain=abs(np.linalg.norm(q[i]-q[j],axis=1)[valid]/base[valid]-1.)
            if np.any(abs(ratio-1.)>.20):continue
            h['hair_n'][ids]=neck.unit(np.einsum('ni,nij->nj',h['hair_n'][ids],np.linalg.inv(J)))
            P[:]=q
            return dict(before=len(hit)+already,after=0,moved=len(ids),locked=int((w==0).sum()),
                maxMM=move.max()*1000,meanMM=move.mean()*1000,meanFreeMM=move[w>0].mean()*1000,
                p95MM=np.percentile(move,95)*1000,fixedMM=0.,spanRatio=ratio.tolist(),minJacobian=det,p01Jacobian=det1,
                p95EdgeStrain=np.percentile(strain,95),maxEdgeStrain=strain.max(),factor=factor,shape=list(args))


def overlaps(X,f,Y,t):
    """Cross-mesh triangle contacts only. Same strict open-edge epsilon as neck_intersections."""
    S=Y[t]
    S=S[(S.max(1)>X.min(0)).all(1)&(S.min(1)<X.max(0)).all(1)]
    H=X[f]
    H=H[(H.max(1)>Y.min(0)).all(1)&(H.min(1)<Y.max(0)).all(1)]
    if len(S)==0 or len(H)==0:return np.empty((0,3))
    a,b=H.min(1),H.max(1)
    center=H.mean(1)
    radius=np.linalg.norm(H-center[:,None],axis=2).max(1)
    bins=np.frexp(radius)[1]
    low,high,mid=S.min(1),S.max(1),S.mean(1)
    rad=np.linalg.norm(S-mid[:,None],axis=2).max(1)
    pairs={}
    for exponent in np.unique(bins):
        other=np.flatnonzero(bins==exponent)
        tree=cKDTree(center[other])
        limit=radius[other].max()+1.e-10
        for start in range(0,len(S),1024):
            block=np.arange(start,min(len(S),start+1024))
            near=tree.query_ball_point(mid[block],rad[block]+limit,return_sorted=False)
            i=np.repeat(block,[len(n) for n in near])
            if not len(i):continue
            j=other[np.concatenate(near).astype(np.intp)]
            use=(high[i]>a[j]+1.e-10).all(1)&(b[j]>low[i]+1.e-10).all(1)
            i,j=i[use],j[use]
            if not len(i):continue
            s,h=S[i],H[j]
            shared=np.sum((s[:,:,None]-h[:,None,:])**2,axis=3)<1.e-14
            keep=shared.sum((1,2))<2
            i,j,s,h=i[keep],j[keep],s[keep],h[keep]
            for left,right in ((s,h),(h,s)):
                ix,xyz=edge_hits(left,right)
                for row,pt in zip(ix,xyz):pairs[(i[row],j[row])]=pt
    return np.asarray(list(pairs.values()))


