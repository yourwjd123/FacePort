"""Native interface constrained loft. Work only in the lower transition or on generated rows.

Keep the physical skirt and its UV splits identical to the target body. A valid
first loft is a fixed point of the solver. The independent final scan in quality
also sees displaced source triangles, original self-contacts and the body.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geometry import R,B,BF,angle,around,unit,normals,require,smooth
from capture import RAD,SLOPE,LEVEL,backing,join
from neck_intersections import contacts
from neck_angles import normal
from sleeve import weld
from throat import sections,acceptable

def profile(mesh):
    p,f,r,_,_=mesh
    idx,ix=weld(p[:,:3])
    return sections(p[idx,:3],ix[f],ix[r],RAD)

def crossings(p,f,active):
    """Local broad phase against every nearby triangle, including disconnected pieces."""
    ids=np.flatnonzero(active)
    if not len(ids):return {}
    tri=p[f,:3]
    lower=tri[ids].min((0,1));upper=tri[ids].max((0,1))
    def nearby(t):
        return np.flatnonzero((t.max(1)>=lower).all(1)&(t.min(1)<=upper).all(1))
    head=nearby(tri)
    body=B[BF,:3]
    limb=nearby(body)
    points=np.concatenate((tri[head],body[limb]))
    source=np.r_[head,len(f)+limb]
    found={}
    for i,j,x in contacts(points,np.r_[active[head],np.zeros(len(limb),bool)],len(head)):
        key=tuple(sorted((int(source[i]),int(source[j]))))
        found.setdefault(key,[]).append(x)
    return found

def folded(p,f,ids):
    t=f[ids]
    return ids[(normal(p[:,:3],t)*p[t,3:6].mean(1)).sum(1)<=0.]

def _adjust_support(mesh,o,tr,locks,gain,spread):
    """Supply missing anterior volume *within* the registered compression zone.

    The transverse map is monotone on each ray. Preserve oblique height,
    membership, retained triangles and UVs. Never involve an isolated prop
    or a rigid jaw/face point. The loft is rebuilt after moving its contact.
    """
    p,f,r,b,U=mesh
    k=int(np.flatnonzero(b)[0])
    h=len(U);m=len(tr['line'])
    P=p[:k+h+len(r)].copy()
    F=f[:tr['native']['firstFace']]
    x=P[:k,:3]
    ind,ix=weld(x)
    faces=ix[F]
    graph=coo_matrix((np.ones(faces.size),(faces.ravel(),np.roll(faces,1,axis=1).ravel())),shape=(len(ind),)*2)
    groups=connected_components(graph,directed=False)[1][ix]
    distance,edge=cKDTree(x).query(U[:m])
    require(distance.max()<1.e-6,'接合边界与保留网格不吻合。')
    allowed=np.isin(groups,np.unique(groups[edge]))&~tr['rigid']&tr.get('mainVertices',True)
    q=angle(x)
    direction=np.c_[np.sin(q),np.zeros(k),np.cos(q)]
    s=(x[:,1]+SLOPE*(x[:,2]+.045)-LEVEL)/RAD
    radius=((x-around(R,q,R))*direction).sum(1)/RAD
    # The end of the transition is the same plane used by neck16.shorten.
    # The support fades out on the sides and toward the axis. No global rescale.
    mix=smooth((.39-s)/spread)*smooth((np.cos(q)+.26)/.70)*smooth((radius+.60)/.15)
    limit=.08-radius
    soft=.065
    deficit=np.where(abs(limit)<soft,(limit+soft)**2/(4*soft),np.maximum(0.,limit))
    step=RAD*gain*deficit*mix*allowed
    if locks is not None:
        # Shared hairline anchors must remain attached to the rigid hair.
        shared=cKDTree(locks[0][:,:3]).query(x[step>0])[0]<RAD*1.e-5
        step[np.flatnonzero(step>0)[shared]]=0.
    require(0<step.max()<.43*RAD,'当前截面超出颈部局部支撑范围。')
    x+=direction*step[:,None]
    x[:,1]-=SLOPE*direction[:,2]*step
    n=normals(x[ind],faces)[ix]
    blend=smooth(step/(.01*RAD))[:,None]
    changed=step>0
    P[changed.nonzero()[0],3:6]=unit(P[:k,3:6]*(1-blend)+n*blend)[changed]
    U=U.copy()
    U[:m]=x[edge]
    P[k:k+h,:3]=U
    tr['eligible']=(cKDTree(U[:m]).query(x)[0]<.44*RAD)&tr.get('mainVertices',True)
    tr['fit']['support']=dict(count=int(changed.sum()),maxRadial=float(step.max()),gain=gain,spread=spread)
    tr.pop('rear_patch',None)
    # Hair was registered once during the initial join.
    collar=join(P,F,r,b[:len(P)],U,None,o,tr)
    return backing(*collar,tr)

def _rear(mesh,patch,initial):
    """Adapt each column of the free lip to the first physical obstacle.
    Compare different inset directions before giving up vertical coverage.
    Base vertices, their shading frames, and the two physical endpoints are fixed.
    """
    p,f,_,_,_=mesh
    first=patch['firstVertex'];start=patch['firstFace']
    foot=np.asarray(patch['copyOf'])
    size=len(foot); width=size-2
    fixed=p[foot,:3]
    free=np.arange(first+size,len(p)).reshape(-1,width)
    delta=p[free,:3]-fixed[None,1:-1]
    origin=delta[-1,:,1]
    fraction=delta[:,:,1]/np.maximum(origin,1.e-12)
    require((origin>0).all(),'后颈上沿没有可用空间，请重新选取主体皮肤。')
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fixed,axis=0),axis=1))][1:-1]
    dist=np.abs(length[:,None]-length)
    active=np.arange(len(f))>=start
    ids=np.flatnonzero(active)
    column=np.r_[np.arange(size)-1,np.tile(np.arange(width),len(free))]
    baseY=np.r_[fixed[:,1],np.tile(fixed[1:-1,1],len(free))]
    inward=unit(fixed[1:-1][:,[0,2]]+[0.,.045])
    original=p.copy()
    best=(np.inf,None)
    attempts=0
    for slope in (.24,.55,.02):
        cap=origin.copy()
        trial=original.copy()
        hit=initial if slope==.24 else {}
        for iteration in range(7):
            if hit:
                bound=cap.copy()
                # Use the first intersection, not the average of two edge hits.
                for pair,points in hit.items():
                    for i in pair:
                        if not start<=i<len(f):continue
                        idx=f[i]; col=column[idx-first]
                        col=col[(col>=0)&(col<width)]
                        t=trial[idx,:3]
                        weights=np.linalg.lstsq(np.c_[t,np.ones(3)].T,
                                np.c_[points,np.ones(len(points))].T,rcond=None)[0]
                        level=np.min(np.asarray(points)[:,1]-baseY[idx-first]@weights)
                        bound[col]=np.minimum(bound[col],max(0.,.94*level-.004*RAD))
                # Lipschitz envelope damps spikes around a single obstructed column.
                limit=np.min(bound[:,None]+1.15*dist,axis=0)
                previous=cap
                cap=np.minimum(cap,np.maximum(np.minimum(.006*RAD,origin),limit))
                if np.array_equal(previous,cap):break
            rise=fraction*cap[None,:]
            proposal=np.broadcast_to(fixed[None,1:-1],delta.shape).copy()
            proposal[:,:,1]+=rise
            proposal[:,:,[0,2]]-=slope*rise[:,:,None]*inward
            trial[free,:3]=proposal
            attempts+=1
            hit=crossings(trial,f,active)
            if hit:continue
            # Do not solve penetration by turning over a strip, hiding it or deleting it.
            tri=f[ids]-first
            n=normals(trial[first:,:3],tri)
            trial[first+size:,3:6]=n[size:]
            if len(folded(trial,f,ids)) or (np.linalg.norm(n[size:],axis=1)<.9).any():break
            if (normal(trial[:,:3],f[ids])*normal(original[:,:3],f[ids])).sum(1).min()<=0:break
            cost=np.average((origin-cap)/RAD)+.12*abs(slope-.24)
            if cost<best[0]:
                best=(cost,(trial,cap,slope))
            break
    patch.update(attempts=attempts,adapted=False)
    if best[1] is not None:
        trial,cap,slope=best[1]
        p[first:]=trial[first:]
        patch.update(adapted=True,inset=slope,clearanceHeight=cap.tolist(),
                     retainedAreaRatio=float(cap.sum()/origin.sum()))
    return attempts

def _reroute(mesh,o,tr,initial,bad,log):
    """When the foot itself crosses a fold, changing lip height is insufficient.
    Re-route only synthetic guide samples in the native oblique frame. The
    cut on real skin, arc endpoints and the native skirt stay locked.
    """
    p,f,r,b,U=mesh
    k=int(np.flatnonzero(b)[0])
    h=len(U); m=len(tr['line'])
    first=tr['native']['firstFace']
    start=tr.get('rear_patch',{}).get('firstFace',len(f))
    band_problem=any(all(i<start or i>=len(f) for i in pair) for pair in initial) or np.any(bad<start)
    gap=U[m:]
    if not len(gap) and not band_problem:return mesh
    axes=unit(gap[:,[0,2]]+[0.,.045])
    drop=(gap[:,1]+SLOPE*(gap[:,2]+.045)-LEVEL)-.15*RAD
    exposure=np.ones(len(gap))
    if initial and len(gap):
        points=np.vstack(list(initial.values()))
        dist=cKDTree(points).query(gap)[0]
        exposure=.30+.70*smooth((1.-dist/RAD)/.74)
    # Tangent matching is retried only on a failed loft, never on a valid one.
    trials=[(0.,1.),(0.,.35),(0.,0.)] if band_problem else []
    if len(gap):
        trials += [(v,1. if not band_problem else .35) for v in (.045,.11,-.04,.18)]
    for inset,gain in trials:
        candidate=tr.copy()
        candidate.pop('rear_patch',None)
        candidate['fit']=tr['fit'].copy()
        candidate['tangentGain']=gain
        if band_problem:candidate['orderedLoft']=True
        v=U.copy()
        if inset:
            dr=-inset*RAD*exposure[:,None]*axes
            v[m:,0]+=dr[:,0]; v[m:,2]+=dr[:,1]
            v[m:,1]-=SLOPE*dr[:,1]+np.maximum(0,np.minimum(drop,.04*RAD))*exposure
        P=p[:k+h+len(r)].copy()
        P[k:k+h,:3]=v
        log['attempts']+=1
        try:
            loft=join(P,f[:first],r,b[:len(P)],v,None,o,candidate)
            result=backing(*loft,candidate)
        except (ValueError,FloatingPointError):
            continue
        pts,t,_,_,_=result
        patch=candidate.get('rear_patch')
        end=patch['firstFace'] if patch else len(t)
        if len(folded(pts,t,np.arange(first,end))):continue
        hit=crossings(pts,t,np.arange(len(t))>=first)
        if any(not any(end<=i<len(t) for i in pair) for pair in hit):continue
        if not acceptable(profile(result),RAD):continue
        if patch and (hit or len(folded(pts,t,np.arange(end,len(t))))):
            log['attempts']+=_rear(result,patch,hit)
            if not patch['adapted']:continue
        tr.update(candidate)
        log.update(rear=bool(patch),rerouted=True,guideInset=inset,tangentGain=gain)
        return result
    return mesh

def _cover(mesh,locks,patch):
    """Estimate exposed ends near a real hair surface in the neutral pose.
    A signed radial hit is a soft shape objective only. It never suppresses
    a self-contact or proves visibility under motion or transparency.
    """
    hair,tri=locks[:2]
    bed=mesh[0][patch['copyOf'][1:-1],:3]
    crest=mesh[0][-len(bed):,:3]
    direction=unit(np.c_[bed[:,0],np.zeros(len(bed)),bed[:,2]+.045])
    Y=hair[tri,1]
    lo,hi=Y.min(1),Y.max(1)
    required=np.zeros(len(bed))
    for w in (.08,.55,1.):
        for i,(x,ray) in enumerate(zip(bed*(1-w)+crest*w,direction)):
            mask=(lo<=x[1])&(hi>=x[1])
            if not mask.any():continue
            a,b,c=hair[tri[mask],:3].transpose(1,0,2)
            e,d=b-a,c-a
            g=np.cross(ray,d);v=x-a;z=np.cross(v,e)
            det=(g*e).sum(1)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1.e-13)
            u=(g*v).sum(1)*inv
            h=(z*ray).sum(1)*inv
            hit=(u>=0)&(h>=0)&(u+h<=1.)
            if not hit.any():continue
            gap=((z*d).sum(1)*inv)[hit].max()
            if -.21*RAD<gap<.016*RAD:
                required[i]=max(required[i],.025*RAD-gap)
    return required

def _tuck(mesh,locks,o,tr,log):
    """Keep an exposed cap end inside the local silhouette where there is space."""
    if locks is None or not tr.get('rear_patch') or not log['rear']:return mesh
    p,f,r,b,U=mesh
    patch=tr['rear_patch']
    need=_cover(mesh,locks,patch)
    if need.max(initial=0)<.025*RAD:return mesh
    k=int(np.flatnonzero(b)[0])
    h=len(U); m=len(tr['line']); first=tr['native']['firstFace']
    x=U[m:]
    local=np.linalg.norm(x[:,None]-x,axis=2)/RAD
    # Limit the derivative of the new lip. Both actual endpoints are fixed.
    margin=np.minimum(np.linalg.norm(x-U[m-1],axis=1),np.linalg.norm(x-U[0],axis=1))
    shift=np.max(need[:,None]*np.exp(-.5*(local/.16)**2),axis=0)
    shift=np.minimum(np.minimum(shift,.155*RAD),.85*margin)
    axes=unit(x[:,[0,2]]+[0.,.045])
    log['coverProbe']=float(need.sum())
    for blend in (1.,.65):
        candidate=dict(tr,fit=tr['fit'].copy())
        candidate.pop('rear_patch',None)
        v=U.copy()
        dr=-axes*shift[:,None]*blend
        v[m:,0]+=dr[:,0];v[m:,2]+=dr[:,1]
        v[m:,1]-=SLOPE*dr[:,1]
        P=p[:k+h+len(r)].copy()
        P[k:k+h,:3]=v
        log['attempts']+=1
        try:
            loft=join(P,f[:first],r,b[:len(P)],v,None,o,candidate)
            result=backing(*loft,candidate)
        except (ValueError,FloatingPointError):continue
        pts,t,_,_,_=result
        cap=candidate['rear_patch']
        end=cap['firstFace']
        if len(folded(pts,t,np.arange(first,end))):continue
        hits=crossings(pts,t,np.arange(len(t))>=first)
        if any(not any(end<=i<len(t) for i in pair) for pair in hits):continue
        if hits or len(folded(pts,t,np.arange(end,len(t)))):
            log['attempts']+=_rear(result,cap,hits)
            if not cap['adapted']:continue
        before=p[-len(x):,1]-x[:,1]
        after=pts[-len(x):,1]-v[m:,1]
        if after.sum()<.84*before.sum() or not acceptable(profile(result),RAD):continue
        residual=_cover(result,locks,cap)
        if residual.sum()>=.85*need.sum():continue
        log.update(coverAdjusted=True,coverResidual=float(residual.sum()))
        tr.update(candidate)
        return result
    return mesh

def solve(mesh,locks,o,tr):
    """The complete shoulder interface is a fixed boundary in every trial."""
    p,f,r,b,U=mesh
    first=tr['native']['firstFace']
    ids=np.arange(first,len(f))
    hit=crossings(p,f,np.arange(len(f))>=first)
    bad=folded(p,f,ids)
    before=[np.mean(x,axis=0).tolist() for x in hit.values()]+p[f[bad],:3].mean(1).tolist()
    log=dict(before=len(hit),beforeFold=len(bad),beforePoints=before[:512],attempts=0,
             support=False,rear=False)
    if not tr.get('nativeSurface') and tr['fit'].get('compressedPoints'):
        initial=profile(mesh)
        if not initial.get('unresolved') and not acceptable(initial,RAD):
            log['throatBefore']=initial['peak']
            # Try the least gain first. Keep the exact user cut and registration.
            for gain,spread in ((.83,.11),(.90,.14),(.96,.16)):
                log['attempts']+=1
                record=dict(tr,fit=tr['fit'].copy())
                try:candidate=_adjust_support(mesh,o,record,locks,gain,spread)
                except (ValueError,FloatingPointError):continue
                after=profile(candidate)
                if not acceptable(after,RAD):continue
                new,t,_,_,_=candidate
                end=record.get('rear_patch',{}).get('firstFace',len(t))
                if len(folded(new,t,np.arange(first,end))):continue
                # Only candidates without any bridge collision may advance.
                candidate_hits=crossings(new,t,np.arange(len(t))>=first)
                if any(not any(end<=i<len(t) for i in pair) for pair in candidate_hits):continue
                record['fit']['throat']=dict(active=True,before=initial,after=after)
                tr.update(record)
                mesh=candidate;p,f,r,b,U=mesh
                hit=candidate_hits
                log.update(support=True,throatAfter=after['peak'])
                break
    end=tr.get('rear_patch',{}).get('firstFace',len(f))
    unresolved=any(not any(end<=i<len(f) for i in pair) for pair in hit) or len(folded(p,f,np.arange(first,end)))>0
    patch=tr.get('rear_patch')
    if patch:
        start=patch['firstFace']
        rear={pair:pts for pair,pts in hit.items() if any(start<=i<len(f) for i in pair)}
        if rear or len(folded(p,f,np.arange(start,len(f)))):
            log['attempts']+=_rear(mesh,patch,rear)
            log['rear']=patch['adapted']
            unresolved |= not log['rear']
    if unresolved and not tr.get('nativeSurface'):
        mesh=_reroute(mesh,o,tr,hit,folded(p,f,ids),log)
        p,f,r,b,U=mesh
    if log['rear']:
        mesh=_tuck(mesh,locks,o,tr,log)
        p,f,r,b,U=mesh
    # Preserve any required collision or throat correction. The C1 trial
    # applies only to a clean, unassisted, compressed source collar.
    if (not tr.get('nativeSurface') and not log['attempts'] and not hit and not len(bad)
            and tr['fit'].get('compressedPoints')):
        from seam21 import refine
        mesh=refine(mesh,tr,o)
        p,f,r,b,U=mesh
    tr.pop('_compression_source',None)
    # Selection and colour propagation have different topologies. On an
    # unambiguous, already valid cut, retain the original geodesic fade over
    # coincident UV islands. The painter masks disconnected and non-skin texels.
    selection=tr.get('attachment',{})
    if (not tr.get('nativeSurface') and not log['attempts'] and not selection.get('manual')
            and selection.get('candidates')==1 and selection.get('mode')=='cut'):
        start=int(np.flatnonzero(b)[0])
        tr['eligible']=cKDTree(U[:len(tr['line'])]).query(p[:start,:3])[0]<.44*RAD
    require(np.array_equal(p[r,:3],R),'身体原生接口已改变，请重新计算。')
    tr['solve20']=log
    tr['fit']['neck20']={k:v for k,v in log.items() if k!='beforePoints'}
    return mesh
