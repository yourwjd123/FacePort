"""Residual shoulder penetration reduction. Activated only after both full solves fail."""
import numpy as np
import ph31_clear as clear, ph31_neck as neck
from ph31_surface import distance_field,overlaps

def shift(q,d,field,r,c,up,forward,reach,saturated):
    x,y,z=((q-c)/r).T
    depth=np.maximum(0,d/r)
    if saturated:
        # Saturate below the shoulder so a long lock never incurs an unbounded shift.
        smooth=neck.smooth
        amp=(smooth((depth/reach+.25)/1.25)-smooth(.20))/(1.-smooth(.20))
    else:
        amp=np.tanh(depth/reach)
    influence,left,right=field
    # Per-shoulder direction comes from distal strand samples, independently
    # of whether the main haircut as a whole extends down the chest or back.
    orientation=left+(right-left)*neck.smooth(.5+x*.5)
    return np.c_[.18*np.tanh(x),up+0*x,forward*np.tanh(z+1.55*orientation)]*(amp*influence(q))[:,None]*r

def reduce_contacts(h,r,v,ct):
    P=h['hair_p'];w=h['hair_w'];t=h['hair_t'];d=h['hair_depth']
    radius=clear.RADIUS
    c=r.r.mean(0)
    F=h['t'][np.isin(h['t'],h['guard']).all(1)]
    surfaces=[(r.b['v'],r.b['f']),(v,ct),(h['p'].astype('f').astype(float),F)]
    initial=[overlaps(P.astype('f').astype(float),t,q,f).reshape(-1,3) for q,f in surfaces]
    counts=np.asarray(list(map(len,initial)))
    free=w>0
    if not counts[:2].any() or not free.any():return
    def compression(q):
        g=clear.clearance(q[free])[0]
        return np.array([np.sum(g<0),np.maximum(-g,0.).sum()])
    baseline=compression(P)
    hit=np.vstack(initial[:2])
    # Extend the measured support below each last crossing, including the
    # portion of a strand whose free tip already starts inside the torso.
    field=distance_field(np.vstack([hit-[0,radius*i,0] for i in (0,.8,1.6)]),radius)
    sides=[]
    for sign in (-1,1):
        patch=hit[sign*(hit[:,0]-c[0])>0]
        if not len(patch):sides.append(0.);continue
        start=np.median(patch,axis=0)
        x,y,z=((P-start)/radius).T
        distal=free&(abs(x)<.62)&(y<-.66)&(y> -2.5)&(abs(z)<1.6)
        tip=float(np.median(P[distal,2])) if distal.sum()>=12 else start[2]
        sides.append(float(np.sign(tip-c[2])))
    field=(field,*sides)
    best=None
    for recipe in [(.90,.84,2.65,True),(.95,.73,2.05,False),(.85,.82,2.20,False)]:
        def delta(q,dist):return shift(q,dist,field,radius,c,*recipe)
        D=delta(P,d)
        move=np.linalg.norm(D,axis=1)
        if move.max()>1.25*radius or D[~free].any():continue
        if clear._preserve_shape(P,t,D)!=1.:continue
        q=P+D
        ratio=np.ptp(q,axis=0)/np.maximum(np.ptp(P,axis=0),1.e-8)
        if np.any(abs(ratio-1.)>.20):continue
        exported=q.astype('f').astype(float)
        after=compression(exported)
        if np.any(after>baseline) or (after[1]>=.85*baseline[1] and baseline[1]>0):continue
        ids=np.where(move>1.e-9)[0]
        if not len(ids):continue
        rot=h['rot'];k=h['cutSlope']
        grad=np.array([0.,-1.,-k])/(rot[1,1]+rot[1,2]*k)
        def at(e):return delta(P[ids]+e,d[ids]+e@grad)
        step=radius*1.e-4
        J=np.eye(3)+np.stack([(at(e)-at(-e))/(2.*step) for e in np.eye(3)*step],axis=2)
        det=np.linalg.det(J)
        if det.min()<.12 or np.percentile(det,1.)<.25:continue
        checks=np.asarray([len(overlaps(exported,t,points,f)) for points,f in surfaces])
        if np.any(checks>counts) or checks.sum()>.80*counts.sum():continue
        score=.50*(checks.sum()/counts.sum())+.30*(after[1]/max(1.e-9,baseline[1]))+.20*(move[free].mean()/radius)
        if best is not None and best[0]<=score:continue
        normal=neck.unit(np.einsum('ni,nij->nj',h['hair_n'][ids],np.linalg.inv(J)))
        i=t.ravel();j=np.roll(t,1,axis=1).ravel()
        lengths=np.linalg.norm(P[i]-P[j],axis=1)
        valid=lengths>1.e-7*radius
        strain=abs(np.linalg.norm(exported[i]-exported[j],axis=1)[valid]/lengths[valid]-1.)
        if np.percentile(strain,95)>.30 or strain.max()>.90:continue
        def normals(Q):
            a,b,c=Q[t].transpose(1,0,2)
            return np.cross(b-a,c-a)
        before=normals(P.astype('f').astype(float));new=normals(exported)
        kept=np.linalg.norm(before,axis=1)>1.e-10*radius**2
        if np.any(np.sum(before*new,axis=1)[kept]<=0.):continue
        report=dict(method='contact field with free ends',directions=sides,recipe=list(recipe),
                    before=counts.tolist(),after=checks.tolist(),compressionBefore=baseline.tolist(),
                    compressionAfter=after.tolist(),moved=len(ids),locked=int((~free).sum()),maxMM=move.max()*1000,
                    meanFreeMM=move[free].mean()*1000,meanMM=move.mean()*1000,p95MM=np.percentile(move,95)*1000,
                    fixedMM=0.,spanRatio=ratio.tolist(),minJacobian=det.min(),p01Jacobian=np.percentile(det,1.),
                    p95EdgeStrain=np.percentile(strain,95),maxEdgeStrain=strain.max())
        best=(score,q,ids,normal,report)
    if best is None:return
    score,q,ids,normal,report=best
    P[:]=q
    h['hair_n'][ids]=normal
    return report



