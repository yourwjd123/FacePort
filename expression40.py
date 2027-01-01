"""HS2 non-destructive expression transfer, after individual D5 aperture fitting.

Neutral geometry, texture coordinates, sight pivots and D5 closures are immutable.
The right/left convention is the one in the bundled HS2 prefab. No GLB indices
are stored here. Only frame deltas are sampled from the calibration mesh.
"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from geometry import smooth
from drivers.generic.channels import ACTIVE

ROOT=Path(__file__).resolve().parent
# Each group is a legal HS2 mixture of eye, brow, and lip poses. Eyes and
# mouth interpolate endpoints independently rather than stacking two jaws.
MIX={
    'laugh':{4:.76,5:.24,17:.65,28:.4,29:.6},
    'softBlink':{5:1.,16:.4,26:.7},
    'speech':{4:.45,16:.36,26:.35,52:.65},
    'frown':{14:.8,19:.72,32:.8,33:.2},
    'worry':{13:.55,20:.76,30:.6,31:.4}
}

@lru_cache(1)
def calibration():
    with np.load(ROOT/'assets/expr40.npz',allow_pickle=False) as f:
        channels=f['channels']
        data=f['delta']
    with np.load(ROOT/'assets/reference.npz',allow_pickle=False) as f:
        n=len(f['p'])
    assert tuple(channels)==tuple(ACTIVE) and data.shape==(len(channels),n,3)
    assert np.isfinite(data).all() and (np.linalg.norm(data,axis=(1,2))>0).all()
    data.flags.writeable=False
    return dict(zip(channels,data))

def layer(p,weights,w,center):
    """Smooth local vectors, ignoring unreliable correspondences.

    Splat and gather in the registered frontal frame. This models the
    broad muscle action separately from the sharp apertures: opposite lip
    displacement is never transferred through a single nearest vertex.
    """
    size=80
    u=np.clip((p[:,:2]-center[:2])/w+.5,0,1)*(size-3)+1
    x,y=u.astype(np.int32).T
    a,b=(u-u.astype(np.int32)).T
    a=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],axis=1)
    key=(x+y*size)[:,None]+[0,1,size,size+1]
    b=(a*weights[:,None]).ravel()
    ids=key.ravel()
    count=size*size
    def field(values):
        result=np.bincount(ids,weights=values,minlength=count)
        return cv2.GaussianBlur(result.reshape(size,size),(13,13),1.9).ravel()
    mass=field(b)
    minimum=max(mass.max()*.005,1.e-9)
    def sample(d):
        # Continuous bilinear readback also preserves UV copies.
        cols=[(field(b*np.repeat(col,4))/np.maximum(mass,minimum))[key] for col in d.T]
        return (np.stack(cols,axis=2)*a[:,:,None]).sum(1)
    return sample

def fallback(frames,x,mouth):
    # Measured D5 contact/lining anchors also drive the newly active game
    # endpoints. The broad expression layer below differentiates their intent.
    get=lambda j:frames['f'+str(j)]
    m=(mouth[0,0]+mouth[2,0])*.5
    q=(x-m)/(mouth[2,0]-mouth[0,0])
    side=smooth((q+.32)/.64).astype('f')[:,None]
    return {
        32:.70*get(30)+.15*get(34),
        33:.78*get(31)+.15*get(35),
        36:.48*get(30)+.12*get(34),
        37:.48*get(31)+.42*get(42),
        38:get(26)*(.09+.83*side),
        40:get(26)*(.09+.83*(1-side)),
        43:1.14*get(42),
        44:.65*get(34)+.05*get(30),
        45:.62*get(35)+.32*get(54)
    }

def cross(v):
    a,b,c=v.transpose(1,0,2)
    return np.cross(b-a,c-a)

def bounded(p,tri,normal,base,delta):
    """Backtrack high-frequency transfer on marginal skin triangles.

    Keep every triangle that was oriented in the base pose oriented, and
    retain a margin against degeneracy. Vary only the added motion.
    """
    if not len(tri):return base,0.
    v=(p+base)[tri]
    old=np.einsum('ij,ij->i',cross(v),normal)
    safe=np.maximum(old*.18,0)
    for step in (1.,.5,.25,.125,.0625):
        proposal=(base+step*delta).astype('<f4')
        now=np.einsum('ij,ij->i',cross((p+proposal)[tri]),normal)
        if ((now>=safe)|(now>=old-1.e-14)).all():return proposal,step
    return base,0.

def brow_travel(p,face,normals,delta,locked):
    """Reserve compression room for game sliders without relocating the brows.

    Follow each skin triangle along the full brow ramp. Its area projected
    onto its own rest normal is quadratic in the action weight. Bound the
    contraction of nondegenerate patches to 2/3. Eye and jaw channels never
    pass through this limiter.
    """
    def dot(x,y):
        return np.einsum('ij,ij->i',x,y)
    area2=dot(normals,normals)
    mask=(area2>1.e-18)&(delta!=0).any(1)[face].any(1)
    if not mask.any():
        return delta,1.
    f=face[mask]
    n=normals[mask]/area2[mask,None]
    anchor=np.zeros_like(delta)
    anchor[locked]=delta[locked]
    a,b,c=(p+anchor)[f].transpose(1,0,2)
    start=dot(np.cross(b-a,c-a),n)
    # A pinned lid can pull against its neighbour if only the free motion
    # is scaled to zero. In that case preserve the original checked pose.
    if np.any(start<=0.):
        return delta,1.
    x,y,z=(delta-anchor)[f].astype(float).transpose(1,0,2)
    first=dot(np.cross(y-x,c-a)+np.cross(b-a,z-x),n)
    second=dot(np.cross(y-x,z-x),n)
    turning=-.5*first/np.maximum(second,1.e-18)
    def safe(t):
        mid=np.clip(turning,0.,t)
        room=start-np.minimum(start,1.)/3.
        return min((room+t*(first+t*second)).min(),(room+mid*(first+mid*second)).min())>=0.
    if safe(1.):
        return delta,1.
    lo,hi=0.,1.
    for _ in range(16):
        mid=(hi+lo)*.5
        if safe(mid):lo=mid
        else:hi=mid
    if lo<=0.:
        return delta,1.
    proposal=(anchor+(delta-anchor)*lo).astype('<f4')
    before=dot(cross((p+delta)[f]),n)
    after=dot(cross((p+proposal)[f]),n)
    if np.any(after<np.minimum(before*.5,.12)):
        return delta,1.
    return proposal,lo

def apply(work,z,frames,rims):
    """Add calibrated cheek, brow and mouth motion. Return a QA summary."""
    from d5 import rows
    import mapping40
    p=work.v[:,:3]
    t=work.faces
    width=work.w
    q=rows(p,work.center,width)
    x,y,depth=q.T
    upper,lower=work.lips.T
    boundary=work.inner.min()
    face=t[(t.max(1)<boundary)&(work.group==0)]
    normal=cross(p[face])
    valid=np.linalg.norm(normal,axis=1)>1.e-13
    face=face[valid];normal=normal[valid]
    index_limit=work.inner.max()+1
    # Only vertices on the face already established as mobile before hair
    # classification are eligible. Region boundaries fade out smoothly.
    mobile=np.zeros(len(p),bool)
    for delta in frames.values():mobile|=delta.any(1)
    mobile[work.fixed]=False
    mobile[boundary:]=False
    # Keep a true zero corridor around each aperture including eye lining.
    eye_distance=np.ones(len(p))
    for j in (0,4):
        a,b,c,d=z[j:j+4]
        dx=np.maximum(0,np.maximum(a[0]-x,x-c[0]))
        dy=np.maximum(0,np.maximum(b[1]-y,y-d[1]))
        eye_distance=np.minimum(eye_distance,np.hypot(dx,dy))
    free=smooth((eye_distance-.018)/.050)*smooth((depth+.32)/.13)
    fixed=np.r_[np.asarray(work.fixed,int),np.flatnonzero(~mobile[:work.original])]
    if len(fixed):
        dist=cKDTree(p[fixed]).query(p,distance_upper_bound=.055*width)[0]
        free*=smooth((dist/width-.002)/.052)
    free[~mobile]=0
    rim=np.unique(np.concatenate([np.asarray(r).ravel() for r in rims]))
    locked=np.arange(len(p))>=boundary
    locked[rim]=True
    dist=cKDTree(p[rim]).query(p,distance_upper_bound=.044*width)[0]
    free*=smooth((dist/width-.004)/.04)
    # Keep both lip edges and all rows of the lining at their original
    # relative positions. Identical offsets will be copied to all rows.
    free[lower]=free[upper]
    # Missing landmarks are recoverable only after the original D5 solve.
    # Calibration, array integrity and unexpected projection errors still fail.
    source=calibration()
    ids=np.flatnonzero(mobile&(free>0))
    sample=None
    reason=''
    conf=np.zeros(len(ids))
    try:
        data=mapping40.transfer(p,t,work.center,width,z,None,fixed=work.fixed,
                                lips=work.lips,inner=work.inner,skip_skin=True)
    except mapping40.MappingUnavailable as exc:
        reason=str(exc)
    else:
        index=data['index'][ids]
        bary=data['bary'][ids]
        conf=data['confidence'][ids]
        assert np.isfinite(bary).all() and np.isfinite(conf).all()
        assert not len(index) or (index.min()>=0 and index.max()<len(source[1]))
        if np.count_nonzero(conf>.30)>=12:
            sample=layer(p[ids],np.clip(conf,0.,1.),width,work.center)
        else:
            reason='表情区域稳定采样点不足。'
    # Local size comes from the annotated mouth/eyes on this actual face.
    mouth_span=z[10,0]-z[8,0]
    eye_span=z[6,0]-z[0,0]
    max_brow=np.mean([z[j+3,1]-z[j+1,1] for j in (0,4)])*width*.22
    max_mouth=mouth_span*width*.057
    # Blend the broad cheek signal into the jaw, without crossing the eyelid
    # or shifting the nose/lip seam in a blink.
    mid_eye=max(z[3,1],z[7,1])
    begin=mid_eye+.07*(z[9,1]-mid_eye)
    cheeks=smooth((y-begin)/(.30*(z[9,1]-mid_eye)))
    brow=smooth((mid_eye-y)/max(.01,.19*eye_span))
    extras=fallback(frames,x,z[8:])
    active={};summary={}
    count=0
    for key in ACTIVE:
        name='f'+str(key)
        if key<=15 or key==42:
            # The solver's aperture trajectories and ordinary jaw opening
            # remain byte-identical; do not change the sight clearance proof.
            active[name]=frames[name]
            continue
        d=extras.get(key,frames.get(name))
        if key in extras:
            # Rarely, even an interpolated anchor can invert a thin wedge.
            ref={32:30,33:31,36:30,37:31,38:26,40:26,43:42,44:34,45:35}[key]
            known=frames['f'+str(ref)]
            d,_=bounded(p,face,normal,known,d-known)
        if sample is None:
            active[name]=d
            continue
        near=source[key][index]
        mapped=(near*bary[:,:,None]).sum(1)
        local=sample(mapped)
        is_brow=key<26
        mask=brow if is_brow else cheeks
        bound=max_brow if is_brow else max_mouth
        # Bound the native response by the proportions of the current
        # model instead of moving a lip by the reference's absolute length.
        magnitude=np.linalg.norm(local,axis=1)
        local*=np.minimum(1.,bound/np.maximum(magnitude,1.e-12))[:,None]
        correction=np.zeros_like(p)
        gain=.60 if key in extras else .40 if is_brow else .30
        correction[ids]=local*(gain*free[ids]*mask[ids])[:,None]
        correction[np.linalg.norm(correction,axis=1)<width*1.e-8]=0
        correction[lower]=correction[upper]
        correction[work.inner]=correction[upper]
        affected=correction.any(1)[face].any(1)
        chosen,step=bounded(p,face[affected],normal[affected],d,correction)
        travel=1.
        if is_brow:
            chosen,travel=brow_travel(p,face,normal,chosen,locked)
        assert np.isfinite(chosen).all() and not chosen[work.fixed].any()
        assert np.array_equal(chosen[index_limit:],d[index_limit:])
        assert np.array_equal(chosen[rim],d[rim])
        shift=float(np.linalg.norm(chosen-d,axis=1).max())
        count+=int(shift>0)
        summary[name]=dict(scale=step,change=shift,travel=travel)
        active[name]=chosen
    assert all(np.array_equal(active['f'+str(i)],frames['f'+str(i)]) for i in (*range(1,16),42))
    assert all(np.isfinite(a).all() and a.any() and not a[work.fixed].any() for a in active.values())
    frames.clear();frames.update(active)
    if not count and not reason:reason='局部形变未通过表面保护检查。'
    return dict(mode='regional' if count else 'd5',reason=reason,
                transferred=count,added=len(extras),active=len(active),
                coverage=int((conf>.3).sum()),selected=len(ids),layers=summary,
                protectedEdits=0,neutralMaxDelta=0,previewMix=list(MIX))
