"""Local fitting in the sloping native opening's coordinate frame."""
import numpy as np
from scipy.spatial import cKDTree
from geometry import R,require,unit,smooth

def clearance(U, axis, origin, radius):
    # Small local corrections can reserve extra height for the loft. On deep
    # cuts, preserve the width of the M2.1 compression band to avoid folds.
    gap = float((U @ axis).min()-origin)
    from geometry import angle, around
    # When the selected throat is already narrower than the native lip,
    # raising it would make the anterior depression longer and deeper.
    q = angle(U)
    front = np.cos(q) > .5
    if not front.any(): return .20
    ray = np.c_[np.sin(q), np.zeros(len(q)), np.cos(q)]
    dr = ((U-around(R,q,R))*ray).sum(1)
    margin = np.quantile(dr[front], .1)/radius
    return .20 + .055*smooth((gap/radius-.08)/.09)*smooth(margin/.075)


def shorten(S,F,U,real,move,fit):
    from capture import RAD,SLOPE,LEVEL
    from sleeve import turn
    axis=np.array([0.,1.,SLOPE])
    origin=LEVEL-.045*SLOPE
    floor=origin+RAD*clearance(U,axis,origin,RAD)
    gap=U@axis-floor
    rigid=np.zeros(len(S),bool)
    fit.update(compression=0.,compressedPoints=0)
    if min(gap)>=0:return rigid
    require(min(gap)>-RAD*1.25,'裁线已经深入身体，请上移到衣领以上。')
    V=S[:,:3]
    # Use one monotone affine map on all low source fragments. Independent
    # transforms of neighbouring folds can cause them to pass through one
    # another. The frontal face and the separate hair mesh stay rigid.
    mid=(V[:,2]-move[2])>R[:,2].max()+.49*RAD
    # Accommodate low rigid jaws without displacing a single facial point.
    # Keep the transition strictly below the protected oblique envelope.
    limit=float(np.min(V[mid]@axis,initial=origin+.40*RAD))-.01*RAD
    border=min(origin+.39*RAD,limit)
    floor=min(floor,origin+.73*(border-origin))
    require(border>origin+.14*RAD,'下颌与原生颈圈间距不足，请略加长颈部。')
    gap=U@axis-floor
    if min(gap)>=0:return rigid
    pivot=R[:,2].max()+.49*RAD+move[2]
    tilt=.04 if border<origin+.39*RAD else 0.
    # A very oblique, thin source triangle may become back-facing at the
    # contact even though the continuous map has positive determinant.
    # Test alternate inclinations on copies, keeping the cut and jaw fixed.
    source_axis=axis.copy()
    ceiling=border
    before=turn(V,F)
    valid=(before*before).sum(1)>1.e-25
    captured=cKDTree(U[:real]).query(V)[0]<1.e-6
    near=captured[F].any(1)
    winner=None
    for extra in dict.fromkeys((tilt,.10,.06,.02,0.,.16)):
        axis=source_axis+[0.,0.,extra]
        border=ceiling+pivot*extra
        span=border-U@axis
        if np.any(span[gap<0]<=0):continue
        gain=float(np.max(-gap/np.maximum(1.e-8,span)))
        if gain>=.97:continue
        factor=1.-gain
        delta=np.maximum(0,border-V@axis)*(1.-factor)
        upper=np.maximum(0,span)*(1.-factor)
        changed=delta>0
        if np.any(changed&mid):continue
        candidate=V.copy()
        candidate[:,1]+=delta
        after=turn(candidate,F)
        if np.any((before*after).sum(1)[valid]<=0):continue
        # Transport the authored normals through this candidate's Jacobian.
        ns=S[:,3:6].copy()
        n=ns[changed]
        n+=n[:,1,None]*(1./factor-1.)*axis
        ns[changed]=unit(n)
        mismatch=int(np.sum((after[near]*ns[F[near]].mean(1)).sum(1)<=0))
        if winner is not None and mismatch<winner[0]:
            # A different plane is eligible only if the entire deformed
            # surface remains clear of itself and the fixed game body.
            from neck20 import crossings
            active=changed[F].any(1)
            trial=crossings(candidate,F,active)
            if trial:
                original=crossings(V,F,active)
                if trial.keys()-original.keys():continue
        if winner is None or mismatch<winner[0]:
            winner=mismatch,candidate,upper,changed,ns,axis,border,gain,span
        if not mismatch:break
    require(winner is not None,'颈带压缩空间不足，请略加长颈部或抬高裁线。')
    _,candidate,upper,changed,ns,axis,border,gain,span=winner
    V[:]=candidate
    U[:,1]+=upper
    S[:,3:6]=ns
    fit.update(compression=float(upper.max()),compressedPoints=int(changed.sum()),room=float((1.-gain)*max(span)),compressionAxis=axis.tolist(),compressionBorder=float(border))
    return changed

def tangent_rows(out,ff,nskin,start,h,first,real,scale,gain=1.,chart=None):
    """Meet each source chord in its tangent plane, change only generated rows.
    Keep edges physically facing outwards, including short rows on UV splits.
    """
    from sleeve import turn
    base=out[start:start+h,:3]
    skin=out[:start,:3]
    dist,ix=cKDTree(skin).query(base)
    if chart is not None:
        # A chart can only resolve a true tied skin sample. No virtual
        # coordinates are copied into physical vertices or emitted normals.
        _,prior=cKDTree(chart).query(base)
        tie=np.linalg.norm(skin[prior]-base,axis=1)<=np.minimum(dist+1.e-12,1.e-7)
        ix[tie]=prior[tie]
    hit=(dist<1.e-6)&(np.arange(h)<real)
    normal=out[ix,3:6]
    rows=out[first:first+6*h,:3].reshape(6,h,3)
    current=rows[0]-base
    axis=np.array([0.,-1.,-.55])
    down=unit(axis-normal*(normal*axis).sum(1)[:,None])
    step=np.linalg.norm(current,axis=1)
    # Remove tangential sliding along the edge. Oblique attachment may
    # require a much shorter first step than linear interpolation.
    edge=unit(np.roll(base,-1,axis=0)-np.roll(base,1,axis=0))
    d=unit(np.cross(edge,normal))
    useful=hit&((d@axis)>.15)&((down@axis)>.12)
    stride=np.minimum(.013*scale,np.maximum(.003*scale,.72*step))
    change=(d*stride[:,None]-current)*useful[:,None]
    band=ff[nskin:]
    faces=band[(band>=first).any(1)&(band<first+h*4).all(1)]
    original=turn(out[:,:3],faces)
    reference=out[faces,3:6].mean(1)
    values=rows.copy()
    mix=np.full(h,float(gain))
    for _ in range(14):
        rows[:3]=values[:3]+np.array([1.,.62,.21])[:,None,None]*mix[None,:,None]*change
        fn=turn(out[:,:3],faces)
        # Use the geometric area and the outward frame rather than a
        # global slope. A true tangent can differ greatly from the old row.
        cross=np.linalg.norm(fn,axis=1)
        bad=((fn*reference).sum(1)<.04*cross)|(cross<.04*np.linalg.norm(original,axis=1))
        if not bad.any():break
        affected=faces[bad].ravel()
        pts=np.unique((affected[affected>=first]-first)%h)
        if not len(pts):break
        mix[pts]*=.5
        mix[mix<.001]=0
    return int(np.count_nonzero(useful&(mix>.999)))

