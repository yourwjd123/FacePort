"""A face-only veto for automatic hair growth on the calibrated source.

No rig or stage is built, and no marks from an expression plan are consumed.
Inputs are read-only in the same space as strand.select (already transformed).
"""
import numpy as np
from scipy.spatial import cKDTree


def _detect(A,f,T,c,w):
    # Keep the D5 projection and light. Compact the frontal subset before the
    # z-buffer pass so a dense back of the head need not be welded or rendered.
    import landmarks, preview
    local=(A[:,:3]-c)/w
    front=(local[:,2]>-.43)&(np.abs(local[:,:2]).max(1)<.52)
    sub=f[front[f].any(1)]
    if len(sub)<20:raise ValueError('正面几何不足')
    ids,idx=np.unique(sub,return_inverse=True)
    a=A[ids]
    im=preview.draw(a[:,:3],idx.reshape(-1,3),0,sz=480,attrs=a[:,6:8],
                    mode='source',zoom=1/w,center=c,ns=a[:,3:6],
                    light=(0,.1,.94),texture=T)
    points,notes=landmarks.landmarks(im)
    landmarks.verify(points)
    left,right=points[[1,3]].mean(0),points[[5,7]].mean(0)
    if (not np.isfinite(points).all() or not .24<right[0]-left[0]<.54
            or abs((left[0]+right[0])/2-.5)>.092 or abs(left[1]-right[1])>.065
            or abs(points[9,0]-.5)>.094 or not .59<points[9,1]<.88):
        raise ValueError('自动眼口轴与正面轮廓不一致')
    return points,notes


def _support(A,f,T,xyz,axis,mask):
    """Find the depth of the skin underneath dark eyebrows and lashes.

    Anchor to the colour of this face, not a fixed skin-tone palette. Mirror
    samples about the measured midline only as support for occluded areas.
    An absence of support must never strip protection off a feature.
    """
    from importer import sample
    x,y,z=xyz.T
    dx=x-axis
    sample_ids=np.flatnonzero((abs(dx)<.42)&(y>.018)&(y<.95)&(z>-.41)&(z<.08))
    support=np.full(len(x),np.nan)
    if len(sample_ids)<32:return support,0
    p=xyz[sample_ids]
    uv=A[f[sample_ids],6:8].mean(1)
    rgb=sample(T,uv).astype(float)
    seed=(abs(dx[sample_ids])<.21)&(p[:,1]>.43)&(p[:,1]<.665)&(p[:,2]>-.25)
    if seed.sum()<16:return support,0
    tone=np.median(rgb[seed],axis=0)
    radius=max(18.,.235*np.linalg.norm(tone))
    skin=np.linalg.norm(rgb-tone,axis=1)<radius
    if skin.sum()<30:return support,0
    # Limit the influence of dense duplicate triangles in a single atlas
    # patch: keep one representative per small physical cell.
    src=sample_ids[skin]
    # Choose the same representative even when the GLB triangles are reordered.
    src=src[np.lexsort((x[src],y[src],z[src]))]
    _,rep=np.unique(np.rint(xyz[src]*110).astype(np.int32),axis=0,return_index=True)
    src=src[rep]
    if len(src)<12:return support,0
    xy=np.c_[dx,y]
    ids=np.flatnonzero(mask)
    tree=cKDTree(xy[src])
    for batch in np.array_split(ids,1+len(ids)//16000):
        if not len(batch):continue
        d,ind=tree.query(xy[batch],k=9)
        # Prefer the same side. The far side is useful under hanging locks
        # only when nearby same-side skin is missing.
        far=d[:,4]>.054
        if far.any():
            dist,j=tree.query(xy[batch[far]]*[-1.,1.],k=9)
            use=dist[:,4]+.012<d[far,4]
            loc=np.flatnonzero(far)[use]
            d[loc]=dist[use]+.012
            ind[loc]=j[use]
        values=z[src[ind]]
        # A steep or ambiguous depth step is not reliable enough to unmask.
        depth=np.median(values,axis=1)
        valid=(d[:,4]<.089)&(np.median(abs(values-depth[:,None]),axis=1)<.035)
        support[batch[valid]]=depth[valid]
    return support,int(len(src))


def protect(A,f,T,o):
    """Return a boolean per source triangle and a JSON-safe diagnostic.

    Applies only to automatic growth. Explicit paint and part assignments
    remain the caller's responsibility. Deliberately independent of drive,
    landmarks, cut line and brush history.
    """
    import landmarks
    report=dict(method='d5',notes=[],protected=0,uncertain=False)
    if not len(f):return np.zeros(0,bool),dict(report,method='empty',uncertain=True)
    try:
        center,w=landmarks.frame(A[:,:3])
    except ValueError as err:
        # No reliable forward surface at all. Veto automatic expansion only,
        # rather than guessing where the face is or modifying an existing mask.
        return np.ones(len(f),bool),dict(report,method='unavailable',uncertain=True,
                                         protected=int(len(f)),notes=[str(err)])
    xyz=(A[f,:3].mean(axis=1)-center)*[1.,-1.,1.]/w+[.5,.5,0.]
    x,y,z=xyz.T
    report.update(center=center.tolist(),width=float(w),points=[])
    try:
        points,notes=_detect(A,f,T,center,w)
        report.update(points=points.tolist(),notes=list(notes))
    except (ValueError,FloatingPointError) as err:
        notes=report['notes']=[str(err)]
    if notes:
        # Normalized fractions of the measured D5 crop. The bridge remains
        # centred at the real nose tip. Never rely on unsupported eye picks.
        report.update(method='fallback',uncertain=True)
        eye_x,eye_y,half=.19,.335,.118
        eyes=np.array([[.5-eye_x,eye_y],[.5+eye_x,eye_y]])
        radii=np.full(2,half)
        mouth=np.array([.5,.735])
        lip_radius=.176
    else:
        eyes=np.array([points[[1,3]].mean(0),points[[5,7]].mean(0)])
        radii=(points[[2,6],0]-points[[0,4],0])*.5
        mouth=points[9]
        lip_radius=max(mouth[0]-points[8,0],points[10,0]-mouth[0])
    span=eyes[1,0]-eyes[0,0]
    mid=eyes.mean(0)
    axis=np.interp(y,[mid[1],.573,mouth[1]],[mid[0],.5,mouth[0]])
    dx=abs(x-axis)
    line=mid[1]+(x-mid[0])*(eyes[1,1]-eyes[0,1])/span
    # Widen at the eyes and brows, taper before the temples. The convex
    # midface is narrower towards the chin, where sideburns often hang.
    ocular=np.zeros(len(f),bool)
    brow=ocular.copy()
    lashes=ocular.copy()
    for (ex,ey),r in zip(eyes,radii):
        u=abs(x-ex)/min(r+.095*span,.17)
        v=(y-ey)/span
        ocular|=(u**4+(v/.27)**4<=1)
        brow|=((u/1.02)**4+((v+.266)/.225)**4<=1)
        # Real lashes may project several millimetres in front of the skin
        # at the outer canthus. Depth alone cannot distinguish them reliably.
        lashes|=(u<1.)&(abs(v)<.192)
    side=dx<min(.91*span,.36)
    lashes&=side
    ocular=(ocular&side)|lashes
    brow&=side
    lip=((x-mouth[0])/(lip_radius+.09*span))**4+((y-mouth[1])/(.30*span))**4<=1
    width=np.interp(y-line,[-.33*span,0.,.43*span,.76*span,1.33*span],
                    [.30,.59,.72,.59,.45])*span
    middle=(dx<width)&(y>line-.35*span)&(y<mouth[1]+.31*span)
    front=(z>-.39)&(z<.125)
    protected=(ocular|brow|lip|middle)&front
    depth,count=_support(A,f,T,xyz,axis,protected)
    # Only release clearly separated layers (e.g. loose bangs). Never
    # release a lash, lip, nose or lower midface because of its own relief.
    core=lashes|lip|(middle&(y>line-.10*span))
    test=np.isfinite(depth)&~core
    ahead=test&(z-depth>np.where(ocular,.055,.041))
    behind=test&(depth-z>.082)
    protected&=~(ahead|behind)
    report.update(protected=int(protected.sum()),depthSamples=count,
                  foreground=int(ahead.sum()),behind=int(behind.sum()),
                  regions={k:int((v&protected).sum()) for k,v in
                           [('eyes',ocular),('lashes',lashes),('brows',brow),
                            ('mouth',lip),('midface',middle)]})
    return protected,report
