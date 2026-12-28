"""Resolve a folded nape boundary on an unlabelled bust.

Only considered after the normal join fails. All measurements use this
model's cut, material samples and source triangles. No saved model lookup.
"""
import numpy as np
import geometry as g
import nape
from strand import _parts, bind

# Angular histogram resolution, independent of the editable guide handles.
BINS = 36
STEP = np.pi / BINS


def profile(A, f, T, mask, o):
    v = A[f].mean(1)
    theta = g.angle(v)
    az = (theta + np.pi) % (2*np.pi) - np.pi
    rho = nape.radius(v)
    dy = v[:,1] - g.height(v,o)
    R = nape.SCALE
    front = (~mask) & (np.cos(theta)>.8) & (rho>.5*R) & (rho<1.5*R) & (abs(dy)<.34*R)
    if front.sum()<8:
        return
    scale = np.clip(np.median(rho[front]),.8*R,1.2*R)
    near = (rho>.52*scale) & (rho<1.35*scale) & (dy>-.46*scale) & (dy<1.25*scale)
    hair = near & mask & (np.cos(theta)<.35)
    if hair.sum()<12:
        return
    rgb = g.sample(T,v[:,6:]).astype(float)
    face, root = [np.median(rgb[i],0) for i in (front,hair)]
    contrast = np.linalg.norm(face-root)
    if contrast<40:
        return
    # Compare chromaticity after projecting out local illumination. An
    # outward-facing, shaded continuation of the neck can be much darker
    # than the median anterior skin. Do not reject it on brightness alone.
    tri = A[f,:3]
    fn = g.unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    dot = fn[:,0]*np.sin(theta)+fn[:,2]*np.cos(theta)
    brightness = (rgb@face)/max(1.,face@face)
    residual = np.linalg.norm(rgb-brightness[:,None]*face,axis=1)/max(1.,np.linalg.norm(face))
    tint = face-face.mean()
    along = ((rgb-root)@(face-root))/(contrast*contrast)
    plausible = (residual<.14)&(brightness>.30)&(brightness<1.28)&(along>.15)
    if np.linalg.norm(tint)>12:
        plausible &= (rgb@tint)/(tint@tint)>.42
    skin = near & (dy>-.15*scale) & (dy<.92*scale) & (dot>.5) & plausible & (~mask)
    # Walk outward independently on the two sides. Stop at two empty
    # bins. Use the inner layer's width so an unrelated outer strand or an
    # earring cannot extend the measured skin arc indefinitely.
    ends, layers = [], []
    for sign in (-1,1):
        arc = sign*az
        valid = skin & (arc>.6)
        angles = arc[valid]
        hist, edges = np.histogram(angles,bins=BINS,range=(0,np.pi))
        i = int(np.ceil(.6/STEP))
        while i+1<len(hist) and hist[i:i+2].sum():
            i+=1
        support = valid & (arc<edges[i])
        if support.sum()<10 or np.count_nonzero(hist[:i])<6:
            return
        end = np.quantile(arc[support],.98)
        if not 1.10<end<2.7:
            return
        ends.append(end)
        side = support & (arc>end-.45)
        if side.sum()<4:
            return
        inner = np.quantile(rho[side],.3)
        # A secondary, dark or inward-facing layer must actually be
        # present locally. Do not turn a clean single sheet into hair.
        back = near & (abs(arc-end)<.4) & (rho>inner-.08*scale)
        folded = back & ((dot<-.15) | ((along<.22)&(rho>inner+.06*scale)))
        layers.append(bool(folded.sum()>=4 and np.any(back & (mask | (along<.22)))))
    if not any(layers):
        return
    return np.array(ends), np.array(layers), along, near, az, scale, plausible


def candidates(original,o):
    """Yield bounded alternatives from the initial groups, never from the
    M1.1 cleanup that might already have swallowed the shaded inner sheet."""
    a,f,T,tags,(mask,locks,info) = original
    if locks is None or o['kind']!='hair' or o['nape']['mode']=='off':
        return
    A = g.transform(a,o)
    measured = profile(A,f,T,mask,o)
    if measured is None:
        return
    ends,layers,along,near,az,scale,plausible = measured
    # Protect explicit part roles, all painted triangles and labelled parts.
    free = near & (_parts(f,tags,o)==0) & (~np.asarray(tags,bool))
    for part in getattr(tags,'parts',()):
        if part.get('skin') or part.get('tag'):
            free[part['start']:part['start']+part['faces']]=False
    side = (az>0).astype(int)
    free &= layers[side]
    cap = ends[side]
    u = abs(az)
    last = None
    # The sampling uncertainty is measured in angular cells. Retain as much
    # anterior skin as possible, exploring nearby cuts if the flank doubles
    # back, with no automatic change to the requested height or tilt.
    for cells in (1.25,.75,1.5,2.,.5,2.5,3.,3.5):
        edge = cap-cells*STEP
        seam = free & (u>edge-3*STEP) & (u<cap+1.55*STEP)
        outside = (u>edge) | ((along<.22)&~plausible)
        result = mask | (seam & outside)
        if np.array_equal(result,mask) or (last is not None and np.array_equal(result,last)):
            continue
        last = result
        if result.all() or len(np.unique(f[result]))>=180000:
            continue
        # Preview the exact input triangles before paying for a complete
        # rebind. The accepted reconstruction is rechecked after binding.
        mesh, tri = g.compact(A,f[result])
        stats = dict(warnings=list(info['warnings']),faces=int(result.sum()),
                     neckBoundaryFaces=int(np.count_nonzero(mask!=result)))
        trial = (*original[:4],(result,(mesh[:,:3],tri,mesh[:,6:]),stats))
        report = dict(changedFaces=stats['neckBoundaryFaces'], scale=float(scale),
                      support=np.degrees(ends).tolist(), insetDegrees=float(np.degrees(cells*STEP)),
                      layered=layers.tolist())
        yield trial, report


def bind_candidate(trial,o):
    a,f,_,_,(mask,_,stats) = trial
    locks = bind(g.transform(a,o),f,mask,o,stats)
    return (*trial[:4],(mask,locks,stats))


def check_patch(mesh,trace):
    """Cheap rejection before committing to full material and quality checks.
    The existing independent QA still checks the actual saved export."""
    from neck_intersections import contacts
    p,f,_,_,_ = mesh
    patch=trace.get('rear_patch')
    g.require(patch is not None,'未找到有效后颈补片，请调节两侧裁线。')
    region = np.arange(len(f))>=patch['firstFace']
    g.require(next(contacts(p[f,:3],region,len(f)),None) is None,
              '补片与侧颈相交，请调整发束分组或微调两侧裁线。')


def resolve(original,o,solve,report,progress):
    """First replay M1.1. Retry only failed open cuts, never a closed neck.
    Hair binding changes low strands, so a trial never authorizes export.
    Every accepted candidate runs the real binding and final mesh checks.
    """
    initial=nape.refine(original,o)
    report['defer_roof']=True
    try:
        return initial,report,solve(initial,report,o)
    except ValueError as exc:
        first=exc
    attempts=[(initial,report)]
    if initial is not original:
        fallback={'defer_roof':True}
        try:
            return original,fallback,solve(original,fallback,o)
        except ValueError:
            attempts.append((original,fallback))
    diag=report.get('nape',{})
    if (o['kind']!='hair' or o['nape']['mode']=='off' or
            diag.get('state') not in ('legacy','rebuilt')):
        raise first
    progress('核对两侧皮肤、外层发片和后颈遮挡')
    settings=dict(o,_flankRepair=True)
    # A small opening can fail the legacy walk even with valid segmentation.
    if diag['state']=='legacy':
        small={'defer_roof':True}
        try:
            sol=solve(original,small,settings)
            check_patch(sol[-1],small)
            small['flankRepair']=True
            return original,small,sol
        except ValueError:
            attempts.append((original,small))
    # A valid side profile can expose a gap that the first (folded) cut
    # never reached. Retain the best bound diagnostic and its exact mask,
    # never the unbound draft. This does not create a preview ticket.
    best=None
    def remember(attempt,data):
        nonlocal best
        info=attempt.get('nape',{})
        if info.get('uncovered') and (best is None or
                len(info['uncovered'])<len(best[0]['uncovered'])):
            best=(info,data[-1][0],data[-1][2])
    for trial,details in candidates(original,o):
        dry={'defer_roof':True}
        try:
            draft=solve(trial,dry,settings)
            check_patch(draft[-1],dry)
        except ValueError:
            if not dry.get('nape',{}).get('uncovered'):
                continue
        try:
            prepared=bind_candidate(trial,o)
        except ValueError:
            continue
        actual={}
        try:
            solution=solve(prepared,actual,settings)
            check_patch(solution[-1],actual)
        except ValueError:
            remember(actual,prepared)
            continue
        patch=actual['rear_patch']
        note=actual['nape'].get('recovery',{})
        note.update(details,method='flanks+roof' if note else 'flanks',
                    coveredSamples=patch['coveredNeutralSamples'])
        actual['nape']['recovery']=patch['recovery']=note
        actual['flankRepair']=True
        return prepared,actual,solution
    # No alternate grouping worked. Retain the original grouping and allow
    # only a bounded local adjustment of the free upper edge.
    for data,prior in attempts:
        missing=prior.get('nape',{}).get('uncovered')
        if not missing:
            continue
        remember(prior,data)
        final={}
        try:
            solution=solve(data,final,settings)
            check_patch(solution[-1],final)
        except ValueError:
            remember(final,data)
            continue
        final['flankRepair']=True
        return data,final,solution
    if best is not None:
        report['nape'],report['diagnosticMask'],report['diagnosticInfo']=best
    if report.get('nape',{}).get('uncovered'):
        raise ValueError('发束未遮住重建上沿，请在俯视图定位缺口，检查发束分色或微调两侧裁线。')
    raise first
