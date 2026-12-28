"""C1 relief of a sharp compression boundary on the retained neck.

The M2.0 solve is kept as a complete fallback. Never repick a contour, change
a protected sample, move a native row, or attach a strand in this pass.
"""
import numpy as np
from scipy.spatial import cKDTree

from geometry import unit
from neck_angles import deg, metrics, normal
from neck_intersections import edge_hits


def fair_contact(out, faces, count, start, width, first, real, scale, order=True):
    """Project the first generated step toward the actual incident face plane.

    A shading normal (especially one interpolated across a UV boundary) need
    not be perpendicular to the triangle cut by the user. Only unambiguous,
    real cut edges supply tangent planes. Keep the original active-set guard.
    """
    from sleeve import turn
    xyz = out[:, :3]
    skin, band = faces[:count], faces[count:]
    cut = (band >= start) & (band < start + real)
    touch = band[(cut.sum(1) == 2) & (band >= first).any(1)]
    if not len(touch):
        return
    edges = np.sort(touch, axis=1)[:, :2] - start
    lower = touch.max(1) - first
    dist, point = cKDTree(xyz[start:start+real]).query(xyz[:start])
    adjacent = skin[((dist < 1.e-6)[skin]).sum(1) == 2]
    ids = np.where(dist < 1.e-6, point, -1)[adjacent]
    left, right = np.sort(ids, axis=1)[:, 1:].T
    key, ix, freq = np.unique(left * width + right, return_index=True, return_counts=True)
    lookup = dict(zip(key[freq == 1], ix[freq == 1]))
    match = np.asarray([lookup.get(l * width + r, -1) for l, r in edges])
    ok = (match >= 0) & (lower < width)
    if not ok.any():
        return
    rows = xyz[first:first+6*width].reshape(6, width, 3)
    idx = lower[ok]
    plane = normal(xyz, adjacent[match[ok]])
    error = xyz[start + edges[ok, 0]] - rows[0, idx]
    shift = np.zeros_like(rows[0])
    shift[idx] = plane * (plane * error).sum(1)[:, None]
    mag = np.linalg.norm(shift, axis=1)
    shift *= np.minimum(1., .01 * scale / np.maximum(1.e-12, mag))[:, None]
    local = band[(band >= first).any(1) & (band < first+4*width).all(1)]
    original = turn(xyz, local)
    geometric = unit(original)
    reference = out[local, 3:6].mean(1)
    initial = rows[:3].copy()
    gain = np.full(width, .91)
    for _ in range(12):
        rows[:3] = initial + np.array([1., .38, .1])[:, None, None] * shift * gain[:, None]
        new = turn(xyz, local)
        area = np.linalg.norm(new, axis=1)
        bad = (((new * reference).sum(1) < .05 * area)
               | (area < .35 * np.linalg.norm(original, axis=1))
               | ((new * geometric).sum(1) < .70 * area))
        if not bad.any():
            break
        adjacent = local[bad].ravel()
        affected = np.unique((adjacent[adjacent >= first] - first) % width)
        gain[affected] *= .5
        gain[gain < .005] = 0.
    if order:_order_slices(xyz, band, rows, first, width, scale)


def _order_slices(xyz, band, rows, first, width, scale):
    """Keep the lower point below its two upper neighbours *at the same ray*.

    Comparing column heights alone misses a reversal in narrow oblique
    triangles. Intersect the opposing chord with the current radial plane.
    Only generated points in the first five rows may move down.
    """
    tri = band[(band >= first).any(1) & (band < first+5*width).all(1)]
    depth = np.maximum(-1, (tri - first) // width)
    keep = np.ptp(depth, axis=1) == 1
    tri, depth = tri[keep], depth[keep]
    bottom = depth == depth.max(1)[:, None]
    single = bottom.sum(1) == 1
    order = np.argmax(bottom == single[:, None], axis=1)
    a, b, c = np.take_along_axis(tri, (order[:, None] + [0, 1, 2]) % 3, axis=1).T
    x = xyz[:, [0, 2]] + [0., .045]
    tangent = x[a, ::-1] * [1., -1.]
    denom = ((x[c] - x[b]) * tangent).sum(1)
    usable = np.abs(denom) > 1.e-9*scale**2
    w = ((x[a] - x[b]) * tangent).sum(1) / np.where(usable, denom, 1.)
    w = np.clip(w, -3., 4.)
    sign = np.where(single, 1., -1.)
    for _ in range(6):
        gap = sign * (xyz[a, 1] - ((1.-w)*xyz[b, 1] + w*xyz[c, 1]))
        down = np.zeros(len(xyz))
        needed = np.minimum(.005 * scale, gap + .00045 * scale) * usable
        np.maximum.at(down, np.where(bottom, tri, 0), needed[:, None])
        rows[:5, :, 1] -= down[first:first+5*width].reshape(5, width)


def _trial(mesh, trace, source, options, local=False):
    from capture import RAD, LEVEL, SLOPE, join, backing
    p, f, r, band, upper = mesh
    original, line = source
    k, h = len(original), len(upper)
    nskin = trace['native']['firstFace']
    skin = f[:nskin]
    fit = trace['fit']
    xyz = original[:, :3] + fit['translation']
    axis = np.array(fit.get('compressionAxis',[0., 1., SLOPE]))
    border = fit.get('compressionBorder',LEVEL - .045*SLOPE + .39*RAD)
    movable = ~trace['rigid']
    # Measure a crease induced by compression, excluding detached sheets.
    # A mild fit, an already smooth jaw, and an uncompressed face stay exact.
    crossings = skin[(movable[skin].any(1) & ~movable[skin].all(1))
                     & trace.get('mainFaces', True)]
    edge = np.stack([crossings.ravel(), np.roll(crossings, 1, axis=1).ravel()], axis=1)
    i, j = np.unique(np.sort(edge, axis=1), axis=0).T
    select = (movable[i] != movable[j]) & (xyz[i, 2] > .4 * RAD)
    i, j = i[select], j[select]
    if len(i) < 3:
        return None

    def jump(n):
        return float(np.median(deg(n[i], n[j])))

    old, raw = jump(p[:, 3:6]), jump(original[:, 3:6])
    if old < raw + 8.:
        return None
    # Integrate a positive scale field j(t) with j(0)=1 and choose its
    # asymptote so the deepest point still lands on the original floor.
    # x(t) = c*t + (1-c)*w*(1-exp(-t/w)). This gives the exact rigid
    # tangent at the top instead of a piecewise-affine compression kink.
    room = fit.get('room', .19 * RAD)
    depth, w = room + fit['compression'], .05 * RAD
    if local:
        # Keep the original compression and derivative on the entire contact
        # ring. Soften only the onset at the rigid boundary. The derivative
        # is bounded below by c-1.5*w*(1.-c)/extent and stays positive.
        from scipy.spatial import cKDTree
        cut=cKDTree(line[:len(trace['line'])]).query(original[:,:3])[0]<1.e-6
        incident=np.unique(skin[cut[skin].any(1)])
        if not len(incident):return None
        extent=min(.72*depth, .97*float(np.min(border-xyz[incident]@axis)))
        if extent<.06*RAD:return None
        c=room/depth
        w=min(.05*RAD,.48*c*extent)
        def sample(v):
            t=np.maximum(0.,border-v@axis)
            x=np.minimum(1.,t/extent)
            fade=(1-x)**2*(1.+2*x)
            area=w*(-np.expm1(-t/w))
            delta=(1.-c)*(t-area*fade)
            slope=c+(1.-c)*(np.exp(-t/w)*fade-6.*area*x*(1.-x)/extent)
            return delta,slope
        movable=movable&((border-xyz@axis)<extent)
    else:
        area = -w * np.expm1(-depth/w)
        c = (room - area) / (depth - area)

        def sample(v):
            t = np.maximum(0., border - v @ axis)
            delta = (1.-c) * (t + w*np.expm1(-t/w))
            return delta, c + (1.-c)*np.exp(-t/w)

    if not movable.any():return None
    shift, derivative = sample(xyz[movable])
    trial = p.copy()
    trial[:k, 1][movable] = xyz[movable, 1] + shift
    # A partial inverse transpose in log scale preserves the authored
    # shading on narrow, strongly compressed triangles. At t=0 the shading
    # transport and the physical Jacobian are both the identity.
    n = original[movable, 3:6]
    transport=derivative**(-.61)
    if local:
        # Keep the gradual M2.1 lighting response at the protected end.
        # A compressed cuff can have a much shorter physical easing length.
        # At the incident triangles rejoin the exact affine normal field.
        t=np.maximum(0.,border-xyz[movable]@axis)
        blend=np.clip((t/extent-.30)/.70,0.,1.)
        blend=(blend*blend*(3.-2.*blend))**2
        transport=(1.-blend)*(c+(1.-c)*np.exp(-t/(.05*RAD)))**(-.61)+blend/derivative
    trial[:k, 3:6][movable] = unit(n+n[:,1,None]*(transport-1.)[:,None]*axis)
    after = jump(trial[:, 3:6])
    if after >= old:
        return None
    up = line + fit['translation']
    up[:, 1] += sample(up)[0]
    if local:up=upper.copy()
    trial[k:k+h, :3] = up
    # Check the deformed source itself, even if an unusual cut contains
    # folded clothing or disconnected fragments in the same height range.
    active = movable[skin].any(1)
    from sleeve import turn
    previous = turn(xyz, skin[active])
    current = turn(trial[:, :3], skin[active])
    if np.any(((previous * current).sum(1) <= 0.) & ((previous**2).sum(1) > 1.e-25)):
        return None
    record = dict(trace, fit=fit.copy(), _fair_contact=True)
    record.pop('rear_patch', None)
    record.pop('tangentChart', None)
    if local:
        # There is no new contact to rebuild in this trial.
        result=trial,f,r,band,up
        if 'rear_patch' in trace:record['rear_patch']=trace['rear_patch']
    else:
        loft = join(trial, skin, r, band, up, None, options, record)
        result = backing(*loft, record)
    vertices, faces, _, _, _ = result
    if not np.array_equal(faces, f) or vertices.shape != p.shape:
        return None
    # The native contact and all three lower conditioning rows were already
    # solved. Preserve them bit for bit, including the duplicate lip normals.
    native = trace['native']
    fixed = np.r_[native['target'], native['top'], native['layers'].ravel()]
    vertices[fixed] = p[fixed]
    record['fit']['nativeBand'] = fit['nativeBand']
    if not _safe(mesh, result, xyz, active, trace, RAD):
        if local:return None
        return _trial(mesh,trace,source,options,local=True)
    record['fit']['seam21'] = dict(applied=True, source=raw, before=old, after=after,
                                   samples=len(i), width=float(w), minScale=float(derivative.min()),fixedContact=local)
    record.pop('_fair_contact')
    record['eligible'] = ((cKDTree(up[:len(trace['line'])]).query(vertices[:k, :3])[0] < .44*RAD)
                          & trace.get('mainVertices', True))
    trace.update(record)
    return result

def _safe(mesh, result, source, active, trace, scale):
    from neck20 import crossings, folded, profile
    from throat import acceptable
    from longcut import groups
    p, f, r, b, _ = result
    prev = mesh[0]
    nskin = len(active)
    if not np.isfinite(p).all() or len(folded(p, f, np.arange(nskin, len(f)))):
        return False
    if not acceptable(profile(result), scale):
        return False
    # Include newly displaced *source* triangles against one another and
    # against the original body. Only a pre-existing source contact is exempt.
    hits = crossings(p, f, np.r_[active, np.ones(len(f)-nskin, bool)])
    for i, j in hits:
        if max(i, j) >= nskin:
            return False
        a, c = source[f[[i, j]]]
        if not (len(edge_hits(a, c)[0]) or len(edge_hits(c, a)[0])):
            return False
    band = groups(f, b, trace) == 1
    new = metrics(p[:, :3], f, p[:, 3:6], r, band)
    if (new['opposing_band_faces'] or new['skin_patch']['all']['opposing']
            or any(new[key]['matched'] != new[key]['expected'] for key in ('upper', 'lower'))):
        return False
    old = metrics(prev[:, :3], f, prev[:, 3:6], r, band)
    for region in ('all', 'front'):
        if region not in old['upper'] or region not in new['upper']:
            return False
        if new['upper'][region]['angle']['avg'] > old['upper'][region]['angle']['avg']:
            return False
        for key in ('nonmonotone_s', 'nonmonotone_y'):
            if new['sections'][region][key] > old['sections'][region][key]:
                return False
    return True


def refine(mesh, trace, options):
    """A failed candidate cannot disturb the completed M2.0 physical solve."""
    source = trace.pop('_compression_source', None)
    if source is None:
        return mesh
    try:
        result = _trial(mesh, trace, source, options)
    except (ValueError, FloatingPointError):
        result = None
    if result is None:
        trace['fit']['seam21'] = dict(applied=False)
        return mesh
    return result
