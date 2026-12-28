"""Cut-relative binding for the original b_09 rig.

A real fixed edge separates the rigid scalp from the complete free length.
Source faces are only discarded for an explicit same-plane trim.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry import R, height, smooth, require
from physics24 import ROOT


def _palette(q, amp, tip, center):
    """Continuous interpolation on the five native b_09 lock chains.

    Each cell between two adjacent chains is split along its diagonal.
    Three chain weights plus a reserved rigid slot suffice everywhere.
    """
    angle = np.arctan2(q[:, 0]-center[0], q[:, 2]-center[2])
    knots = np.pi*np.array([-1., -.72, -.27, .27, .72, 1.])
    base = np.array([14, 5, 11, 2, 8, 14])
    k = np.clip(np.searchsorted(knots, angle)-1, 0, len(base)-2)
    s = smooth((angle-knots[k])/(knots[k+1]-knots[k]))
    a, b = base[k], base[k+1]
    diag = 1.-s-tip
    bones = np.column_stack((np.full(len(q), ROOT), a-1, b, np.where(diag >= 0, a, b-1)))
    w = np.column_stack((1.-amp, amp*np.minimum(1.-s, tip),
                         amp*np.minimum(s, 1.-tip), amp*abs(diag)))
    order = np.argsort(-w, axis=1, kind='stable')
    w = np.take_along_axis(w, order, axis=1)
    bones = np.take_along_axis(bones, order, axis=1)
    bones[amp == 0] = [ROOT, 0, 0, 0]
    assert w.min() >= 0 and np.allclose(w.sum(1), 1.) and np.isfinite(w).all()
    return w, bones


def _clip(a, t, fixed, signed):
    """Clip the selected hair by the head's per-vertex signed cut function.

    The intersection on each original edge is computed once. UV seams keep
    their separate copies. Vertices exactly on the line need no new copies.
    """
    # Count the guaranteed survivors up front to bound work on large inputs.
    # The actual accepted limit also includes the new cut-edge vertices.
    message = '截断后的发束超过 18 万顶点，请调整裁线或先对发束减面。'
    kept = np.count_nonzero(signed > 0)
    require(kept < 180000, message)
    above = signed[t] >= 0.
    whole = t[above.all(1)]
    cross = t[above.any(1) & ~above.all(1)]
    additions, triangles, contacts, edge_ids = [], [], [], {}
    on_cut = np.zeros(len(a), bool)
    for face in cross:
        polygon = []
        for i, j in zip(face, np.roll(face, -1)):
            if signed[i] >= 0.:
                polygon.append(i)
                if signed[i] == 0.:
                    on_cut[i] = True
            if signed[i]*signed[j] < 0.:
                key = (min(i,j),max(i,j))
                if key not in edge_ids:
                    require(kept + len(additions) + 1 < 180000, message)
                    edge_ids[key] = len(a) + len(additions)
                    t0 = signed[i]/(signed[i]-signed[j])
                    point = a[i] + (a[j]-a[i])*t0
                    length = np.linalg.norm(point[3:6])
                    if length < 1.e-12:
                        point[3:6] = a[i if t0 < .5 else j, 3:6]
                    else:
                        point[3:6] /= length
                    additions.append(point)
                    contacts.append(fixed[i] and fixed[j])
                polygon.append(edge_ids[key])
        for k in range(1,len(polygon)-1):
            triangles.append((polygon[0], polygon[k], polygon[k+1]))
    if additions:
        a = np.vstack((a, additions))
        fixed = np.r_[fixed, np.asarray(contacts, bool)]
        on_cut = np.r_[on_cut, np.ones(len(additions), bool)]
        signed = np.r_[signed, np.zeros(len(additions))]
    result = np.vstack((whole, np.asarray(triangles,dtype=t.dtype).reshape(-1,3)))
    require(len(result), '发束全部位于裁线以下，请降低裁线或保留完整发尾。')
    ids, local = np.unique(result, return_inverse=True)
    require(len(ids) < 180000, message)
    return a[ids], local.reshape(-1,3), fixed[ids], signed[ids], on_cut[ids]


def _divide(a, t, signed):
    """Keep both sides of the cut. Split only edges of opposite strict sign.

    Original vertices retain their indices. A crossing on a UV seam needs
    two UV samples but both must produce the same position and zero motion.
    """
    side = np.sign(signed[t])
    cross = (side.min(1) < 0) & (side.max(1) > 0)
    if not cross.any():
        return a, t, signed, False
    faces = t[cross]
    pair = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    pair = pair[(signed[pair[:, 0]] * signed[pair[:, 1]]) < 0]
    edges = np.unique(np.sort(pair, axis=1), axis=0)
    if len(a) + len(edges) >= 180000:
        # Unity uses UInt32 indices, but keep the workbench's vertex guard.
        # A large mesh can still animate below the cut, by vertex interpolation.
        return a, t, signed, True
    i, j = edges.T
    fraction = signed[i] / (signed[i] - signed[j])
    samples = a[i] + (a[j] - a[i]) * fraction[:, None]
    size = np.linalg.norm(samples[:, 3:6], axis=1)
    bad = size < 1.e-12
    samples[~bad, 3:6] /= size[~bad, None]
    samples[bad, 3:6] = a[i[bad], 3:6]
    new = {tuple(pair): k for k, pair in enumerate(edges, len(a))}
    pieces = []
    for face in faces.tolist():
        upper, lower = [], []
        for i, j in zip(face, face[1:] + face[:1]):
            if signed[i] >= 0:
                upper.append(i)
            if signed[i] <= 0:
                lower.append(i)
            if signed[i] * signed[j] < 0:
                v = new[min(i, j), max(i, j)]
                upper.append(v)
                lower.append(v)
        for polygon in (upper, lower):
            pieces.append(polygon[:3])
            if len(polygon) == 4:
                pieces.append([polygon[0], polygon[2], polygon[3]])
    return (np.vstack((a, samples)), np.vstack((t[~cross], np.asarray(pieces, t.dtype))),
            np.r_[signed, np.zeros(len(samples))], False)


def bind_capture(a, t, fixed, o, stats):
    signed = a[:, 1] - height(a, o)
    radius = np.median(np.linalg.norm((R - R.mean(0))[:, [0, 2]], axis=1))
    # Treat a machine-precision hit as the edge itself, never as a sliver.
    signed[np.abs(signed) <= radius * 1.e-10] = 0.
    trimmed = bool(o.get('trimHair', False))
    source = dict(originalVertices=len(a), originalFaces=len(t),
                  originalBelow=int((signed < 0).sum()), trimHair=trimmed)
    fallback = False
    if trimmed:
        a, t, fixed, signed, _ = _clip(a, t, fixed, signed)
    else:
        a, t, signed, fallback = _divide(a, t, signed)
        if fallback:
            stats['warnings'].append('发束接近顶点上限，跨线面片使用逐顶点过渡。')

    # Shared contacts on discarded skin *below* the section are not roots.
    # Painted loose locks also follow their neighbours, without a component
    # size, global length percentile, or a second test against discarded skin.
    depth = np.maximum(-signed, 0.)
    hold, strength = float(o.get('rootHold', .5)), float(o.get('strength', 1.))
    ramp = depth / (radius * (.32 + .82 * hold))
    amp = np.clip(strength * smooth(ramp), 0., 1.)
    # Proximal and distal slots are the same ones as D2.4. The back chains
    # have a longer first segment than the two side/front chains.
    q = a[:, :3]
    center = R.mean(0)
    front = smooth((q[:, 2] - center[2] + .85 * radius) / (1.25 * radius))
    tip = smooth((depth / radius - .40) / (2.75 - 1.25 * front))
    w, bones = _palette(q, amp, tip, center)
    upper = signed >= 0.
    assert not amp[upper].any()
    if not fallback:
        assert not ((signed[t].min(1) < 0) & (signed[t].max(1) > 0)).any()
    _, ix = np.unique(np.rint(q / (radius * 2.e-6)), axis=0, return_inverse=True)
    tri = ix.ravel()[t]
    graph = coo_matrix((np.ones(tri.size, np.int32),
                        (tri.ravel(), np.roll(tri, -1, axis=1).ravel())),
                       shape=(int(tri.max()) + 1,) * 2).tocsr()
    count = connected_components(graph, directed=False, return_labels=False)
    active = int(np.count_nonzero(amp))
    stats.update(components=int(count), vertices=len(a), dynamic=int((amp > .05).sum()),
                 fixed=len(a) - active, length95=float(np.quantile(depth, .95)),
                 fringe=dict(source, upper=int(upper.sum()), below=int((~upper).sum()),
                             pinned=len(a) - active, shared=int(fixed.sum()),
                             faces=len(t), cutPoints=int((signed == 0).sum()),
                             interpolated=fallback, active=active, components=int(count),
                             peak=float(amp.max()), shift=0.))
    if not trimmed and strength > 0 and not active:
        stats['warnings'].append('裁线下方没有发束，全部头发随头部固定。')
    return a, t, w, bones
