"""M4.0 HS2, semantic surface correspondence and limited bone transfer.

The only numbered entities here are roles in the verified game skeleton.
No target vertex ids or head-specific measurements are retained. The inverse
warp is used exclusively for sampling the donor, never to reshape the GLB.
"""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

class MappingUnavailable(ValueError):
    """Insufficient visible features for a calibrated transfer."""


ROOT = 30
EYE = ((2, 0, 40, 1), (5, 9, 10, 11))
NOSE = (34, 35, 36, 37, 41, 42)
MOUTH = (18, 29, 31, 32, 33)
BROW = (6, 12, 13, 14)
CHEEK = (16, 17, 19, 25)
# The neck and original seam share these bind matrices and must remain native.
NECK = (23, 24, 26, 38)
RIG = (*NOSE, *MOUTH, *BROW, *CHEEK, 27, *EYE[0], *EYE[1])


def _fade(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def _reference():
    with np.load(Path(__file__).resolve().parent/'assets'/'reference.npz', allow_pickle=False) as a:
        return {k: a[k] for k in ('p', 'n', 't', 'wt', 'bone')}


def _donor(ref):
    p = np.asarray(ref['p'], float)
    skin = np.zeros((len(p), 43), float)
    np.add.at(skin, (np.arange(len(p))[:, None], ref['bone']), ref['wt'])
    assert np.allclose(skin.sum(1), 1., atol=.001)

    def locus(j):
        # Locate a semantic feature from its area of maximal native influence.
        u = skin[:, j]
        weights = np.maximum(u/u.max()-.77, 0.)**2
        return np.average(p, axis=0, weights=weights)

    guide = [locus(j) for j in (*EYE[0], *EYE[1], 33)]
    upper, lower = locus(18), locus(31)
    inside = locus(29)
    guide.extend([.7*inside+.3*(upper+lower)*.5, locus(32)])
    guide = np.asarray(guide)
    # The aperture, not the outer socket, is the relevant correspondence.
    for k in (0, 4):
        guide[k:k+4, :2] = guide[k:k+4, :2]*.94 + guide[k:k+4, :2].mean(0)*.06
    guide[9, 2] = (upper[2]+lower[2])*.5
    tip = p[p[:, 2].argmax()]
    return p, skin, guide, tip, locus(27)


def _warp(q, marks, anchors, tip, chin):
    """Robust inverse TPS. Estimate depth at the visible skin, separately from XY."""
    eyes = marks[:8].reshape(2, 4, 2).mean(1)
    native = anchors[:8].reshape(2, 4, 3).mean(1)
    span = eyes[1, 0]-eyes[0, 0]
    length = marks[9, 1]-eyes[:, 1].mean()
    if span <= .13 or length <= .11:
        raise MappingUnavailable('眼口距离不足，无法对齐面部控制。')
    scale = np.array([(native[1, 0]-native[0, 0])/span,
                      (native[:, 1].mean()-anchors[9, 1])/length])
    scale = np.clip(scale, 1.15, 2.)
    mid = eyes.mean(0)*.55 + marks[9]*.45
    near = (abs(q[:, 0]-mid[0]) < span*.3) & (q[:, 1] > eyes[:, 1].mean()+.13*length) & (q[:, 1] < marks[9, 1]-.10*length)
    if np.count_nonzero(near) < 4:
        raise MappingUnavailable('鼻部表面不足，无法建立可靠控制。')
    peak = np.max(q[near, 2])
    cap = near & (q[:, 2] > peak-.012)
    nose = np.median(q[cap], axis=0)
    nasal = np.where(near & (abs(q[:, 0]-nose[0]) < .035), q[:, 2], -np.inf)
    if np.isfinite(nasal).any():
        nose[2] = np.max(nasal)

    # Anchor chin on the front of the lower jaw, staying off the neck tube.
    central = (abs(q[:, 0]-marks[9, 0]) < span*.21) & (q[:, 2] > nose[2]-.28) & (q[:, 1] > marks[9, 1])
    jaw_y = marks[9, 1]+(anchors[9, 1]-chin[1])/scale[1]
    if central.sum() > 12:
        end = np.quantile(q[central, 1], .988)
        jaw_y = np.clip(.82*end+.18*marks[9, 1], jaw_y-.09, jaw_y+.09)
    base = np.vstack([marks, nose[:2], [marks[9, 0], jaw_y]])
    desired = np.vstack([anchors, tip, chin])
    # Bound extrapolation outside the lower face and temples.
    box = np.array([[x, y] for y in (-.06, .47, 1.14) for x in (-.13, 1.13)])
    baseline = lambda xy: (xy-nose[:2])*(scale*[1., -1.])+tip[:2]
    src = np.vstack([base, box])
    dst = np.vstack([desired[:, :2]-baseline(base), np.zeros((len(box), 2))])
    fit = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=.002)
    warped = np.empty_like(q)
    warped[:, :2] = baseline(q[:, :2])+fit(q[:, :2])
    warped[:, 2] = tip[2]+(q[:, 2]-nose[2])*scale.mean()

    # Account for variations in skull proportions and profile. Relative depth
    # remains observable, so fringe and posterior sheets do not snap to skin.
    skin = np.flatnonzero((q[:, 2] > nose[2]-.36) & (q[:, 2] < nose[2]+.035))
    if len(skin) > 12:
        tree = cKDTree(q[skin, :2])
        correction = np.zeros(len(base))
        for i, (xy, v) in enumerate(zip(base, desired)):
            idx = skin[tree.query_ball_point(xy, .031)]
            if len(idx) >= 3:
                correction[i] = v[2]-np.quantile(warped[idx, 2], .72)
        correction[-2] = 0.
        depth = RBFInterpolator(src, np.r_[np.clip(correction, -.16, .16), np.zeros(len(box))],
                                kernel='thin_plate_spline', smoothing=.022)
        warped[:, 2] += np.clip(depth(q[:, :2]), -.13, .13)
    return warped


def _closest(query, a, b, c):
    """Closest point on each candidate triangle, including obtuse boundaries."""
    u, v, d = b-a, c-a, query-a
    uu, uv, vv = _dot(u, u), _dot(u, v), _dot(v, v)
    du, dv = _dot(d, u), _dot(d, v)
    det = np.maximum(uu*vv - uv*uv, 1.e-20)
    x = (du*vv-dv*uv)/det
    y = (dv*uu-du*uv)/det
    bary = np.stack([1.-x-y, x, y], axis=-1)
    e = query-(a+x[..., None]*u+y[..., None]*v)
    err = np.where((bary >= 0.).all(axis=-1), _dot(e, e), np.inf)
    for i, (start, end) in enumerate(((a, b), (b, c), (c, a))):
        edge = end-start
        t = np.clip(_dot(query-start, edge)/np.maximum(_dot(edge, edge), 1.e-20), 0., 1.)
        e = query-start-t[..., None]*edge
        dist = _dot(e, e)
        use = dist < err
        err[use] = dist[use]
        bary[use] = 0.
        bary[..., i][use] = 1.-t[use]
        bary[..., (i+1)%3][use] = t[use]
    return err, bary


def _project(x, native, tri, normals, skin, guide, src_normal):
    """Closest compatible front-sheet triangle, queried in bounded batches."""
    center = native[tri].mean(1)
    keep = ((center[:, 2] > .14) & (center[:, 1] < 1.3)
            & (skin[tri, 28].mean(1) < .24))
    tri, center = tri[keep], center[keep]
    tree = cKDTree(center)
    unit = _unit(normals[tri].mean(1))
    scale = guide[10, 0]-guide[8, 0]
    # Preserve opposing sheets even where the neutral lips are coincident.
    lip_y = np.interp(center[:, 0], guide[8:, 0], guide[8:, 1])
    upper = skin[tri, 18].mean(1)
    lower = skin[tri, 31].mean(1)
    lid = skin[tri][:, :, [0, 9]].sum(2).mean(1)-skin[tri][:, :, [1, 11]].sum(2).mean(1)
    out = np.empty((len(x), 3), int)
    bary = np.empty((len(x), 3), float)
    distance = np.empty(len(x))
    for start in range(0, len(x), 4096):
        sl = slice(start, start+4096)
        pt = x[sl]
        ids = tree.query(pt, k=12)[1]
        tr = tri[ids]
        dist, bw = _closest(pt[:, None, :], *native[tr].transpose(2, 0, 1, 3))
        score = dist + (.028*(1.-np.clip(_dot(unit[ids], src_normal[sl, None, :]), 0., 1.)))**2
        fy = pt[:, 1, None]-lip_y[ids]
        crossed = (np.where(fy > 0., lower[ids]-upper[ids], upper[ids]-lower[ids]) > .05)
        score += .006*(crossed & (abs(fy) > .003) & (abs(pt[:, 0, None]) < .58*scale))
        axis = np.interp(pt[:, 0], guide[[0, 2, 4, 6], 0], guide[[0, 2, 4, 6], 1])
        dy = pt[:, 1, None]-axis[:, None]
        score += .008*((dy*lid[ids] < 0) & (abs(lid[ids]) > .08) & (abs(dy) > .005))
        best = np.arange(len(ids)), score.argmin(1)
        out[sl] = tr[best]
        bary[sl] = bw[best]
        distance[sl] = np.sqrt(dist[best])
    return out, bary, distance

def _graph(p, t, w):
    # UV copies of one geometric vertex form a single unknown. D5 splits
    # coincident lip borders for expression, but they share the neutral fit.
    _, roots, node = np.unique(np.round(p/w, 7), axis=0, return_index=True, return_inverse=True)
    node = node.ravel()
    rows = node[t]
    a = rows.ravel()
    b = rows[:, [1, 2, 0]].ravel()
    g = p[roots]/w
    lengths = np.linalg.norm(g[a]-g[b], axis=1)
    val = 1/np.maximum(lengths, .004)
    A = coo_matrix((val, (a, b)), shape=(len(g), len(g))).tocsr()
    A = A+A.T
    scale = np.maximum(np.asarray(A.sum(1)).ravel(), 1.e-7)
    A = A.multiply(1./scale[:, None]).tocsr()
    _, label = connected_components(A, directed=False)
    s = p[t]
    n = np.cross(s[:, 1]-s[:, 0], s[:, 2]-s[:, 0])
    norms = np.zeros_like(g)
    for j in range(3):
        np.add.at(norms, rows[:, j], n)
    return node, roots, A, label, _unit(norms)


def _four(W):
    # Suppress tiny inferred tails where support changes. Keep the root bone
    # to preserve the identity transform in uncertain parts of the surface.
    W[:, ROOT] = 0.
    allowed = np.argpartition(-W, 3, axis=1)[:, :4]
    values = np.take_along_axis(W, allowed, axis=1)
    order = (-values).argsort(axis=1)
    bones = np.take_along_axis(allowed, order, axis=1)
    values = np.take_along_axis(values, order, axis=1)
    active = np.maximum(values[:, :3]-values[:, 3:4], 0.)
    active /= np.maximum(1., active.sum(1, keepdims=True))
    append = np.maximum(0., 1.-active.sum(1))
    values = np.column_stack([active, append])
    bones[:, 3] = ROOT
    bones[values <= 1.e-9] = ROOT
    sort = (-values).argsort(axis=1)
    return np.take_along_axis(bones, sort, 1), np.take_along_axis(values, sort, 1)



def _continuous(W, q, support):
    """Diffuse accepted weights on a local three-dimensional lattice.

    A normalized positive filter followed by cubic B-spline evaluation
    bounds variation at high-density surface folds and added D5 split
    edges. No sample from outside the accepted facial sheet contributes.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    lo = np.array([-.15, -.19, -.68])
    step = .022
    dims = (61, 67, 40)
    X = (q-lo)/step
    margin = np.minimum(X, np.array(dims)-1-X).min(1)
    guard = _fade((margin-1.)/4.)
    vertices = np.flatnonzero((support > 0.) & (guard > 0.))
    result = np.zeros_like(W)
    if not len(vertices):
        return result
    x = X[vertices]
    g = x.astype(int)
    u = x-g
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    ix = np.ravel_multi_index((g[:, None]+corners).transpose(2, 0, 1), dims)
    base = np.where(corners[None, :, :], u[:, None, :], 1.-u[:, None, :]).prod(2)
    voxels = int(np.prod(dims))
    mass = np.bincount(ix.ravel(), weights=base.ravel(), minlength=voxels)
    # Handle strong variations in tessellation density across eyelid seams.
    interpolation = base/np.maximum(1., mass[ix])
    def field(a):
        y = np.bincount(ix.ravel(), weights=(interpolation*a[:, None]).ravel(), minlength=voxels)
        b = gaussian_filter(y.reshape(dims), sigma=1.65, mode='constant')
        return map_coordinates(b, x.T, order=3, mode='constant', prefilter=False)
    exposure = np.maximum(.001, field(np.ones(len(x))))
    for j in RIG:
        result[vertices, j] = field(W[vertices, j])/exposure
    result *= (_fade(support/.70)*guard)[:, None]
    return result


def _slivers(q, tri, frozen, bone, wt):
    """Limit the transverse gradient across obtuse hairline/feature wedges."""
    a, b, c = q[tri].transpose(1, 0, 2)
    lengths = np.stack([_dot(b-c, b-c), _dot(a-c, a-c), _dot(a-b, a-b)], axis=1)
    ratio = np.linalg.norm(np.cross(b-a, c-a), axis=1)/np.maximum(lengths.max(1), 1.e-18)
    test = np.flatnonzero((ratio > 1.e-7) & (ratio < .105))
    if not len(test):
        return
    test = test[np.argsort(ratio[test])]
    top = lengths[test].argmax(1)
    i, j, k = (tri[test, (top+h)%3] for h in (0,1,2))
    _, first = np.unique(i, return_index=True)
    # Never transfer across an edge below the numerical resolution of an
    # adjacent wedge. Let the continuous field carry these seam duplicates.
    close = tri[lengths.min(1) < (64*np.finfo(np.float32).eps)**2].ravel()
    avoid = frozen.copy()
    avoid[close] = True
    first = first[~avoid[i[first]]]
    i, j, k = i[first], j[first], k[first]
    edge = q[k]-q[j]
    along = np.clip(_dot(q[i]-q[j], edge)/np.maximum(_dot(edge, edge), 1.e-18), 0., 1.)
    values = np.zeros((len(i), 43))
    for vertices, weights in ((j, 1.-along), (k, along)):
        np.add.at(values, (np.arange(len(i))[:, None], bone[vertices]), wt[vertices]*weights[:, None])
    safe = (values > 1.e-7).sum(1) <= 4
    rank = (-values).argsort(1)[:, :4]
    new = np.take_along_axis(values, rank, axis=1)
    rank[new == 0.] = ROOT
    bone[i[safe]] = rank[safe]
    wt[i[safe]] = new[safe]


def transfer(p, t, center, w, z, ref=None, *, fixed=None, lips=None, inner=None, rims=None, skip_skin=False):
    """Return native triangle correspondence and a four-bone runtime solution."""
    p, t = np.asarray(p, float), np.asarray(t, int)
    center, w, z = np.asarray(center, float), float(w), np.asarray(z, float)
    assert w > 0 and z.shape == (11, 2) and np.isfinite(z).all()
    ref = _reference() if ref is None else ref
    v, skin, anchors, tip, chin = _donor(ref)
    node, roots, A, comp, normal = _graph(p, t, w)
    xyz = p[roots]
    q = (xyz-center)*[1., -1., 1.]/w+[.5, .5, 0.]
    nx = len(q)
    fixed = np.asarray([] if fixed is None else fixed, dtype=int).ravel()
    lock = np.zeros(nx, bool)
    lock[node[fixed]] = True
    confidence = np.ones(nx)
    if lock.any():
        distance = cKDTree(q[lock]).query(q, distance_upper_bound=.095)[0]
        confidence *= _fade((distance-.002)/.08)
    x = _warp(q, z, anchors, tip, chin)
    # Use only connected skin components with evidence inside the face.
    seed = (abs(x[:, 0]) < .44) & (x[:, 1] > -.16) & (x[:, 1] < .66) & (x[:, 2] > .72)
    hits = np.bincount(comp, weights=seed)
    confidence *= _fade(hits[comp]/max(8., .012*hits.max()))
    confidence *= _fade((x[:, 2]-.28)/.28) * _fade((1.14-x[:, 1])/.24)
    confidence *= _fade((.78-abs(x[:, 0]))/.18)
    confidence *= _fade((x[:, 1]+.45)/.13)
    confidence[lock] = 0.
    support = confidence.copy()
    idx = np.zeros((nx, 3), int)
    bw = np.zeros((nx, 3))
    bw[:, 0] = 1.
    usable = np.flatnonzero(confidence > 0.)
    index, bary, dist = _project(x[usable], v, ref['t'], ref['n'], skin, anchors, normal[usable])
    idx[usable], bw[usable] = index, bary
    confidence[usable] *= _fade((.20-dist)/.125)
    confidence[usable] *= _fade((normal[usable, 2]+.57)/.73)
    if np.sum(confidence > .25) < 24:
        raise MappingUnavailable('面部连续皮肤证据不足，保留原有绑定。')
    if skip_skin:
        return dict(index=idx[node], bary=bw[node], confidence=confidence[node])
    W = np.zeros((nx, 43))
    for j in range(3):
        W[usable] += skin[index[:, j]]*bary[:, j, None]
    # Preserve the lower jaw response using the controllable chin tip and
    # local cheek bones. Never reuse a matrix shared with the native neck.
    W[:, 27] += .46*(W[:, 23]+W[:, 26])*_fade((x[:, 2]-.47)/.25)
    W[:, np.setdiff1d(np.arange(43), RIG)] = 0.
    W *= confidence[:, None]
    # Smooth samples on the actual graph. Do not bridge disconnected hair
    # or average across an eye through a two-dimensional image blur.
    original = W
    for _ in range(3):
        W = .55*original + .45*(A@W)
        W[lock] = 0.
    W = _continuous(W, q, support)
    frozen = lock.copy()
    if lips is not None:
        lips = np.asarray(lips, int)
        # The fitted eyeball and intact skin rim must translate together;
        # the look-at and eyeball rotation joints are intentionally excluded.
        for side, group in enumerate(EYE):
            a, b, c, d = z[side*4:side*4+4]
            cid = np.array([.5*(a[0]+c[0]), .5*(b[1]+d[1])])
            span = np.maximum([.5*(c[0]-a[0]), .5*(d[1]-b[1])], [.035, .015])
            radial = np.linalg.norm((q[:, :2]-cid)/(span+[.02, .018]), axis=1)
            near = _fade((1.75-radial)/.86)
            if rims is not None:
                pts = np.unique(node[np.asarray(rims[side], int)])
                distance = cKDTree(q[pts]).query(q, distance_upper_bound=.105)[0]
                border = _fade((.099-distance)/.080)
                # A detached eyelid strip may be smaller than the primary
                # skin component. Keep its full connected collar together.
                near = np.maximum(near, border)
                local = np.isin(comp, np.unique(comp[pts]))
                support = np.maximum(support, border*local)
                frozen[pts] = True
            influence = np.maximum(W[:, group].sum(1), near*_fade(support/.60))
            if rims is not None:
                influence[pts[~lock[pts]]] = 1.
            # A small native contour component keeps eyelid controls live on
            # the socket. The actual aperture follows the eye parent exactly.
            native_detail = W[:, group]*.20*(1.-near[:, None])
            if rims is not None:
                native_detail[pts] = 0.
            W[:, group] = 0.
            W *= 1.-influence[:, None]
            W[:, 3+side] = influence-native_detail.sum(1)
            W[:, group] = native_detail
        if inner is not None:
            frozen[node[inner]] = True
            frozen[node[lips]] = True
            W[node[inner]] = W[node[lips[:, 0]]][None]
            if rims is not None:
                # D5's three repeated lash-strip rows must stay attached to
                # their parent borders, including the recessed globe-side row.
                cursor = int(np.max(inner))+1
                for rim in rims:
                    border = np.unique(rim)
                    strips = cursor+np.arange(3*len(border)).reshape(3, len(border))
                    cursor += strips.size
                    if cursor > len(p) or not np.allclose(p[strips[0]], p[border], atol=1.e-7):
                        raise ValueError('眼睑内衬与活动边缘不对应，请重新预览。')
                    frozen[node[strips]] = True
                    W[node[strips]] = W[node[border]][None]
    W[lock] = 0.
    assert np.isfinite(W).all() and np.min(W) > -1.e-7
    bones, weights = _four(np.maximum(W, 0.))
    _slivers(q, node[t], frozen, bones, weights)
    return dict(index=idx[node], bary=bw[node], confidence=confidence[node],
                bone=bones[node], wt=weights[node])


def apply(dev, skin, V, F, ref=None):
    """Attach skin weights to the existing vertex buffer; never alter its rest geometry."""
    dev = Path(dev)
    p = V[:, :3]
    with np.load(dev/'native_band.npz', allow_pickle=False) as band:
        saved = np.unique(np.r_[band['target'], band['top'], band['layers'].ravel()])
    with np.load(dev/'vertex_map.npz', allow_pickle=False) as vm:
        fixed = np.union1d(saved, np.flatnonzero(vm['origin'] > 0))
    dynamic = (dev/'d5map.npz').is_file()
    args = {}
    if dynamic:
        info = json.loads((dev/'d5.json').read_text('utf8'))
        center, width = info['center'], info['width']
        with np.load(dev/'d5map.npz', allow_pickle=False) as guide:
            marks = guide['guide']
            args.update(lips=guide['lips'], inner=guide['inner'])
            fixed = np.union1d(fixed, np.r_[guide['protected'], guide['guard']])
        with np.load(dev/'ocular.npz', allow_pickle=False) as eye:
            args.update(rims=[eye['left'], eye['right']])
        source = 'D5'
    else:
        import landmarks
        with np.load(dev/'A.npz', allow_pickle=False) as a:
            mesh = {k: a[k] for k in ('p', 't', 'uv', 'n')}
        image, center, width = landmarks.sample_view(mesh['p'], F, mesh['uv'], mesh['n'], dev)
        marks, notes = landmarks.landmarks(image)
        source = 'auto'
        try:
            landmarks.verify(marks)
        except ValueError:
            notes.append('invalid')
        if notes:
            # No forced alteration of a barely readable static character.
            _p, _, anchors, tip, _ = _donor(_reference() if ref is None else ref)
            marks = (anchors[:, :2]-tip[:2])*[1., -1.]/width+[.5, .573]
            source = 'geometry'
        if (dev/'locks.npz').is_file():
            with np.load(dev/'locks.npz', allow_pickle=False) as locks:
                hair = locks['arr_0']
            if len(hair):
                shared = cKDTree(hair).query(p, distance_upper_bound=width*2.e-6)[0]
                fixed = np.union1d(fixed, np.flatnonzero(np.isfinite(shared)))
    try:
        data = transfer(p, F, center, width, marks, ref, fixed=fixed, **args)
    except MappingUnavailable as e:
        return dict(source='rigid', reason=str(e), affected=0)
    changed = np.flatnonzero((data['bone'] != ROOT).any(1))
    assert not np.intersect1d(changed, fixed).size
    assert not np.isin(data['bone'], NECK).any()
    assert np.allclose(data['wt'].sum(1), 1., atol=1.e-6)
    skin['i'][changed] = data['bone'][changed]
    skin['w'][changed] = data['wt'][changed]
    def count(group):
        return int(((np.isin(data['bone'], group)*data['wt']).sum(1) > .05).sum())
    return dict(source=source, affected=int(len(changed)), fixed=int(len(fixed)),
                nose=count(NOSE), mouth=count(MOUTH), brow=count(BROW),
                eyes=count((3, 4, *EYE[0], *EYE[1])), cheek=count(CHEEK),
                chin=count((27,)), confident=int((data['confidence'] > .5).sum()))
