"""Recover a missing posterior skin arc after the N5 solve, without moving source vertices.

This is an open nape patch under the hair. It does not invent a scalp, change
the GLB's triangle indices, or declare the resulting head to be watertight.
"""
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from geometry import angle, normals, require


def groups(f, band, trace):
    """The posterior patch is upper skin, separate from the native lower sleeve."""
    group = band[f].max(1).astype(int)
    patch = trace.get('rear_patch')
    if patch:
        first = patch['firstFace']
        require(first + patch['faceCount'] == len(f), '后颈补片顺序已变更，请重新预览')
        group[first:] = 0
    return group


def _edge_counts(f):
    e = np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()]
    return np.unique(np.sort(e, axis=1), axis=0, return_counts=True)


def _inside(xy, boundary):
    a, b = boundary.T
    c, d = np.roll(boundary, -1, axis=0).T
    x, y = xy.T
    x, y = x[:, None], y[:, None]
    cross = ((b > y) != (d > y)) & (x < a + (y-b)*(c-a)/np.where(b != d, d-b, 1))
    return np.logical_xor.reduce(cross, axis=1)


def _surface(q, scale, enforce_clearance=False):
    """Triangulate in arc length / inclined height. Reject any lost boundary edge."""
    boundary = q[:, [0, 2]] * [scale, 1]
    expected = np.arange(len(q))
    expected = set(map(tuple, np.sort(np.c_[expected, np.roll(expected, 1)], axis=1)))
    tree = cKDTree(boundary)
    for fraction in (.12, .10, .14):
        step = scale * fraction
        (x0,y0), (x1,y1) = boundary.min(0), boundary.max(0)
        grid = np.mgrid[x0:x1:step, y0+step:y1:step].reshape(2,-1).T
        grid = grid[_inside(grid, boundary) & (tree.query(grid)[0] > .5*step)]
        if enforce_clearance and len(grid):
            # A sparse flank can have a full grid row directly on a long
            # vertical boundary edge. Keep the boundary samples intact.
            # Reject points inside an edge's diametral disk, so they cannot
            # displace that edge from the Delaunay triangulation.
            end = np.roll(boundary, -1, axis=0)
            centers = (boundary + end) * .5
            radii = .5 * np.linalg.norm(boundary - end, axis=1)
            clash = cKDTree(grid).query_ball_point(centers, np.maximum(radii, .45*step) + 1.e-10*scale)
            keep = np.ones(len(grid), dtype=bool)
            for row in clash:
                keep[row] = False
            grid = grid[keep]
        if not len(grid):
            continue
        xy = np.vstack([boundary, grid])
        try:
            triangles = Delaunay(xy).simplices
        except QhullError:
            continue
        triangles = triangles[_inside(xy[triangles].mean(1), boundary)]
        edges, c = _edge_counts(triangles)
        if (set(map(tuple, edges[c == 1])) != expected or (c > 2).any()
                or len(triangles) != len(q) + 2*len(grid) - 2):
            continue
        dist, idx = tree.query(grid, k=6)
        weight = 1/np.maximum(1.e-6*scale, dist)**2
        r = np.sum(q[idx,1]*weight, axis=1)/weight.sum(1)
        return np.vstack([q, np.c_[grid[:,0]/scale, r, grid[:,1]]]), triangles
    raise ValueError('后颈边界折返，无法完整拼接。请在背面微调左右裁线，避开发梢或衣领。')


def _covered(points, locks, scale, opacity=None):
    """Check actual neutral hair triangles outside each exposed top edge."""
    xyz, tri = locks[:2]
    y = xyz[tri,1]
    lo, hi = y.min(1), y.max(1)
    for point, theta in zip(points, angle(points)):
        chosen = (lo <= point[1]) & (hi >= point[1])
        if not chosen.any():
            return False
        a,b,c = xyz[tri[chosen]].transpose(1,0,2)
        ray = np.array([np.sin(theta),0,np.cos(theta)])
        e, f, delta = b-a, c-a, point-a
        w = np.cross(ray, f)
        z = np.cross(delta, e)
        det = (e*w).sum(1)
        inv = np.divide(1.,det,where=np.abs(det)>scale**2*1.e-12,out=np.zeros_like(det))
        u = (delta*w).sum(1)*inv
        v = (ray*z).sum(1)*inv
        distance = (f*z).sum(1)*inv
        hits=(u>=0) & (v>=0) & (u+v<=1) & (distance>0)
        if not hits.any():return False
        # A ray intersecting empty space inside a hair card does not hide
        # the nape. Require at least one sufficiently opaque surface.
        if opacity is not None:
            from importer import sample
            a,b,c=locks[2][tri[chosen][hits]].transpose(1,0,2)
            uv=a+u[hits,None]*(b-a)+v[hits,None]*(c-a)
            if not np.any(sample(opacity,uv)>=128):return False
    return True


def complete(p, f, r, band, U, locks, o, trace):
    """Call just after sleeve.sleeve and before atlas placement. No in-place array edits."""
    trace.pop('rear_patch', None)
    if o.get('capture')=='force':
        from capture import backing
        from neck20 import solve
        initial=backing(p,f,r,band,U,trace)
        from nape23 import finish
        return finish(solve(initial,locks,o,trace),locks,trace)
    if o['kind'] == 'bald' or locks is None:
        return p, f, r, band, U
    if trace.get('nape',{}).get('state')=='rebuilt':
        from posterior import rebuild
        return rebuild(p,f,r,band,U,locks,o,trace)
    start = int(np.flatnonzero(band)[0])
    points = p[:start,:3]
    # Coincident UV charts are joined only for this boundary walk.
    _, first, ids = np.unique(points.round(6), axis=0, return_index=True, return_inverse=True)
    ids = ids.ravel()
    skin = f[(f < start).all(1)]
    edges, count = _edge_counts(ids[skin])
    boundary = edges[count == 1]
    keys = set(map(tuple, boundary))
    dist, match = cKDTree(points[first]).query(U)
    match[dist > 1.e-5] = -1
    missing = np.array([tuple(sorted((i,j))) not in keys for i,j in zip(match,np.roll(match,-1))])
    if not missing.any():
        return p, f, r, band, U
    begins = np.flatnonzero(missing & ~np.roll(missing, 1))
    require(len(begins) == 1, '颈圈有多个缺口，请调整裁线，使左右侧颈各有一条连续边界。')
    gap = (begins[0] + np.arange(missing.sum()+1)) % len(U)
    anchor = match[gap]
    require(anchor[0] >= 0 and anchor[-1] >= 0 and (anchor[1:-1] < 0).all(),
            '裁线穿过多层皮肤或饰物，请调整颈部裁线并检查头发分组。')
    angles = angle(U[gap])
    require((np.diff(angles) > 0).all() and angles[-1]-angles[0] < np.pi
            and np.cos(angles).max() < 0 and angles[0] < np.pi < angles[-1],
            '缺口超出后颈遮挡区，请将头模对正或把裁线移动到有效颈部皮肤上。')
    rim = p[r,:3]
    scale = np.median(np.hypot(rim[:,0],rim[:,2]+.045))
    plane = np.linalg.lstsq(np.c_[rim[:,0],rim[:,2],np.ones(len(rim))],rim[:,1],rcond=None)[0]
    def frame(a):
        x,y,z = a[:,:3].T
        return np.c_[angle(a), np.hypot(x,z+.045), y-plane[0]*x-plane[1]*z-plane[2]]
    seam = set(match[match >= 0])
    adj = {}
    for i,j in boundary:
        if i in seam and j in seam:
            continue
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    chart = frame(points[first])
    def flank(a):
        chain = [a]
        while len(chain) < 512:
            onward = [j for j in adj.get(chain[-1],[]) if j not in chain]
            if len(onward) != 1 or onward[0] in seam:
                break
            j = onward[0]
            theta, radius, h = chart[j]
            if (abs(theta-np.pi) > np.pi*.5 or not .58*scale < radius < 1.45*scale
                    or not 0 < h-chart[a,2] < .9*scale):
                break
            chain.append(j)
            if h-chart[a,2] >= .5*scale:
                break
        require(len(chain) >= 3 and chart[chain[-1],2]-chart[a,2] > .28*scale,
                '侧颈可用皮肤太短或有分叉，请在背面下移两侧裁切点，避开耳朵和发束。')
        return first[chain]
    left, right = flank(anchor[0]), flank(anchor[-1])
    d,e = frame(p[[left[-1],right[-1]]])
    require(0 < e[0]-d[0] < np.pi, '后颈两侧皮肤走向异常，请检查模型正面与裁线。')
    t = np.linspace(0.,1.,2+int((e[0]-d[0])/.135))[1:-1,None]
    top = d+(e-d)*t
    # The new top stays behind the head and ends under the hair. It is never
    # welded to a dynamic strand. Both sides follow actual open skin edges.
    a = np.r_[start+gap, right[1:]]
    b = left[:0:-1]
    outline = np.vstack([frame(p[a]),top[::-1],frame(p[b])])
    q, tri = _surface(outline, scale)
    theta, rho, height = q.T
    x = rho*np.sin(theta)
    z = rho*np.cos(theta)-.045
    v = np.c_[x,height+plane[0]*x+plane[1]*z+plane[2],z]
    tied = np.r_[a,b]
    copies = np.r_[np.arange(len(a)),len(outline)-len(b)+np.arange(len(b))]
    v[copies] = p[tied,:3]
    edge = v[len(a)-1:len(a)+len(top)+1]
    probes = np.vstack([edge[1:-1],(edge[1:]+edge[:-1])*.5])
    require(_covered(probes,locks,scale,trace.get('hair_alpha')),
            '后颈缺少皮肤且发束未盖住补片上端。请调整背面裁切高度，或使用带完整后颈的源模型。')
    n = normals(v,tri)
    n[copies] = p[tied,3:6]
    ab, ac = v[tri[:,1]]-v[tri[:,0]], v[tri[:,2]]-v[tri[:,0]]
    require((np.linalg.norm(n,axis=1) > .8).all()
            and ((np.cross(ab,ac)*n[tri].mean(1)).sum(1)>0).all(),
            '发下颈部补片出现反折，请微调两侧裁线并检查源模型边界。')
    # Continue the reserved neck UV chart outward. Keep its seam texel samples.
    uv0 = p[start+gap,6:8]
    chart_uv = p[start:start+len(U),6:8]
    center = np.linalg.lstsq(np.c_[2*chart_uv,np.ones(len(chart_uv))],(chart_uv**2).sum(1),rcond=None)[0][:2]
    radius = np.median(np.linalg.norm(uv0-center,axis=1))
    require(radius>0 and center[1]-radius>p[:start,7].max(), '后颈贴图空间不足，请调整裁切高度。')
    t = np.clip((height-np.median(height[:len(gap)]))/scale,0,.8)
    uv = center+np.c_[np.sin(theta),np.cos(theta)]*(radius*(1+.28*t[:,None]))
    uv[:len(gap)] = uv0
    require(uv[:,1].min()>p[:start,7].max() and (uv>=0).all() and (uv<=1).all(),
            '后颈补片与源贴图重叠，请重新导入并调整裁线。')
    require(len(p)+len(v)<200000 and np.isfinite(v).all(), '头部顶点过多或后颈求解失败，请降低源网格密度。')
    trace['rear_patch'] = dict(firstFace=len(f),faceCount=len(tri),firstVertex=len(p),
                               vertexCount=len(v),missingEdges=len(gap)-1,
                               copyOf=tied.tolist(),copies=(len(p)+copies).tolist(),
                               topOpenEdges=len(top)+1, coveredNeutralSamples=len(probes),
                               method='posterior_skin_boundary_v1')
    return (np.vstack([p,np.c_[v,n,uv]]), np.vstack([f,tri+len(p)]), r,
            np.r_[band,np.ones(len(v))], U)
