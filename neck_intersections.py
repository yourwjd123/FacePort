from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BODY = Path(__file__).resolve().parent / 'assets' / 'neck.npz'
PARTS = ('source', 'bridge', 'body')


def edge_hits(a, b):
    """Möller–Trumbore，分别测试 a 的三条开边与 b 的开三角形。"""
    d = np.roll(a, -1, axis=1) - a
    p = a - b[:, :1]
    e = b[:, 1:2] - b[:, :1]
    f = b[:, 2:3] - b[:, :1]
    w = np.cross(d, f)
    q = np.cross(p, e)
    det = (e * w).sum(2)
    inv = np.divide(1., det, where=np.abs(det) > 1e-16, out=np.zeros_like(det))
    u = (p * w).sum(2) * inv
    v = (d * q).sum(2) * inv
    t = (f * q).sum(2) * inv
    eps = 1e-7
    inside = ((u > eps) & (v > eps) & (u + v < 1 - eps)
              & (t > eps) & (t < 1 - eps))
    x, y = np.nonzero(inside)
    return x, a[x, y] + d[x, y] * t[x, y, None]


def contacts(tri, active, body_start):
    """按三角形包围球大小分组筛选，之后剔除包围盒不交和共边对。"""
    low, high = tri.min(1), tri.max(1)
    center = tri.mean(1)
    radius = np.linalg.norm(tri - center[:, None], axis=2).max(1)
    bins = np.frexp(radius)[1]
    candidates = np.flatnonzero(active)
    for exponent in np.unique(bins):
        other = np.flatnonzero(bins == exponent)
        tree = cKDTree(center[other])
        limit = radius[other].max() + 1e-10
        for start in range(0, len(candidates), 1024):
            block = candidates[start:start + 1024]
            near = tree.query_ball_point(center[block], radius[block] + limit,
                                         return_sorted=False)
            i = np.repeat(block, [len(a) for a in near])
            if not len(i):
                continue
            j = other[np.concatenate(near).astype(np.intp)]
            keep = ((~active[j] | (i < j)) & ((i < body_start) | (j < body_start))
                    & (high[i] > low[j] + 1e-10).all(1)
                    & (high[j] > low[i] + 1e-10).all(1))
            i, j = i[keep], j[keep]
            if not len(i):
                continue
            a, b = tri[i], tri[j]
            shared = np.sum((a[:, :, None] - b[:, None, :]) ** 2, axis=3) < 1e-14
            keep = shared.sum((1, 2)) < 2
            i, j, a, b = i[keep], j[keep], a[keep], b[keep]
            for left, right in ((a, b), (b, a)):
                rows, xyz = edge_hits(left, right)
                for row, point in zip(rows, xyz):
                    yield int(i[row]), int(j[row]), point


def inspect(mesh, body=BODY, full=False):
    mesh, body = Path(mesh), Path(body)
    with np.load(mesh) as m:
        p, f, group = m['p'].astype(float)[:, :3], m['t'], m['group'].ravel()
    if (len(group) != len(f) or not np.isin(group, [0, 1]).all()
            or f.min() < 0 or f.max() >= len(p)):
        raise ValueError('Invalid head triangle indices or group')
    head = p[f]
    with np.load(body) as m:
        neck = m['p'].astype(float)[m['t'], :3]
    # 身体保留原编号，确保返回的面号可直接在 neck.npz 中复核。
    body_id = np.flatnonzero((neck.max(1) >= head.min((0, 1))).all(1)
                             & (neck.min(1) <= head.max((0, 1))).all(1))
    tri = np.concatenate([head, neck[body_id]])
    face_id = np.r_[np.arange(len(f)), body_id]
    part = np.r_[group.astype(int), np.full(len(body_id), 2, dtype=int)]
    mapping = mesh.with_name('vertex_map.npz')
    if not full and mapping.is_file():
        with np.load(mapping) as m:
            region = m['region'].ravel()
        if len(region) != len(p):
            raise ValueError('vertex_map.npz does not match A.npz. Use --all for a full scan.')
        region_mask = np.isin(region[f], [1, 2, 3]).any(1)
        scope = 'mapped_neck'
    else:
        region_mask = np.ones(len(f), dtype=bool)
        scope = 'full_head' if full else 'full_head_without_vertex_map'
    active = part != 0
    active[:len(f)] |= region_mask
    found = {}
    for i, j, x in contacts(tri, active, len(f)):
        if (part[i], i) > (part[j], j):
            i, j = j, i
        found.setdefault((i, j), []).append(x)
    counts = {a + '_' + b: 0 for k, a in enumerate(PARTS[:2]) for b in PARTS[k:]}
    pairs = []
    for (i, j), points in sorted(found.items()):
        kind = PARTS[part[i]] + '_' + PARTS[part[j]]
        counts[kind] += 1
        pairs.append(dict(kind=kind, faces=[int(face_id[i]), int(face_id[j])],
                          xyz=np.mean(points, axis=0).tolist(),
                          hits=np.asarray(points).tolist()))
    return dict(mesh=str(mesh), body=str(body), scope=scope, counts=counts,
                total=len(pairs), pairs=pairs)
