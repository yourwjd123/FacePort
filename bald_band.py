"""Condition the generated rows of a complete neck against both neighbours.

Positions and normals on the source, on the physical body lip and at their UV
copies stay fixed. The stencil includes the actual descending body triangles,
so a crease can be detected even when the two copies have identical normals.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from geometry import B, BF, BN, R, unit


def _outside():
    # Exclude the inward hidden skirt. Fit the chart to the native rim.
    plane = np.linalg.lstsq(np.c_[R[:, 0], R[:, 2], np.ones(len(R))],
                            R[:, 1], rcond=None)[0]
    dist, order = cKDTree(R).query(B)
    edge = dist < 1.e-5
    height = B[:, 1] - B[:, [0, 2]] @ plane[:2] - plane[2]
    faces = BF[(edge[BF].sum(1) == 2) & (height[BF].mean(1) < 0)]
    return faces, edge, order


def _stencil(p, tri, free, size):
    # A, B share an edge, C, D are the opposing vertices on its two sides.
    rows = np.concatenate([np.roll(tri, k, axis=1) for k in range(3)])
    rows[:, :2].sort(1)
    key = rows[:, 0].astype(np.int64)*len(p) + rows[:, 1]
    order = key.argsort()
    counts = np.diff(np.r_[0, np.flatnonzero(np.diff(key[order]))+1, len(key)])
    idx = np.cumsum(counts)[counts == 2]-1
    both = np.c_[rows[order[idx-1]], rows[order[idx], 2]]
    moving = np.zeros(len(p), bool)
    moving[free] = True
    both = both[moving[both].any(1)]
    body = (both >= size).any(1)
    internal = moving[both[:, :2]].any(1)
    return both, (body, internal, ~(body | internal))


def _field(p, indices, scale):
    """Piecewise linear derivative jump across each edge, in radius units."""
    a, b, c, d = p[indices].transpose(1, 0, 2)
    length = np.linalg.norm(b-a, axis=1)
    axis = unit(b-a)

    def foot(q):
        t = ((q-a)*axis).sum(1)
        h = np.linalg.norm((q-a)-axis*t[:, None], axis=1)
        # Do not let tiny triangles next to an oblique cut dominate the solve.
        return t/np.maximum(length, 1.e-8*scale), np.maximum(.0001*scale, h)

    x, h = foot(c)
    y, k = foot(d)
    coeff = np.c_[(x-1)/h+(y-1)/k, -x/h-y/k, 1/h, 1/k]*scale
    rows = np.arange(len(indices)).repeat(4)
    matrix = coo_matrix((coeff.ravel(), (rows, indices.ravel())),
                        shape=(len(indices), len(p))).tocsr()
    return matrix, length


def _fit(field, matrix, weight, free, stiffness, bound):
    operator = diags(weight) @ matrix
    active = operator[:, free]
    hold = diags(np.full(len(free), float(stiffness)**2))
    change = spsolve((active.T@active + hold).tocsc(), -active.T@(operator@field))
    length = np.linalg.norm(change, axis=1)
    result = field.copy()
    result[free] += change*np.minimum(1., bound/np.maximum(length, 1.e-12))[:, None]
    return result


def _angles(p, pair):
    a, b, c, d = p[pair].transpose(1, 0, 2)
    n1, n2 = unit(np.cross(b-a, c-a)), unit(np.cross(d-a, b-a))
    return np.arccos(np.clip((n1*n2).sum(1), -1., 1.))


def condition(out, faces, welded, top, layers, rim, start, scale):
    """Only the generated upper copy of the native band and its three rows
    can move. Their exact seam duplicates receive identical corrections.
    """
    first, ids = welded
    free = np.unique(ids[np.r_[top, np.ravel(layers)]])
    source = np.r_[ids[:start], ids[rim]]
    if np.intersect1d(source, free).size:
        return dict(applied=False)
    lip = ids[rim]
    body, edge, order = _outside()
    size = len(first)
    link = np.where(edge, lip[order], size+np.arange(len(B)))
    local = ids[faces]
    band = np.zeros(size, bool)
    band[ids[start:]] = True
    local = local[band[local].any(1)]
    p = np.vstack([out[first, :3], B])
    n = np.vstack([out[first, 3:6], BN])
    pairs, groups = _stencil(p, np.vstack([local, link[body]]), free, size)
    lower, inner, upper = groups
    if lower.sum() != len(R) or not inner.any() or not upper.any():
        return dict(applied=False)
    matrix, length = _field(p, pairs, scale)
    # A length-weighted fit favours the two external boundaries over the
    # several layers of internal edges. Physical displacement is tightly capped.
    weight = np.sqrt(length/scale*np.where(lower, 3., np.where(upper, 7., 1.)))
    adjusted = _fit(p, matrix, weight, free, 16., .0025*scale)
    before = _angles(p, pairs)
    peak = before[inner].max()
    for _ in range(4):
        over = inner & (_angles(adjusted, pairs) > peak+1.e-8)
        if not over.any():
            break
        held = pairs[over].ravel()
        adjusted[held] = p[held]
    after = _angles(adjusted, pairs)
    new_matrix, new_length = _field(adjusted, pairs, scale)
    for mask in groups:
        if (after[mask].max() > before[mask].max()+1.e-8 or
                np.average(after[mask], weights=new_length[mask]) >
                np.average(before[mask], weights=length[mask])+1.e-8):
            adjusted, new_matrix, new_length = p, matrix, length
            break
    shaped = _fit(n, new_matrix, weight, free, 8., .065)
    shaped[free] = unit(shaped[free])
    # Check the actual normalized field. If a source is too sparse to improve,
    # the unchanged sleeve remains the supported solution.
    def jump(m, values, lengths):
        return float(np.average(np.linalg.norm((m@values)[lower], axis=1),
                                weights=lengths[lower]))
    old = jump(matrix, n, length)
    new = jump(new_matrix, shaped, new_length)
    changed = local[np.isin(local, free).any(1)]
    def normal(v):
        a, b, c = v[changed].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    fn, original = normal(adjusted), normal(p)
    if (not new < old or not np.isfinite(adjusted[free]).all() or
            np.any((fn*original).sum(1) < .8*(original**2).sum(1)) or
            np.any((fn*shaped[changed].mean(1)).sum(1) <= 0)):
        return dict(applied=False)
    use = np.isin(ids, free)
    out[use, :3] = adjusted[ids[use]]
    out[use, 3:6] = shaped[ids[use]]
    return dict(applied=True, vertices=int(use.sum()), jumpBefore=old, jumpAfter=new,
                maxShift=float(np.linalg.norm(adjusted[free]-p[free], axis=1).max()))
