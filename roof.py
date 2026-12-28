"""Bounded repair of a posterior patch's free edge in the inclined chart.

The two real flanks, all azimuths and the socket remain fixed. An unsupported
edge is returned unchanged if the hair cannot hide a smooth local adjustment.
The caller must still run longcut._covered on the assembled surface.
"""
import numpy as np

from geometry import angle
from nape import xyz


def _world(q, plane):
    v = xyz(*q.T)
    v[:, 1] += plane[0]*v[:, 0] + plane[1]*v[:, 2] + plane[2]
    return v


class _Curtain:
    """Broad phase in azimuth and world height, then actual radial rays."""
    def __init__(self, locks, scale, alpha, points):
        self.p, tri = locks[:2]
        self.scale, self.alpha = scale, alpha
        if alpha is not None:
            self.uv = locks[2]
        y = self.p[tri, 1]
        a, b = y.min(1), y.max(1)
        keep = (a <= points[:, 1].max()) & (b >= points[:, 1].min())
        self.tri = tri[keep]
        self.lo, self.hi = a[keep], b[keep]
        q = angle(self.p)[self.tri]
        self.start, self.end = q.min(1), q.max(1)
        # Include the wrap seam and any triangle potentially crossing the axis.
        wide = self.end - self.start >= np.pi
        self.start[wide], self.end[wide] = 0., 2*np.pi

    def visible(self, points):
        q = angle(points)
        y = points[:, 1]
        sel = np.flatnonzero((self.start <= q.max()) & (self.end >= q.min()) &
                             (self.lo <= y.max()) & (self.hi >= y.min()))
        good = np.zeros(len(q), bool)
        if not len(sel):
            return good
        # Cap temporary pair arrays even on long, overlapping hair cards.
        step = max(1, 131072 // len(sel))
        for i in range(0, len(q), step):
            cut = slice(i, i+step)
            theta, height = q[cut, None], y[cut, None]
            row, col = np.nonzero((self.start[sel] <= theta) & (self.end[sel] >= theta) &
                                  (self.lo[sel] <= height) & (self.hi[sel] >= height))
            if not len(row):
                continue
            row += i
            t = self.tri[sel[col]]
            a, b, c = self.p[t].transpose(1, 0, 2)
            ray = np.c_[np.sin(q[row]), np.zeros(len(row)), np.cos(q[row])]
            e, f, delta = b-a, c-a, points[row]-a
            w, z = np.cross(ray, f), np.cross(delta, e)
            det = (e*w).sum(1)
            inv = np.divide(1., det, where=abs(det) > self.scale**2*1.e-12,
                            out=np.zeros_like(det))
            u, v = (delta*w).sum(1)*inv, (ray*z).sum(1)*inv
            hits = (u >= 0) & (v >= 0) & (u+v <= 1) & ((f*z).sum(1)*inv > 0)
            if self.alpha is not None and hits.any():
                from importer import sample
                a, b, c = self.uv[t[hits]].transpose(1, 0, 2)
                uv = a + u[hits, None]*(b-a) + v[hits, None]*(c-a)
                hits[hits] = sample(self.alpha, uv) >= 128
            good[row[hits]] = True
        return good


def _probes(edge):
    return np.vstack([edge[1:-1], (edge[1:]+edge[:-1])*.5])


def adapt(top, d, e, plane, locks, scale, alpha):
    """Find a low-displacement path through opaque hair, or keep the input.

    top is ordered from d to e, excluding those two real endpoint samples.
    Heights are measured normal to the chart's horizontal axis, in model units.
    """
    original = np.asarray(top).copy()
    if not len(top) or locks is None or not len(locks[1]):
        return original
    q = np.vstack([d, top, e]).astype(float)
    # Prefer changes in height. A small inward step is available only at the
    # free edge. It cannot change the cross-section used for the lower loft.
    dr, dy = np.meshgrid(-.012*np.arange(5), .020*np.arange(-8, 9))
    offsets = np.c_[dr.ravel(), dy.ravel()]
    zero = np.flatnonzero((offsets == 0).all(1))[0]
    chart = np.repeat(q[:, None, :], len(offsets), axis=1)
    chart[:, :, 1:] += scale*offsets
    v = _world(chart.reshape(-1, 3), plane)
    curtain = _Curtain(locks, scale, alpha, v)
    v = v.reshape(chart.shape)
    if curtain.visible(_probes(v[:, zero])).all():
        return original
    # Do not move a low flank still closer to the collar. Keep displacements
    # Lipschitz-continuous in arc length, including both fixed endpoints.
    allowed = chart[:, :, 2] >= np.minimum(q[:, None, 2], .45*scale)
    allowed[[0, -1]] = False
    allowed[[0, -1], zero] = True
    delta = offsets[:, None] - offsets
    weight = np.array([3., 1.])
    energy = ((offsets*weight)**2).sum(1)
    bend = ((delta*weight)**2).sum(2)
    cost = np.full(len(offsets), np.inf)
    cost[zero] = 0.
    prev = []
    for i, step in enumerate(np.diff(q[:, 0]), 1):
        possible = ((abs(delta) <= step*np.array([.33, .56])+1.e-12).all(2)
                    & np.isfinite(cost)[:, None] & allowed[i])
        if i < len(q)-1:
            idx = np.flatnonzero(possible.any(0))
            if not len(idx):
                return original
            possible[:, idx] &= curtain.visible(v[i, idx])
        left, right = np.nonzero(possible)
        if not len(left):
            return original
        # The true chord midpoint lies at neither the mean angle nor the
        # mean cylindrical radius. It must pass separately for every edge.
        visible = curtain.visible((v[i-1, left] + v[i, right])*.5)
        if not visible.any():
            return original
        possible[left, right] = visible
        total = cost[:, None] + energy + (.23/step)**2*bend
        total[~possible] = np.inf
        prev.append(total.argmin(0))
        cost = total.min(0)
    path = [zero]
    for back in reversed(prev):
        path.append(back[path[-1]])
    displacement = offsets[path[::-1]]
    # Smooth the discrete path without moving a probe out of cover. Alternate
    # independent vertices so no two simultaneous edits share a midpoint.
    result = q.copy()
    result[:, 1:] += scale*displacement
    for k in range(6):
        idx = np.arange(1+k % 2, len(q)-1, 2)
        if not len(idx):
            continue
        shift = .25*(displacement[idx-1]+2*displacement[idx]+displacement[idx+1])
        proposed = q[idx].copy()
        proposed[:, 1:] += scale*shift
        base, test = _world(result, plane), _world(proposed, plane)
        rays = np.vstack([test, (test+base[idx-1])*.5, (test+base[idx+1])*.5])
        ok = curtain.visible(rays).reshape(3, -1).all(0)
        ok &= proposed[:, 2] >= np.minimum(q[idx, 2], .45*scale)
        displacement[idx[ok]], result[idx[ok]] = shift[ok], proposed[ok]
    return result[1:-1].copy()
