"""Rest-pose clearance for the native shoulder and torso.

The native b_09 controller still drives the exported skin. This is a local
rest-shape correction, not a runtime cloth or collision simulation.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

from geometry import B, BF, BN, R, height, smooth


RADIUS = np.median(np.linalg.norm((R - R.mean(0))[:, [0, 2]], axis=1))


@lru_cache(maxsize=1)
def _body():
    """Densify the native neckline and shoulder triangles; the lower torso
    still contributes the original oriented body samples past the crop."""
    points, normals = [B], [BN]
    for k in range(4):
        for j in range(4 - k):
            bary = np.array([j, k, 4 - j - k]) / 4.
            if bary.max() == 1.:
                continue
            points.append(bary @ B[BF])
            normals.append(bary @ BN[BF])
    return cKDTree(np.vstack(points)), np.vstack(normals)


def clearance(p):
    """Signed distance estimate using nearby oriented tangent planes."""
    tree, normal = _body()
    dist, j = tree.query(p, k=5)
    weight = 1. / (dist**2 + (.035 * RADIUS)**2)
    weight /= weight.sum(1, keepdims=True)
    near = (tree.data[j] * weight[:, :, None]).sum(1)
    n = (normal[j] * weight[:, :, None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1.e-8)
    gap = ((p - near) * n).sum(1)
    # Far outside the native body a tangent plane is not a reliable solid.
    gap = np.where(dist[:, 0] < 1.15 * RADIUS, gap, dist[:, 0])
    return gap, n


def _expand(p, obstacle, shift):
    """Spread the required offsets into the lock thickness.

    Directly projecting individual vertices onto skin flattens strands.
    A common smooth displacement field moves nearby layers together, including
    disconnected strips and UV copies. Bound the grid for wide source models.
    """
    cell = max(RADIUS * .14, np.ptp(obstacle, axis=0).max() / 100.)
    padding = 17
    origin = obstacle.min(0) - padding * cell
    ids = np.rint((obstacle - origin) / cell).astype(int)
    size = tuple(ids.max(0) + padding + 1)
    samples = ((p - origin) / cell).T
    output = np.zeros_like(p)
    for axis in range(3):
        for sign in (-1., 1.):
            values = sign * shift[:, axis]
            if values.max() <= 0:
                continue
            grid = np.zeros(size, dtype=np.float32)
            np.maximum.at(grid, tuple(ids.T), values)
            # A bounded falloff in space avoids a crease at the edge of a
            # contact patch and attenuates corrections away from the body.
            for _ in range(14):
                np.maximum(grid, maximum_filter(grid, 3) - .49 * cell, out=grid)
            field = gaussian_filter(grid, 1.25)
            output[:, axis] += sign * map_coordinates(field, samples, order=1)
    return output


def _envelope(p, w, bones, normal):
    """Per-vertex normal component of a two-joint swing.

    Estimate the two lever arms from the same weighted upper bands as the
    preview. Bound the tilt in both directions rather than biasing one pose.
    """
    pivots = np.zeros((16, 3))
    for j in np.unique(bones):
        if j == 15:
            continue
        k, col = np.where((bones == j) & (w >= .025))
        if len(k):
            y = p[k, 1]
            top = y >= y.max() - .14 * np.ptp(y)
            pivots[j] = np.average(p[k[top]], weights=w[k[top], col[top]], axis=0)
    nx, ny, nz = normal.T
    def project(ids, weight, swing):
        pivot = weight.sum(1)
        arm = p * pivot[:,None] - np.einsum('ijk,ij->ik', pivots[ids], weight)
        dx, dy, dz = arm.T
        return swing * np.abs(dx * ny - dy * nx) + .065 * np.abs(dy * nz - dz * ny)
    mobile = w * (bones != 15)
    tip = (bones % 3 == 1)
    return project(bones + tip, mobile, .176) + project(bones, mobile * tip, .132)


def _preserve_shape(p, t, delta):
    """Scale the field down as a whole on thin ribbons or tight curls.
    Avoid solving each UV island separately, which would open a crack.
    """
    a, b, c = p[t].transpose(1, 0, 2)
    da, db, dc = delta[t].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    area2 = (normal * normal).sum(1)
    valid = area2 > (1.e-10 * RADIUS**2)**2
    u, v = t.ravel(), np.roll(t, 1, axis=1).ravel()
    edges = p[u] - p[v]
    length = np.linalg.norm(edges, axis=1)
    good = length > 1.e-7 * RADIUS
    change = delta[u] - delta[v]
    for factor in (1., .85, .70, .50, .30, .15):
        after = np.cross(b - a + (db - da)*factor, c - a + (dc - da)*factor)
        if ((normal * after).sum(1)[valid] <= .03 * area2[valid]).any():
            continue
        strain = np.abs(np.linalg.norm(edges + factor * change, axis=1)[good] / length[good] - 1.)
        if len(strain) and (strain.max() > .90 or np.quantile(strain, .95) > .30):
            continue
        return factor
    return 0.


def _native(locks, options, translation):
    """Move a private fitted hair position buffer only. Never modify cache,
    UVs, skin weights, cut points or any source head or neck vertex."""
    p, t, _, _, w, bones, _ = locks
    amp = np.where(bones != 15, w, 0.).sum(1)
    free = amp > 0.
    info = dict(shifted=0, insideBefore=0, insideAfter=0, maxShift=0.)
    if not free.any():
        return info
    q = p[free]
    gap, normal = clearance(q)
    sweep = _envelope(q, w[free], bones[free], normal)
    # Allow a little extra room over rising shoulder surfaces. A damped
    # sweep avoids inflating the rest shape to cover unrelated extreme poses.
    shoulder = smooth((normal[:, 1] - .40) / .35)
    limit = 1.08 * RADIUS
    info['insideAfter'] = info['insideBefore'] = int((gap < 0).sum())
    raw = q - np.asarray(translation)
    depth = height(raw, options) - raw[:, 1]
    # Shortening a neck brings the swinging lengths closer to the body.
    # Reserve an extra 5% of the body radius only when the entire field
    # fits. A scaled-down wider field can be worse than the original one.
    for reserve in (.05, 0.):
        margin = np.minimum(1.2 * RADIUS, (.17 + reserve + .08 * shoulder) * RADIUS + .76 * sweep)
        contact = gap < margin
        if not contact.any():
            return info
        correction = np.minimum(margin[contact] - gap[contact], limit)
        delta = _expand(q, q[contact], normal[contact] * correction[:, None])
        delta *= smooth(depth / (.85 * RADIUS))[:, None]
        delta *= np.minimum(1., limit / np.maximum(1.e-9, np.linalg.norm(delta, axis=1)))[:, None]
        displacement = np.zeros_like(p)
        displacement[free] = delta
        scale = _preserve_shape(p, t, displacement)
        if not reserve or (scale == 1. and clearance(q + delta)[0].min() >= 0.):
            break
    delta *= scale
    info.update(shapeScale=scale,reserve=float(reserve))
    after = clearance(q + delta)[0]
    if (after < 0).sum() > info['insideBefore']:
        info['skipped'] = True
        return info
    # Re-evaluate the lever arms after seating the head and moving locks.
    # The nearest shoulder plane may now be different. A wider global
    # projection would push an entire hair sheet out to protect a few tips.
    # Restrict this pass to a residual swing deficit on a clean rest pose.
    if after.min() >= 0. and (sweep>0).any():
        rest=q+delta
        _,axis=clearance(rest)
        travel=_envelope(rest,w[free],bones[free],axis)
        need=travel+.085*RADIUS-after
        risk=(need>0.)&(after<.65*RADIUS)&(travel>0.)
        if risk.any():
            extra=_expand(rest,rest[risk],axis[risk]*np.minimum(need[risk],.20*RADIUS)[:,None])
            extra*=smooth(depth/(.46*RADIUS))[:,None]
            for fraction in (1.,.7,.4,.2):
                candidate=delta+fraction*extra
                if np.max(np.linalg.norm(candidate,axis=1))>limit+1.e-9:continue
                displacement[free]=candidate
                if _preserve_shape(p,t,displacement)!=1.:continue
                projected=clearance(q+candidate)[0]
                if projected.min()<0. or np.maximum(0,travel-projected).sum()>np.maximum(0,travel-after).sum()+1.e-10:continue
                info['swingReserve']=float(np.linalg.norm(extra,axis=1).max()*fraction)
                delta=candidate
                break
    p[free] += delta
    distance = np.linalg.norm(delta, axis=1)
    info.update(insideAfter=int((after < 0).sum()), shifted=int((distance > 1.e-6).sum()),
                maxShift=float(distance.max()))
    return info

def deflect(locks, options, translation, protected=None, rim=None):
    raw=locks[0].copy()
    info=_native(locks, options, translation)
    if protected is not None and rim is not None and len(protected) and len(rim):
        from hairfield24 import supplement
        supplement(locks, raw, options, np.asarray(translation), protected, rim, info)
    return info
