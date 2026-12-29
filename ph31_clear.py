from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree


RADIUS=None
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


