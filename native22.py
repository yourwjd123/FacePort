"""M2.2 reference surface of the original game's neck, in capture coordinates.

q has the orientation of capture.phase. h is oblique height above the fitted
body plane, in mesh units. All indices here belong to the native reference.
Keep the actual lip and UV duplicates in the mesh via fit4.native()['ids'].
"""
from functools import lru_cache

import numpy as np
from fit4 import native
from geometry import angle, require


def height(p):
    from capture import LEVEL, SLOPE
    return p[..., 1] + SLOPE * (p[..., 2] + .045) - LEVEL


@lru_cache(maxsize=2)
def _ring(key):
    ref = native()
    p = ref['p'][ref[key]]
    q = angle(p)
    order = q.argsort()
    return q[order], p[order]


def _crossing(key, q):
    """Intersect the radial half-plane with the actual polygon edges."""
    theta, p = _ring(key)
    j = np.searchsorted(theta, np.mod(q, 2*np.pi), side='right') % len(p)
    a, b = p[j-1], p[j]
    side = lambda x: x[..., 0]*np.cos(q) - (x[..., 2]+.045)*np.sin(q)
    sa, sb = side(a), side(b)
    t = np.clip(sa/(sa-sb), 0., 1.)
    return a + t[..., None]*(b-a)


def rim_height(q):
    """First ring above the body lip. Its vertices follow native()['rim']."""
    return height(_crossing('rim', q))


def limit(q):
    # The native jaw flares out immediately above the anterior rim. Borrow
    # only a fraction of the next row and never extrapolate the jaw radius.
    return np.minimum(1.45*rim_height(q), 1.2*height(_ring('rim')[1]).max())


@lru_cache(maxsize=1)
def _planes():
    ref = native()
    p, f = ref['p'], ref['t']
    h = height(p)
    cap = 1.2*h[ref['rim']].max()
    f = f[h[f].min(axis=1) <= cap]
    a, b, c = p[f].transpose(1, 0, 2)
    u, v = b-a, c-a
    normal = np.cross(u, v)
    area2 = np.sum(normal*normal, axis=1)
    ok = area2 > 1.e-22
    # Dual basis to recover barycentric coordinates at the ray hit.
    basis = (normal[ok], np.cross(v[ok], normal[ok])/area2[ok, None],
             np.cross(normal[ok], u[ok])/area2[ok, None])
    return ref['n'][f[ok]], tuple((k.T, (a[ok]*k).sum(1)) for k in basis)


def _rays(q, h):
    from capture import LEVEL, SLOPE
    normals, ((n, cn), (u, cu), (v, cv)) = _planes()
    origin = np.column_stack((np.zeros_like(q), LEVEL+h, np.full_like(q, -.045)))
    d = np.column_stack((np.sin(q), -SLOPE*np.cos(q), np.cos(q)))
    den = d @ n
    r = np.divide(cn-origin@n, den, out=np.zeros_like(den), where=abs(den)>1.e-18)
    b = origin@u-cu + r*(d@u)
    c = origin@v-cv + r*(d@v)
    valid = (b>=-1.e-7) & (c>=-1.e-7) & (b+c<=1.0000001) & (r>0.)
    require(valid.any(1).all(), '未能定位原生颈部参考曲面，请检查截面角度与原生资源。')
    i = np.arange(len(q))
    j = np.argmax(np.where(valid, r, -np.inf), axis=1)
    b, c = b[i, j], c[i, j]
    weights = np.column_stack((1.-b-c, b, c))
    nn = np.einsum('ij,ijk->ik', weights, normals[j])
    return origin + r[i, j, None]*d, nn/np.linalg.norm(nn, axis=1, keepdims=True)


def sample(q, h):
    """Broadcast q and h. Return xyz and smooth native normals, both (..., 3).

    Past the useful neck, hold the local radius and shading at the last
    supported sample. Only y follows h beyond the limit. This is a guide
    for the transition, never a replacement for source jaw geometry.
    """
    q, h = np.broadcast_arrays(np.asarray(q, float), np.asarray(h, float))
    shape = q.shape + (3,)
    q, h = q.ravel(), h.ravel()
    require(np.isfinite(q).all() and np.isfinite(h).all(), '原生颈部参考参数无效。')
    cut = np.clip(h, height(_crossing('ix', q)), limit(q))
    xyz = np.empty((len(q), 3))
    nn = np.empty_like(xyz)
    for i in range(0, len(q), 256):
        sl = slice(i, i+256)
        xyz[sl], nn[sl] = _rays(q[sl], cut[sl])
    xyz[:, 1] += h-cut
    return xyz.reshape(shape), nn.reshape(shape)


@lru_cache(maxsize=1)
def _seat():
    """Plane of the body triangle below each actual skirt edge, in rim order."""
    from geometry import B,BF,R,unit
    from scipy.spatial import cKDTree
    d,k=cKDTree(R).query(B)
    outer=BF[((d[BF]<1.e-5).sum(1)==2)&(height(B[BF]).mean(1)<0)]
    planes={}
    for tri in outer:
        a,b,c=B[tri]
        n=unit(np.cross(b-a,c-a)[None])[0]
        planes[tuple(sorted(k[tri][d[tri]<1.e-5]))]=(n,a@n)
    ref=native()
    v=ref['p'][ref['ids']]
    d,k=cKDTree(R).query(v)
    upper=cKDTree(ref['p'][ref['rim']]).query(v)[1]
    sample=[]
    for tri in ref['skirt']:
        lip=d[tri]<1.e-5
        if lip.sum()!=2:continue
        j=upper[tri[~lip][0]]
        n,b=planes[tuple(sorted(k[tri][lip]))]
        sample.append((j,n,b))
    require(len(sample)==len(R),'原生颈带与身体下沿不匹配。')
    return tuple(np.asarray(a) for a in zip(*sample))


def seat(L,q,gain):
    """Minimize the crease against the actual downward body faces.
    Only radial motion is allowed, at unchanged local oblique heights.
    """
    from capture import SLOPE,RAD
    j,n,b=_seat()
    v=np.c_[np.sin(q),-SLOPE*np.cos(q),np.cos(q)]
    a=(v[j]*n).sum(1)
    residual=b-(L[j]*n).sum(1)
    w=np.bincount(j,a*residual,minlength=len(L))/(.08+np.bincount(j,a*a,minlength=len(L)))
    return v*np.clip(w,-.05*RAD,.05*RAD)[:,None]*gain[:,None]
