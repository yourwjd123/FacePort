"""Colour a reconstructed nape in the reserved outer strip of the collar UV.

The body lip, old nape patches and original skin texels are never repainted.
Only the source quadrant is touched, before fusion and after baking the N mask.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from geometry import require, smooth
from neckshade import _sample

METHOD = 'posterior_reconstruction_v2'


def _side_edges(p, f, start, upper_count, patch):
    # The representative stored by the boundary walk need not own the UV of
    # the actual side edge. Find its incident skin triangle, including UV splits.
    dst = np.asarray(patch['copies'], dtype=int)
    src = np.asarray(patch['copyOf'], dtype=int)
    require(len(src) == len(dst) and len(src) > 1 and
            np.allclose(p[dst, :3], p[src, :3], rtol=0, atol=1.e-6),
            '后颈补片边界未与原皮肤对齐，请调整裁线。')
    delta = np.linalg.norm(p[dst, 3:6] - p[src, 3:6], axis=1)
    require(delta.max() < 1.e-5, '后颈补片与皮肤边缘的法线不连续，请调整裁线。')
    bottom = (src >= start) & (src < start + upper_count)
    require(bottom.any() and np.allclose(p[dst[bottom], 6:8], p[src[bottom], 6:8],
                                        rtol=0, atol=1.e-8),
            '后颈补片与颈带没有共用下沿贴图。')
    dist, ids = cKDTree(p[dst, :3]).query(p[:start, :3])
    key = np.where(dist < 1.e-6, dst[ids], -1)
    skin = f[(f < start).all(1)]
    skin = skin[(key[skin] >= 0).sum(1) >= 2]
    sides = {}
    for face in skin:
        for a, b, c in (face, np.roll(face, 1), np.roll(face, 2)):
            i, j = key[a], key[b]
            if min(i, j) < 0 or i == j:
                continue
            if i > j:
                i, j, a, b = j, i, b, a
            sides.setdefault((i, j), []).append((a, b, c))
    tri = f[patch['firstFace']:patch['firstFace'] + patch['faceCount']]
    edges = np.column_stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()])
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    lower = set(dst[bottom])
    pairs = []
    for a, b in edges[count == 1]:
        if a in lower and b in lower:
            continue
        candidates = sides.get((a, b), [])
        if len(candidates) == 1:
            pairs.append([a, b, *candidates[0]])
    require(len(pairs) == sum(patch['sides']) > 0,
            '后颈补片与侧颈缺少可采样的共同边，请检查皮肤分组和裁线。')
    return np.asarray(pairs, dtype=int), float(delta.max())


def _missing_arc(face, uv, start, upper_count, patch, stats):
    # The old collar interpolation spans the entire missing arc. A hair pixel
    # on one end can therefore tint half the neck. Release that arc to the
    # calibrated body colour, keeping the real endpoints and the inner lip.
    src = np.asarray(patch['copyOf'], dtype=int)
    lower = src[(src >= start) & (src < start + upper_count)]
    center = np.asarray(stats['uv_center'])
    theta = np.sort(np.arctan2(*(uv[lower] - center).T))
    require(len(theta) > 2, '后颈补片的下沿过短，无法分离真实皮肤与推算区域。')
    tau = 2 * np.pi
    k = np.argmax((np.roll(theta, -1) - theta) % tau)
    origin = theta[(k + 1) % len(theta)]
    span = (theta[k] - origin) % tau
    x0, y0, x1, y1 = stats['chart']
    y, x = np.ogrid[y0:y1, x0:x1]
    dx = x + .5 - center[0] * len(face)
    dy = y + .5 - center[1] * len(face)
    phase = (np.arctan2(dx, dy) - origin) % tau
    radius = np.hypot(dx, dy)
    r0, r1 = np.asarray(stats['radius_uv']) * len(face)
    distance = radius * np.minimum(phase, span - phase)
    weight = smooth((distance - 1.5) / (.12 * r1)) * smooth(((radius-r0)/(r1-r0) - .49) / .43)
    y, x = np.where(weight > 0)
    strength = weight[y, x, None]
    region = face[y0:y1, x0:x1]
    old = region[y, x].astype(float)
    tone = np.asarray(stats['body_rgb'])
    region[y, x] = np.rint(old + strength * (tone - old)).astype('u1')
    return int(np.count_nonzero((region[y, x] != old).any(1)))


def _anchors(image, uv, pairs, skin):
    # Interpolate *within* each face. Rescue a contaminated edge texel from
    # the same triangle before using the local body tone as a last resort.
    child, samples, inner = [], [], []
    for i, j, a, b, c in pairs:
        dy = np.linalg.norm(uv[i] - uv[j]) * len(image)
        t = np.linspace(0, 1, max(3, int(np.ceil(dy * 2)) + 1))[:, None]
        side = uv[a] + (uv[b] - uv[a]) * t
        child.append(uv[i] + (uv[j] - uv[i]) * t)
        samples.append(side)
        toward = (uv[[a, b, c]].mean(0) - side)
        inner.append(side + toward / np.maximum(1, np.linalg.norm(toward, axis=1,
                                                                  keepdims=True) * len(image) / 2))
    q = np.vstack(child)
    base = _sample(image, np.vstack(samples)).astype(float)
    if skin is None:
        return q, base, base, 0

    def confidence(rgb):
        weights = np.array([.22, .68, .10])
        ratio = (rgb @ weights) / max(1., skin @ weights)
        c = (rgb + 8) / (rgb + 8).sum(1, keepdims=True)
        chroma = np.linalg.norm(c - (skin + 8) / (skin + 8).sum(), axis=1)
        return (smooth((ratio - .44) / .29) * smooth((1.48 - ratio) / .25) *
                smooth((.19 - chroma) / .10))[:, None]

    trust = confidence(base)
    inside = _sample(image, np.vstack(inner)).astype(float)
    backup = skin + confidence(inside) * (inside - skin)
    return q, backup + trust * (base - backup), base, int((trust < .5).sum())


def _paint(image, uv, t, stats, tone, is_skin):
    info = stats['nape_art']
    pairs = np.asarray(info['sides'], dtype=int)
    L = len(image)
    q, colors, raw, rejected = _anchors(image, uv, pairs, tone if is_skin else None)
    xy = uv * L - .5
    # Rasterize only a small chart. A narrow bleed outside the patch supports
    # bilinear sampling and the first mip levels without entering the source.
    pad = 16
    lo = np.maximum(np.floor(xy[t].min((0, 1))).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(xy[t].max((0, 1))).astype(int) + pad + 1, L)
    lo[1] = max(lo[1], info['sourceStop'])
    require((hi > lo).all(), '后颈补片没有独立贴图空间，请调整裁切位置。')
    mask = np.zeros(tuple((hi - lo)[::-1]), np.uint8)
    for tri in np.rint((xy[t] - lo) * 16).astype(np.int32):
        cv2.fillConvexPoly(mask, tri, 1, shift=4)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    j, i = np.where(dist < pad)
    fringe = dist[j, i]
    x, y = i + lo[0], j + lo[1]
    pixel = np.c_[x, y]
    center = np.asarray(stats['uv_center']) * L - .5
    radius = stats['radius_uv'][1] * L
    rise = np.linalg.norm(pixel - center, axis=1) - radius
    span = np.max(np.linalg.norm(xy[np.unique(t)] - center, axis=1)) - radius
    require(span > 1, '后颈补片的可用贴图宽度不足，请调整裁线。')
    # Preserve the band's contact samples, including its bilinear neighbours.
    margin = 1 - smooth((fringe - pad / 2) / (pad / 2))
    blend = smooth((rise - 1.5) / max(2., span * .11)) * margin
    keep = blend > 0
    require(keep.any(), '后颈贴图距离颈圈过近，请调整裁线。')
    x, y, blend = x[keep], y[keep], blend[keep, None]
    distances, neighbors = cKDTree(q * L - .5).query(pixel[keep], k=min(5, len(q)))
    weights = 1 / (.45 + distances**2)
    boundary = (colors[neighbors] * weights[:, :, None]).sum(1) / weights.sum(1)[:, None]
    # Fall off to the calibrated skin / neutral occlusion away from the sides.
    side = 1 - smooth((distances[:, :1] - 1.) / max(3., .34 * radius))
    if not is_skin:
        # Release angular body shading over the height of the nape, but
        # honour the incident triangles' actual occlusion along each flank.
        cross = smooth((rise[keep] - 1.5) / max(2., span * .82)) * margin[keep]
        blend = side * blend + (1 - side) * cross[:, None]
    target = tone + side * (boundary - tone)
    prior = image[y, x].astype(float)
    before = _sample(image, q).astype(float)
    image[y, x] = np.rint(prior + blend * (target - prior)).clip(0, 255).astype('u1')
    after = _sample(image, q).astype(float)
    return dict(texels=len(x), sideSamples=len(q), lowConfidence=rejected,
                chartDepthPx=float(span), minRadiusPx=float(rise[keep].min()),
                sideAbsBefore=float(np.mean(np.abs(before - raw))),
                sideAbsAfter=float(np.mean(np.abs(after - raw))),
                targetAbsBefore=float(np.mean(np.abs(before - colors))),
                targetAbsAfter=float(np.mean(np.abs(after - colors))))


def diffuse(face, p, f, band, U, trace, shading):
    """Apply after neckshade.color and before native_skin.make_atlas."""
    patch = trace.get('rear_patch')
    if not patch or patch.get('method') != METHOD:
        return
    start = int(np.flatnonzero(band)[0])
    uv = p[:, 6:8]
    first, count = patch['firstFace'], patch['faceCount']
    t = f[first:first + count]
    require(len(t) and np.isfinite(uv[t]).all() and uv[t].min() >= 0 and uv[t].max() <= 1,
            '后颈补片贴图坐标越界，请调整裁切位置。')
    stop = int(np.ceil(uv[:start, 1].max() * len(face))) + 2
    gap = uv[t, 1].min() * len(face) - stop
    require(gap > 1, '后颈贴图与头部原图过近，请调整裁线。')
    pairs, normal_error = _side_edges(p, f, start, len(U), patch)
    a, b, c = (uv[t] * len(face)).transpose(1, 0, 2)
    area = .5 * ((b-a)[:, 0] * (c-a)[:, 1] - (b-a)[:, 1] * (c-a)[:, 0])
    info = shading['nape_art'] = dict(method=METHOD, firstFace=int(first), faceCount=int(count),
        sides=pairs.tolist(), sourceStop=stop, sourceGapPx=float(gap),
        uvMinAreaPx2=float(np.abs(area).min()), uvOpposingFaces=int((area <= 0).sum()),
        copyNormalMax=normal_error, normalMap='flat above native sleeve')
    info['arcRepairedTexels'] = _missing_arc(face, uv, start, len(U), patch, shading)
    info['diffuse'] = _paint(face, uv, t, shading, np.asarray(shading['body_rgb']), True)


def occlusion(full, dev, stats, neutral):
    """Use N's baked angular body field at the base and the actual flanks above."""
    info = stats['nape_art']
    require(info['method'] == METHOD, '后颈贴图版本与当前网格不一致。')
    with np.load(dev / 'A.npz', allow_pickle=False) as a:
        first = info['firstFace']
        t = a['t'][first:first + info['faceCount']]
        uv = a['uv'] * 2
    L = len(full) // 2
    info['occlusion'] = _paint(full[:L, :L], uv, t, stats, neutral, False)
