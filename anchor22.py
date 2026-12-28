"""Head placement from uncut facial profiles in the native body frame.

Only the importer pose and original skin are used. No cut or fitted collar
vertex may supply a face landmark, even when the section is a closed ring.
"""
from functools import lru_cache
import numpy as np

from fit4 import native, radius
from geometry import R, require, smooth


def _profile(p, tri, x, ledge, nose_y, scale):
    """First contiguous lower-face silhouette, stopping before the chest.

    Intersect triangles with an exact sagittal plane. Clip the resulting
    segments to the anterior half space, then merge overlapping y intervals.
    Disconnected pieces of clothing cannot supply a distant minimum.
    """
    side = p[:, 0] > x
    cuts = side[tri]
    cross = tri[cuts.any(1) & ~cuts.all(1)]
    if not len(cross):
        return None
    i, j = cross.ravel(), np.roll(cross, 1, axis=1).ravel()
    hit = side[i] != side[j]
    a, b = p[i[hit]], p[j[hit]]
    segments = (a + ((x - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None] * (b-a)).reshape(-1, 2, 3)
    segments = segments[segments[:, :, 2].max(1) > ledge]
    if not len(segments):
        return None
    ii, jj = np.nonzero(segments[:, :, 2] < ledge)
    below = segments[ii, jj]
    above = segments[ii, 1-jj]
    segments[ii, jj] = below + ((ledge - below[:, 2]) / (above[:, 2] - below[:, 2]))[:, None] * (above-below)
    lo, hi = np.sort(segments[:, :, 1], axis=1).T
    top = nose_y - .74 * scale
    # Merge tiny silhouette breaks from seams and open mouths. Start on
    # the chin itself so teeth and the lips cannot terminate the search.
    floor = top
    for idx in np.argsort(-hi):
        if hi[idx] < floor - .048 * scale:
            break
        floor = min(floor, lo[idx])
    if .94 * scale < nose_y - floor < 1.97 * scale:
        return float(floor)


def _measure(p, tri, rb, lateral=0.):
    # Detect a central nose ridge, then estimate the scale independently
    # on both sides of it. All distances use the native neck radius.
    v = p[np.unique(tri)]
    center = .5 * (R[:, 0].min()+R[:, 0].max()) + lateral
    mid = v[(np.abs(v[:, 0]-center) < .44 * rb) &
            (v[:, 1] > -.24*rb) & (v[:, 1] < 1.38*rb)]
    require(len(mid) >= 5, '鼻尖区域不足，请校正头部朝向和高度，或手动指定头部高度。')
    # Do not let a stray point, a loose triangle or vertex numbering decide
    # registration. An actual ridge must have nearby supporting samples.
    order = np.lexsort((mid[:, 0], mid[:, 1], np.abs(mid[:, 0]-center), -mid[:, 2]))
    for candidate in mid[order[:12]]:
        if np.count_nonzero(np.linalg.norm(mid-candidate, axis=1) < .18*rb) >= 5:
            tip = candidate
            break
    else:
        raise ValueError('鼻尖轮廓受遮挡，请校正头部朝向或手动指定头部高度。')
    cheek = v[(np.abs(v[:, 1]-tip[1]) < .52*rb) &
              (np.abs(v[:, 0]-tip[0]) < 1.85*rb) &
              (v[:, 2] <= tip[2]) & (v[:, 2] > tip[2]-.91*rb)]
    require(len(cheek) > 8, '未定位到双侧面颊，请校正头部朝向和比例，或手动指定头部高度。')
    left, right = np.quantile(cheek[:, 0], [.02,.98])
    require(left < tip[0]-.30*rb and right > tip[0]+.30*rb,
            '双侧面颊不对称，请校正正面朝向或手动指定头部高度。')
    return tip, float(right-left)


def _sample(p, tri, tip, scale):
    # Local relief and aligned body clearance both constrain the chin.
    ledge = max(tip[2] - .90*scale, R[:, 2].max() + .44*radius())
    active = ((p[:, 2] >= ledge) & (p[:, 1] <= tip[1]) &
              (p[:, 1] >= tip[1]-2.5*scale))
    local = tri[active[tri].any(1)]
    x = tip[0] + np.linspace(-.28,.28,9)*scale
    samples = [_profile(p,local,k,ledge,tip[1],scale) for k in x]
    jaw = np.array([s for s in samples if s is not None])
    require(len(jaw)>=6, '无法稳定定位下颌，请核对正面和侧面比例，或使用手动头部高度。')
    median = float(np.median(jaw))
    jaw = jaw[np.abs(jaw-median) <= .15*scale]
    require(len(jaw)>=6, '下颌轮廓受遮挡，请校正发束分组或手动指定头部高度。')
    return jaw


@lru_cache(maxsize=1)
def _reference():
    ref = native()
    rb = radius()
    tip, width = _measure(ref['p'], ref['t'], rb)
    return tip, width, _sample(ref['p'], ref['t'], tip, rb)


def anchor(A, faces, skin, o, attachment=None):
    """Return the reusable registration and rigid translation, in model units."""
    rb = radius()
    ref_tip, ref_width, ref_y = _reference()
    manual = o.get('shift')
    move = np.zeros(3)
    if manual is not None:
        require(np.isfinite(manual) and abs(manual)<=min(.359,.85*rb), '手动头部高度超出安全范围，请调整导入比例。')
        move[1] = float(manual)
    offset = o.get('offset', (0.,0.,0.))
    try:
        tip,width = _measure(A[:, :3],skin,rb,offset[0])
    except ValueError:
        if manual is None:raise
        return dict(dy=float(manual),manual=True,anchor22=dict(method='manual')),move

    # A soft dead zone ignores normal differences in facial relief. Extreme
    # depth bias affects both face and jaw, and is corrected before sampling.
    # Base the correction on the imported pose, preserving user depth edits.
    depth = ref_tip[2] - (tip[2] - offset[2])
    # A supported forward seat was already measured on the uncut throat.
    # Keep the lateral and depth safety rails for severe orientation errors.
    if -.45*rb<=depth<0.:depth=0.
    move[2] = np.clip(depth,-.5*rb,.5*rb) * smooth((abs(depth)/rb - .14)/.13)
    ratio = float(np.clip(width/ref_width, .78, 1.22))
    scale = rb * (.5 + .5*ratio)
    info = dict(method='uncut_profile',nose=tip.tolist(),nativeNose=ref_tip.tolist(),
                cheekWidth=width,nativeWidth=ref_width,scale=scale,depthShift=float(move[2]))
    fit = dict(manual=manual is not None,anchor22=info,radius=rb)
    if manual is None:
        aligned = A[:, :3]+move
        lower = _sample(aligned, skin, tip+move, scale)
        delta = float(np.median(ref_y)-np.median(lower))
        require(abs(delta)<.66*rb, '下颌高度偏差过大，请检查导入朝向、位置或比例。')
        from size24 import seat as target
        trim=float(o.get('neckTrim',0.))
        require(np.isfinite(trim) and abs(trim)<=.20,'颈长微调超出范围。')
        body=target(A,skin,tip,width,ref_width,float(np.median(lower)),trim)
        move[1] = body['targetChin']-np.median(lower)
        require(abs(move[1])<=min(.359,.85*rb),'目标位置超出可用范围，请校正导入位置或手动指定高度。')
        fit['gameBody']=body
        fit.update(delta=delta,source_sections=lower.tolist(),native_sections=ref_y.tolist())
    fit.update(dy=float(move[1]))
    return fit,move
