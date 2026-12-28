"""D5 native shape records. All movement is relative to the final neutral mesh."""
import hashlib
import struct

import numpy as np

from .channels import ACTIVE, NAMES, check_channels

ROW = np.dtype([('xyz', '<f4', (9,)), ('index', '<u4')])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vec(a):
    return a.x, a.y, a.z


def protected_indices(dev, count):
    with np.load(dev / 'A.npz', allow_pickle=False) as a, np.load(dev / 'native_band.npz', allow_pickle=False) as b:
        ids = np.unique(np.r_[a['ring'], b['target'], b['top'], b['layers'].ravel()])
    # Do not export even normal-only changes along the captured hairline.
    if (dev / 'd5map.npz').is_file():
        with np.load(dev / 'd5map.npz',allow_pickle=False) as info:
            if 'guard' in info:ids=np.union1d(ids,info['guard'])
    assert ids.dtype.kind in 'iu' and 0 <= ids.min() <= ids.max() < count
    return ids


def poses(dev, count, protected):
    """Accept dense fJ or sparse fJ + fJ_idx. Optional fJ_n means absolute normal."""
    with np.load(dev / 'generic.npz', allow_pickle=False) as data:
        required = {f'f{j}' for j in ACTIVE}
        valid = {f + suffix for f in required for suffix in ('', '_n', '_idx')}
        if not required <= set(data.files) <= valid or len(data.files) != len(set(data.files)):
            raise ValueError('D5 驱动帧不完整或包含未识别数据，请重新预览。')
        for j in ACTIVE:
            name = f'f{j}'
            d = data[name].astype('<f4')
            normals = data[name + '_n'].astype('f8') if name + '_n' in data else None
            assert np.isfinite(d).all(), name
            if normals is not None:
                assert normals.shape == d.shape and np.isfinite(normals).all(), name
            if name + '_idx' in data:
                ids = data[name + '_idx']
                assert ids.dtype.kind in 'iu' and ids.ndim == 1 and d.shape == (len(ids), 3)
                assert len(np.unique(ids)) == len(ids) and 0 <= ids.min() <= ids.max() < count
                sparse, d = d, np.zeros((count, 3), '<f4')
                d[ids] = sparse
                if normals is not None:
                    sparse, normals = normals, np.zeros_like(d, dtype='f8')
                    normals[ids] = sparse
            assert d.shape == (count, 3), name
            if not d.any() or d[protected].any():
                raise ValueError(f'D5 动作 {name} 为空或触及颈部保护区，请复核定位。')
            yield j, d, normals


def unit(x, fallback):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=fallback.copy(), where=norm > 1.e-12)


def area(p, tri):
    a, b, c = p[tri].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def rows_for_poses(dev, p, tri, n, t, protected):
    # Parallel-transport the neutral authored normal and tangent through the
    # surface rotation. Only incident faces need new area vectors per pose.
    base = np.zeros_like(p)
    raw = area(p, tri)
    for col in tri.T:
        np.add.at(base, col, raw)
    before = unit(base, n)
    free = np.ones(len(p), bool)
    free[protected] = False
    for j, d, supplied in poses(dev, len(p), protected):
        moving = d.any(1)
        changed = moving[tri].any(1)
        faces = tri[changed]
        support = moving.copy()
        support[faces.ravel()] = True
        ids = np.flatnonzero(support & free)
        after = base.copy()
        change = area(p + d, faces) - raw[changed]
        for col in faces.T:
            np.add.at(after, col, change)
        a = before[ids]
        b = unit(after[ids], a)
        axis = np.cross(a, b)
        cosine = (a * b).sum(1, keepdims=True)

        def rotate(x):
            shift = np.cross(axis, x)
            return x + shift + np.cross(axis, shift) / np.maximum(1 + cosine, 1.e-8)

        norm = rotate(n[ids])
        opposite = cosine[:, 0] < -.99999
        norm[opposite] = b[opposite]
        if supplied is not None:
            norm[moving[ids]] = supplied[ids[moving[ids]]]
        assert np.all(np.linalg.norm(norm, axis=1) > 1.e-9)
        norm = unit(norm, n[ids])
        tan = rotate(t[ids])
        tan -= (tan * norm).sum(1, keepdims=True) * norm
        fallback = np.cross(norm, np.eye(3)[np.abs(norm).argmin(1)])
        tan = unit(tan, unit(fallback, t[ids]))
        records = np.zeros(len(ids), dtype=ROW)
        records['index'] = ids
        records['xyz'] = np.c_[d[ids], norm - n[ids], tan - t[ids]]
        assert np.isfinite(records['xyz']).all()
        yield j, records[records['xyz'].any(1)]


def bounds(p, driven):
    # The three controllers blend independently. Account for simultaneous
    # eye, brow and mouth movement as well as each isolated endpoint.
    lo, hi = p.copy(), p.copy()
    for group in (range(1, 16), range(16, 26), range(26, 58)):
        lower, upper = np.zeros_like(p), np.zeros_like(p)
        for j in group:
            if j not in driven:
                continue
            ids, d = driven[j]['index'], driven[j]['xyz'][:, :3]
            lower[ids] = np.minimum(lower[ids], d)
            upper[ids] = np.maximum(upper[ids], d)
        lo += lower
        hi += upper
    return np.asarray([lo.min(0), hi.max(0)])


def pack(o, m, h, p, tri, dev):
    from mesh11 import bounds as set_bounds
    shapes = m.m_Shapes
    channels = check_channels(shapes)
    protected = protected_indices(dev, len(p))
    n, t = np.asarray(h.m_Normals, 'f8'), np.asarray(h.m_Tangents, 'f8')[:, :3]
    driven = dict(rows_for_poses(dev, p, tri, n, t, protected))
    limits = bounds(p, driven)
    raw = o.get_raw_data()
    header = struct.pack('<I', len(shapes.vertices)) + b''.join(
        struct.pack('<9fI', *vec(v.vertex), *vec(v.normal), *vec(v.tangent), v.index)
        for v in shapes.vertices[:8])
    assert raw.count(header) == 1
    start = raw.index(header)
    end = start + 4 + ROW.itemsize * len(shapes.vertices)
    assert struct.unpack_from('<I', raw, end)[0] == len(NAMES)
    records, table = [], bytearray()
    old = cursor = 0
    for j, frame in enumerate(shapes.shapes):
        pos = end + 4 + j * 12
        assert frame.firstVertex == old and frame.hasNormals and frame.hasTangents
        assert struct.unpack_from('<IIBB', raw, pos) == (old, frame.vertexCount, 1, 1)
        group = driven[j] if j in driven else np.zeros(1, dtype=ROW)
        records.append(group.tobytes())
        table.extend(struct.pack('<II', cursor, len(group)) + raw[pos + 8:pos + 12])
        old += frame.vertexCount
        cursor += len(group)
    assert old == len(shapes.vertices)
    tail = end + 4 + len(table)
    assert struct.unpack_from('<I', raw, tail)[0] == len(NAMES)
    packed = bytearray(raw[:start] + struct.pack('<I', cursor) + b''.join(records)
                       + struct.pack('<I', len(NAMES)) + table + raw[tail:])
    set_bounds(packed, m, limits)
    return bytes(packed), dict(channels=channels, hashes=[sha(b) for b in records],
                               inputHash=sha((dev / 'generic.npz').read_bytes()),
                               meshHash=sha((dev / 'A.npz').read_bytes()))
