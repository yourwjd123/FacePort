"""D5 with D4.1 native gaze. Only modify this private head bundle."""
from pathlib import Path
import zipfile

import numpy as np
import UnityPy
import mesh11 as neutral

from .channels import ACTIVE, NAMES, check_channels, controller
from .frames import (ROW, bounds, pack, poses, protected_indices, rows_for_poses, sha, vec)


def rebuild(bundle, key, uid, mode):
    # The M1 static graft already reproduces the native neck data and suppresses
    # duplicate meshes. Keep its entire head vertex buffer unchanged, but restore
    # the two fitted eye meshes and gaze pivots from the hash-checked input.
    assert mode == 'A' and __debug__
    dev = Path('dev')
    blob, expected = neutral.rebuild(bundle, key, uid, mode)
    env = UnityPy.load(blob)
    o, _ = controller(env)
    assert o.path_id == expected['mesh']
    m = o.read()
    h, p, tri = neutral.arrays(m)
    assert np.array_equal(p, expected['p']) and np.array_equal(tri, expected['tri'])
    raw, expected['drive'] = pack(o, m, h, p, tri, dev)
    expected['delta'] += len(raw) - o.byte_size
    o.set_raw_data(raw)
    from .eye_fit import assemble
    from .eye_patch import patch_eyes
    source = UnityPy.load(bundle)
    np.savez(dev/'eyeballs.npz', **assemble(source, dev))
    gaze = patch_eyes(source, dev)
    objects = {a.path_id:a for a in env.objects}
    expected['eyes'] = {pid:name for pid,name in expected['parts'].items()
                        if name in ('o_eyebase_L','o_eyebase_R')}
    assert len(expected['eyes']) == 2 and set(expected['eyes']) < gaze.keys()
    for pid in expected['eyes']:
        del expected['parts'][pid]
    for pid,data in gaze.items():
        assert pid in expected['others'] and len(data) == objects[pid].byte_size
        objects[pid].set_raw_data(data)
        expected['others'][pid] = sha(data)
    expected['drive']['gazeSpec'] = sha((dev/'ocular.npz').read_bytes())
    return env.file.save('lz4'), expected


def _read_rows(group):
    return np.fromiter(((vec(v.vertex) + vec(v.normal) + vec(v.tangent), v.index)
                        for v in group), dtype=ROW, count=len(group))


def _eye_sides(p, driven):
    # The pinned game rig uses positive X for its R channels. Measure relative
    # to the uploaded model's bilateral movement, never a sample's coordinates.
    def center(j):
        rec = driven[j]
        d = rec['xyz'][:, :3].astype('f8')
        return float(np.average(p[rec['index'], 0], weights=np.linalg.norm(d, axis=1)))
    centers = {j: center(j) for j in (1, 2, 3, 10, 11, 12)}
    for both, right, left in ((1, 2, 3), (12, 10, 11)):
        if not centers[left] < centers[both] < centers[right]:
            raise ValueError('D5 左右眼形变与游戏眼部通道不匹配，请复核左右眼标注。')
    return centers


def check(env, dev, expected=None):
    """Read the serialized head, including all dormant channels and protected rows."""
    if not __debug__:
        raise RuntimeError('D5 需要启用完整断言。')
    dev = Path(dev)
    obj, controls = controller(env)
    m = obj.read()
    h, p, tri = neutral.arrays(m)
    n, t = np.asarray(h.m_Normals, 'f8'), np.asarray(h.m_Tangents, 'f8')[:, :3]
    assert m.m_Name == 'o_head' and len(m.m_SubMeshes) == 1 and m.m_IndexFormat == 1
    assert np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(t).all()
    with np.load(dev / 'A.npz', allow_pickle=False) as a:
        assert np.array_equal(p, a['p'].astype('<f4')) and np.array_equal(tri, a['t'])
        assert np.array_equal(h.m_UV0, (a['uv'] * [1, -1] + [0, 1]).astype('<f4'))
    shapes = m.m_Shapes
    channels = check_channels(shapes)
    hashes = dict(inputHash=sha((dev / 'generic.npz').read_bytes()), meshHash=sha((dev / 'A.npz').read_bytes()))
    protected = protected_indices(dev, len(p))
    if expected is not None:
        assert channels == expected['channels']
        assert all(expected[k] == value for k, value in hashes.items())
    else:
        reference = iter(rows_for_poses(dev, p, tri, n, t, protected))
    original = iter(poses(dev, len(p), protected))
    details, driven = {}, {}
    cursor = 0
    for j, frame in enumerate(shapes.shapes):
        assert frame.firstVertex == cursor and frame.hasNormals and frame.hasTangents
        cursor += frame.vertexCount
        rows = _read_rows(shapes.vertices[frame.firstVertex:cursor])
        assert len(rows) == frame.vertexCount > 0
        ids, v = rows['index'], rows['xyz']
        assert ids.max() < len(p) and np.all(ids[:-1] < ids[1:]) and np.isfinite(v).all()
        digest = sha(rows.tobytes())
        if expected is not None:
            assert expected['hashes'][j] == digest, NAMES[j]
        if j not in ACTIVE:
            assert not v.any(), NAMES[j]
            continue
        if expected is None:
            refj, ref = next(reference)
            assert j == refj and sha(ref.tobytes()) == digest, NAMES[j]
        index, d, _ = next(original)
        assert j == index and not np.intersect1d(protected, ids).size, NAMES[j]
        moved = np.flatnonzero(d.any(1))
        assert np.array_equal(moved, ids[v[:, :3].any(1)]) and np.array_equal(d[ids], v[:, :3])
        normals = n[ids] + v[:, 3:6]
        tangents = t[ids] + v[:, 6:9]
        for field in (normals, tangents):
            assert np.allclose(np.linalg.norm(field, axis=1), 1, atol=.001), NAMES[j]
        assert np.allclose((normals * tangents).sum(1), 0, atol=.001), NAMES[j]
        driven[j] = rows
        details[j] = dict(channel=NAMES[j], moved=len(moved), rows=len(rows), rowsHash=digest,
                          maxDelta=float(np.linalg.norm(v[:, :3], axis=1).max()))
    assert cursor == len(shapes.vertices) and tuple(driven) == ACTIVE
    limits = bounds(p, driven)
    for box in (m.m_LocalAABB, m.m_SubMeshes[0].localAABB):
        assert np.all(np.abs(limits - vec(box.m_Center)) <= vec(box.m_Extent))
    from .eye_patch import verify_eyes
    gaze = verify_eyes(env, dev)
    with np.load(dev/'ocular.npz') as spec, np.load(dev/'eyeballs.npz') as globes:
        for k in ('center','radius'):
            assert np.array_equal(spec[k],globes[k])
        if expected is not None:
            assert sha((dev/'ocular.npz').read_bytes()) == expected['gazeSpec']
        for i,s in enumerate('LR'):
            pos = spec['center'][i] + spec['radius'][i]*spec['axis'][i]
            assert np.linalg.norm(pos-gaze['eyes'][s]['poleSweeps'][0]) < 1.e-6
    return dict(mode='generic', gaze=gaze, channels=len(channels), active=len(driven), dormant=len(channels)-len(driven),
                frames=details, bounds=limits.tolist(), packedRecords=cursor, protected=len(protected),
                blinkCenterX=_eye_sides(p, driven), controls=controls, **hashes)


def audit_mod(zipmod_path, dev_path):
    """Independent local QA of the delivered Zipmod against its own preview inputs."""
    if not __debug__:
        raise RuntimeError('D5 需要启用完整断言。')
    with zipfile.ZipFile(zipmod_path) as z:
        hair = (Path(dev_path) / 'locks.npz').is_file()
        assert len(z.namelist()) == len(set(z.namelist())) == (9 if hair else 7) and z.testzip() is None
        rows = {}
        for name in z.namelist():
            if name.endswith('.csv'):
                lines = z.read(name).decode('utf-8-sig').splitlines()
                assert lines[0] not in rows
                rows[lines[0]] = dict(zip(lines[3].split(','), lines[4].split(','), strict=True))
        assert rows.keys() == ({'210', '211', '231', '300'} if hair else {'210', '211', '231'})
        if hair:
            assert rows['300']['MainData'] == 'p_c_hair_b_09_00'
            assert 'abdata/' + rows['300']['MainAB'] in z.namelist()
        hd = rows['210']
        assert hd['ID'] == rows['211']['HeadID']
        assert hd['MainData'] == 'p_cf_head_02' and hd['ShapeAnime'] == 'cf_anmShapeHead_02'
        assert hd['Preset'] == 'preset_head_02'
        env = UnityPy.load(z.read('abdata/' + hd['MainAB']))
    return check(env, dev_path)
