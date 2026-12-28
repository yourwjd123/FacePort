"""Miwa's measured bust in the original, unmodified game head space.

Read-only preview/reference asset.  The original skin, attachment and card
generation continue to use the game's own bind mesh and bone transforms.
The two coordinate systems meet at the complete, ordered native neck rim.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / 'assets'


@lru_cache(maxsize=1)
def _asset():
    with np.load(ASSETS / 'miwa24.npz', allow_pickle=False) as src:
        a = dict(src)
    with np.load(ASSETS / 'outer.npz', allow_pickle=False) as ref:
        ring = ref['R']
        normal = ref['N']
    if int(a['schema']) != 1:
        raise ValueError('五十岚参考模型版本不匹配。')
    for prefix in ('b', 'h'):
        i = a[prefix+'ix']
        if not (np.array_equal(a[prefix+'p'][i], ring)
                and np.array_equal(a[prefix+'n'][i], normal)):
            raise ValueError('五十岚参考模型与游戏颈圈不匹配。')
    for v in a.values():
        v.setflags(write=False)
    return a


def body():
    """Positions, triangles, game body UVs and normals. Indices are local."""
    a = _asset()
    return tuple(a['b'+k] for k in ('p', 't', 'uv', 'n'))


def head():
    """Hidden reference head. Never splice its vertices into imported faces."""
    a = _asset()
    return {k: a['h'+k] for k in ('p', 't', 'uv', 'n', 'ix')}


def metrics():
    """JSON-compatible measurements of the original card in head space."""
    return json.loads(str(_asset()['metrics']))


def skeleton():
    """Joint positions in head space, hierarchy and archived world bind data."""
    a = _asset()
    return {k: a[k] for k in ('joint_names', 'joint_parent', 'joint_pos',
                              'joint_world', 'inverse_bind', 'bj', 'bw', 'hj', 'hw')}


def frame():
    """Row vectors: world = local @ basis * scale + origin. Includes Z flip."""
    a = _asset()
    return dict(scale=float(a['scale']), basis=a['basis'], origin=a['origin'],
                rms=float(a['rms']), maxError=float(a['maxError']))


def to_world(p, registration=None):
    f = frame() if registration is None else registration
    return np.asarray(p) @ f['basis'] * f['scale'] + f['origin']


def from_world(p, registration=None):
    f = frame() if registration is None else registration
    return (np.asarray(p) - f['origin']) @ np.asarray(f['basis']).T / f['scale']


def align_ring(world_ring):
    """Fit *one* similarity, without using any generated facial landmark.

    Correspondences must be in the order of the original game body rim.
    Never refit the candidate's face to the reference before evaluating it.
    """
    with np.load(ASSETS / 'outer.npz', allow_pickle=False) as native:
        local = native['R']
    w = np.asarray(world_ring, dtype=np.float64)
    if w.shape != local.shape or not np.isfinite(w).all():
        raise ValueError('游戏颈圈点数或坐标不符。')
    flip = np.diag([1., 1., -1.])
    src = (local-local.mean(axis=0)) @ flip
    dst = w-w.mean(axis=0)
    u, s, vt = np.linalg.svd(src.T @ dst)
    basis = flip @ u @ vt
    scale = float(s.sum() / (src**2).sum())
    if scale <= 0 or np.linalg.det(basis) > 0:
        raise ValueError('颈圈朝向或尺度不符，请核对导出模型。')
    origin = w.mean(axis=0) - local.mean(axis=0) @ basis * scale
    e = np.linalg.norm(local @ basis * scale + origin-w, axis=1)
    return dict(basis=basis, scale=scale, origin=origin,
                rms=float(np.sqrt(np.mean(e**2))), maxError=float(e.max()))


def align_glb(path):
    """Offline field QA. Align the exported body, independent of head UVs."""
    from qa.miwa24_build import Rig, body_frame
    return body_frame(Rig(path).mesh('o_body_cf'))
