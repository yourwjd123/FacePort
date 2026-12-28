"""N 线内部工程数据。只在导出时记录，绝不改变 A.npz 和游戏资源。"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression

import geometry
import importer
from importer import require


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _source_table(raw, size):
    """与 importer.load 相同，先子节点再自身。同一个 mesh 的实例各自编号。"""
    doc = json.loads(raw[20:20 + int.from_bytes(raw[12:16], 'little')])
    nodes = doc['nodes']
    if doc.get('scenes'):
        roots = doc['scenes'][doc.get('scene', 0)]['nodes']
    else:
        roots = sorted(set(range(len(nodes))) - {j for n in nodes for j in n.get('children', [])})
    table = []
    first = 0

    def visit(i):
        nonlocal first
        node = nodes[i]
        for child in node.get('children', []):
            visit(child)
        if 'mesh' not in node:
            return
        mesh = node['mesh']
        for j, prim in enumerate(doc['meshes'][mesh]['primitives']):
            if prim.get('mode', 4) == 4:
                count = doc['accessors'][prim['attributes']['POSITION']]['count']
                table.append(dict(first=first, count=count, node=i, mesh=mesh, primitive=j))
                first += count

    for root in roots:
        visit(root)
    require(first == size, '源模型 primitive 与导入器顶点数量不一致')
    return table


def _world_transform(raw, data, A):
    """以导入时的行序恢复实际生效的相似变换，包含自动校正和玩家手调。"""
    source, faces, _, _tags = importer.load(raw)
    require(source.shape == A.shape and np.array_equal(faces, data[1])
            and np.array_equal(source[:, 6:], A[:, 6:]), '原始 GLB 与本次导入结果不匹配')
    x, y = source[:, :3], A[:, :3]
    cx, cy = x.mean(0), y.mean(0)
    left, singular, right = np.linalg.svd((x - cx).T @ (y - cy))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
        singular[-1] *= -1
    matrix = np.eye(4)
    matrix[:3, :3] = left @ right * (singular.sum() / np.square(x - cx).sum())
    matrix[3, :3] = cy - cx @ matrix[:3, :3]
    require(np.allclose(x @ matrix[:3, :3] + matrix[3, :3], y, atol=1e-6, rtol=1e-7),
            '模型校正变换无法复原，不能沿用源点顺序')
    return matrix.tolist()


def _generated(o, H, U, p, start, line, ring):
    """按存储顺序记录桥接环。角度索引不替代拓扑上的源点身份。"""
    upper = np.arange(start, start + len(U))
    require(len(H) == len(U) and np.array_equal(p[upper, :3], U), '上沿排布与截线不符')
    require(np.array_equal(ring, start + len(U) + np.arange(len(geometry.R)))
            and np.array_equal(p[ring, :3], geometry.R), '身体接口顺序不符')
    tau = 2 * np.pi
    q = np.unwrap(geometry.angle(H))
    phase = isotonic_regression(np.r_[q - tau, q, q + tau]).x[len(q):2 * len(q)]
    phase = (.997 * phase + .003 * (phase[0] + np.arange(len(q)) * tau / len(q))) % tau
    if o.get('capture')=='force' and not o.get('fit4',{}).get('nativeSurface'):
        from capture import phase as section_phase
        phase=(section_phase(H) if len(H)==len(line) else np.unwrap(geometry.angle(H)))%tau
    meta = o.get('bridge_meta') if o.get('sample') == 'N2' else None
    if 'native_band' in o:
        tab=o['native_band']
        require(tab['first']==int(ring[0]) and tab['end']==len(p),'原生颈部索引范围错误')
        return dict(upper=dict(first=start,count=len(U),cut_count=len(line),phase=phase.tolist()),
                    body=dict(indices=ring.tolist(),parent='outer.npz:R in native order'),
                    rule='N5 unified tangent fit, native UV chart, matching skinned copy, screened fairing',
                    native=tab,layers=tab['layers'],rear_patch=o.get('rear_patch'))
    if o.get('sample') == 'N2':
        require(meta is not None, 'N2 缺少生成环参数')
    else:
        meta = dict(counts=[len(ring)] * 7, t=np.arange(7, 0, -1) / 8,
                    rule='R1 bridge.connect, interpolate U by phase at angle(R), correct along N')
    layers = []
    begin = int(ring[-1]) + 1
    for count, t in zip(meta['counts'], meta['t'], strict=True):
        end = begin + int(count)
        require(0 < t < 1 and begin < end <= len(p), '中间环参数或范围错误')
        layers.append(dict(first=begin, count=int(count), t=float(t),
                           angles=geometry.angle(p[begin:end]).tolist()))
        begin = end
    require(begin == len(p), '生成点记录未覆盖最终网格')
    return dict(upper=dict(first=start, count=len(U), cut_count=len(line),
                           phase=phase.tolist(), source_rule='cut edge at H, adjusted toward R',
                           fill_rule='remaining arc of H from R at curve height'),
                body=dict(indices=ring.tolist(), parent='outer.npz:R in native order'),
                layers=layers, parents=['body (t=0)', 'upper (t=1)'], rule=meta['rule'],
                angles='radians, atan2(x,z+0.045) mod 2pi')


def save_map(dev, raw, data, o, p, f, ring, band, U):
    """按 split 的缓存顺序和 compact 的保留索引还原来源，包括 UV 断点。"""
    dev = Path(dev)
    trace = {}
    A, H, P, F, *_ = geometry.calculate(data, o, trace)
    ids, line = trace['ids'], trace['line']
    start, n = len(P), len(p)
    require(np.array_equal(band != 0, np.arange(n) >= start)
            and np.array_equal(F, f[:len(F)])
            and np.array_equal(P[:, 6:]*o.get("uv_scale",1.), p[:start, 6:]), '保留区面序或 UV 已变更')
    with np.load(dev / 'A.npz', allow_pickle=False) as mesh:
        require(np.array_equal(mesh['p'], p[:, :3]) and np.array_equal(mesh['t'], f)
                and np.array_equal(mesh['ring'], ring), '最终 A.npz 与来源映射不一致')
    src = np.full((n, 3), -1, dtype=np.int32)
    weights = np.zeros((n, 3), dtype=np.float64)
    origin = np.full(n, 5, dtype=np.uint8)
    original = np.flatnonzero(ids < len(A))
    src[original, 0] = ids[original]
    weights[original, 0] = 1
    origin[original] = 0

    # split 的新增点来自跨线边。上沿因另用环形 UV 而复制，沿用切点的双端身份。
    cut = np.flatnonzero(ids >= len(A))
    copies = start + np.arange(len(line))
    # An existing open lower rim can supply original vertices directly.
    # Preserve their true GLB identities rather than inventing split edges.
    raw_rim = line < len(A)
    src[copies[raw_rim], 0] = line[raw_rim]
    weights[copies[raw_rim], 0] = 1.
    dest = np.r_[cut, copies[~raw_rim]]
    keys = np.r_[ids[cut], line[~raw_rim]] - len(A)
    require(np.all((keys >= 0) & (keys < len(trace['edges']))), '截线索引超出缓存')
    ends = trace['edges'][keys]
    zi, zj = trace['z'][ends].T
    t = zi / (zi - zj)
    require(np.all((t >= 0) & (t <= 1)), '截点插值非法')
    src[dest, :2] = ends
    weights[dest, :2] = np.c_[1 - t, t]
    origin[cut], origin[copies] = 1, 2
    origin[start + len(line):start + len(U)] = 3
    origin[ring] = 4
    # 显式记录接合前后差量，防止把源位置插值错当成已调整的中性位置。
    base = np.zeros((n, 3), dtype=np.float64)
    for col in (0, 1):
        rows = np.flatnonzero(src[:, col] >= 0)
        base[rows] += A[src[rows, col], :3] * weights[rows, col, None]
    require(np.allclose(base[:start], P[:, :3], atol=1e-9, rtol=1e-9)
            and np.allclose(base[copies], H[:len(line)], atol=1e-9, rtol=1e-9),
            '源点及截线的插值位置不符')
    delta = np.zeros_like(base)
    delta[origin <= 2] = p[origin <= 2, :3] - base[origin <= 2]

    # region 是工程保护范围，不推定源模具有明确的下巴语义分区。
    region = np.full(n, 2, dtype=np.uint8)
    original_moved=P[original,:6].copy()
    original_moved[:,:3]+=o['fit4'].get('translation',[0.,o['fit4']['dy'],0.])
    moved = np.max(np.abs(original_moved - p[original, :6]), axis=1) > 1e-10
    region[original] = moved.astype(np.uint8)
    region[ring] = 3
    fade = np.zeros(n, dtype=np.float32)
    fade[original] = 1
    jaw = original[moved]
    floor = geometry.height(P[jaw], o)
    top = .16 - .53 * P[jaw, 2]
    fade[jaw] = geometry.smooth((P[jaw, 1] - floor) / np.maximum(.035, top - floor))

    meta = dict(version=1, vertical_fit=o['fit4'],source_uv_scale=o.get('uv_scale',1.),
                local_basis='N3 pre-cut source, delta includes N5 registration; apply only once', sample=o.get('sample'), count=n, source_count=len(A),
                glb_sha256=hashlib.sha256(raw).hexdigest(), mesh_sha256=_sha(dev / 'A.npz'),
                source_table=_source_table(raw, len(A)),
                source_key='glb_sha256,node,mesh,primitive,src-first for first <= src < first+count',
                code_sha256={f: _sha(Path(__file__).with_name(f)) for f in
                             ('importer.py', 'geometry.py', 'bridge.py', 'provenance.py','neckshade.py','neckchannels.py','fit4.py','sleeve.py','fair.py','native_skin.py','quality.py','editor.py','longcut.py','cutplan.py','strand.py','lockgroups.py','throat.py','capture.py','anchor22.py','proportion23.py','nape23.py','native22.py','collar22.py','boundary20.py','fringe.py','hairclear21.py','physics24.py','neck16.py','neck20.py','seam21.py','d5.py','landmarks.py')},
                world_to_pre_cut_row_matrix=_world_transform(raw, data, A),
                transform=dict(auto=o.get('_auto'), **{k: o[k] for k in ('angles', 'scale', 'offset', 'kind')}),
                curve=dict(levels=o['levels'], slope=o['slope'], line=H.tolist(),nape=o.get('nape')),
                region=['protected_source_including_face', 'jaw_neck_transition', 'collar', 'body'],
                origin=['original', 'edge_cut', 'upper_edge_copy', 'back_fill', 'body', 'bridge'],
                delta='neutral = weighted pre-cut positions + delta, only for origin 0..2',
                jaw_fade='candidate attenuation for D jaw displacement only, not a skin weight',
                generated=_generated(o, H, U, p, start, line, ring))
    for file in ('nape.py','nape_art.py','posterior.py','flanks.py','roof.py','bald_band.py'):
        meta['code_sha256'][file]=_sha(Path(__file__).with_name(file))
    if o.get('capture')=='force':
        for file in ('capture.py','fringe.py','neck16.py','boundary20.py','neck20.py','diagnostic20.py','hair26.py','hairguard26.py','hairtone26.py','pose27.py','binocular27.py'):
            meta['code_sha256'][file]=_sha(Path(__file__).with_name(file))
        meta['capture']=dict(o['selection'],trimHair=o.get('trimHair',False),skinSeed=o.get('skinSeed'))
        meta['attachment']=trace.get('attachment')
        if not o['fit4'].get('nativeSurface'):
            meta['generated']['rule']='Selected source, adaptive lower collar and native UV interface'
            meta['generated']['rigidRows']=dict(first=int(o['native_band']['upper_copy'][-1])+1,rows=6,width=len(H))
    np.savez_compressed(dev / 'vertex_map.npz', src=src, weights=weights, origin=origin,
                        region=region, delta=delta, jaw_fade=fade)
    meta['map_sha256'] = _sha(dev / 'vertex_map.npz')
    (dev / 'vertex_map.json').write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


