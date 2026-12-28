"""Choose structural attachment without editing the capture or its UV topology."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from geometry import R, require, angle, sample

RAD = .5 * np.ptp(R[:, 0])
AGAIN = '请重新点选裁线上方的正面颈部皮肤，或恢复自动选择。'


def context(mask, options, atlas):
    seed = options.get('skinSeed')
    if seed is not None:
        require(type(seed) is int and 0 <= seed < len(mask), '指定的皮肤面已失效。' + AGAIN)
        require(not mask[seed], '指定的皮肤面属于发束。' + AGAIN)
        seed -= int(mask[:seed].sum())
    return dict(seed=seed, atlas=atlas)


def _sheet(p, f):
    """Temporary edge adjacency across UV splits without point contacts.
    An edge with more than two incident faces is a junction, not evidence
    that an attached prop belongs to the same sheet as the neck.
    """
    ids, dense = np.unique(f, return_inverse=True)
    require(len(ids) < 200000, '截取后头部超过 20 万顶点，请减面或调整头发分组。')
    dense = dense.reshape(f.shape)
    weld = np.unique(p[ids, :3].round(6), axis=0, return_inverse=True)[1].ravel()
    a = weld[dense].astype(np.int64)
    b = np.roll(a, -1, axis=1)
    key = (np.minimum(a,b)*len(ids) + np.maximum(a,b)).ravel()
    order = np.argsort(key)
    keys = key[order]
    begin = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    count = np.diff(np.r_[begin, len(keys)])
    pair = begin[count == 2]
    left, right = order[pair]//3, order[pair+1]//3
    adj = coo_matrix((np.ones(len(pair),np.uint8), (left,right)), shape=(len(f),)*2)
    _, labels = connected_components(adj, directed=False)
    outer = order[begin[count == 1]]
    i, k = np.divmod(outer, 3)
    rim = np.stack((f[i,k],f[i,(k+1)%3]),axis=1)
    return ids, dense, labels, (left,right), rim, i


def _proximity(p, f, links, seed_rows):
    left, right = links
    centers = p[f, :3].mean(1)
    lengths = np.linalg.norm(centers[left] - centers[right], axis=1)
    graph = coo_matrix((lengths,(left,right)), shape=(len(f),)*2).tocsr()
    distance = dijkstra(graph, directed=False, indices=seed_rows, min_only=True)
    result = np.full(len(p), np.inf)
    np.minimum.at(result, f.ravel(), np.repeat(distance,3))
    return result


def _colour(p, ids, atlas):
    if atlas is None or not len(ids):
        return None
    rgb = sample(atlas,p[ids,6:8])[:,:3].astype(float)
    return np.median(rgb,axis=0)


def _match(rgb, tone):
    if rgb is None or tone is None:
        return 0.
    # Compare against this head's appearance, independent of skin tone.
    def chroma(c):
        return (c+8)/(c.sum()+24)
    return float(np.linalg.norm(chroma(rgb)-chroma(tone)) + .12*abs(np.log((rgb.mean()+8)/(tone.mean()+8))))


def choose(p, faces, owners, edges, crossing, options, trace, nsource, nwhole):
    """Find the strongest anterior support on a retained skin sheet.

    A seed restricts the sheet, then resolves nested loops by surface
    distance and local colour. Without a seed prefer a sheet that extends
    into the face. Only the body connection depends on this choice.
    """
    from capture import boundary
    ids, dense, lab, links, rim, rim_rows = _sheet(p,faces)
    seed = options['seed']
    texture = options['atlas']
    distance = None
    tone = None
    if seed is not None:
        rows = np.flatnonzero(owners == seed)
        require(len(rows), '指定的皮肤面已被裁掉。' + AGAIN)
        target = int(lab[rows[0]])
        distance = _proximity(p, faces, links, rows)
        tone = _colour(p,faces[rows].ravel(),texture)
    else:
        target = None
        x,y,z = p[ids,:3].T
        ref = ids[(abs(x)<.74*RAD)&(z>R[:,2].max()+.5*RAD)&(y>np.median(R[:,1])+.6*RAD)]
        if len(ref) > 20:
            tone = _colour(p,ref,texture)
    # Whole faces precede one or two clipped faces per crossing.
    comp = lab[nwhole + np.searchsorted(owners[nwhole:], crossing)]
    bounds = np.full((int(lab.max())+1,3), np.inf)
    maxima = -bounds.copy()
    support=np.full(len(bounds),np.inf)
    peak=-support.copy()
    from capture import SLOPE
    for i in range(3):
        xyz = p[faces[:,i],:3]
        np.minimum.at(bounds, lab, xyz)
        np.maximum.at(maxima, lab, xyz)
        level=xyz[:,1]+SLOPE*xyz[:,2]
        np.minimum.at(support,lab,level)
        np.maximum.at(peak,lab,level)
    extent = (maxima-bounds)/RAD
    # A tilted collar looks tall in world Y. Measure rise perpendicular
    # to the native slope and give more weight to continuity into the head.
    extent[:,1]=(peak-support)/RAD
    size = np.minimum(extent/[1.5, 2., 1.], 1.) @ [.2,.6,.2]
    viable = (extent[:,1]>.50)&(extent[:,0]>.52)&(extent[:,2]>.45)
    def preference(section):
        if distance is None:
            return 0.
        cost = _match(_colour(p,section,texture),tone)
        return -3.*np.min(distance[section])/RAD - 2.*cost

    def candidates(edge_list, components, native=False):
        if not len(components):
            return []
        scores=[]
        # Group before walking so a touching necklace cannot split a
        # continuous skin arc into several unrelated walks.
        order = np.argsort(components, kind='stable')
        cut = np.flatnonzero(np.diff(components[order]))+1
        for group in np.split(order,cut):
            index = int(components[group[0]])
            if len(group)<3 or (target is not None and index != target):
                continue
            if not viable[index]:
                continue
            try:
                line,paths,closed = boundary(p,edge_list[group],preference if distance is not None else None)
            except ValueError:
                continue
            v=p[line,:3]
            q=np.unwrap(angle(v))
            span=2.*np.pi if closed else q[-1]-q[0]
            rho=np.hypot(v[:,0],v[:,2]+.045)/RAD
            radial=float(np.median(rho))
            if native:
                # A hole near the eye, crown, or mouth is not a lower rim.
                near=(np.median(v[:,1])-bounds[index,1])/RAD
                if not (.38<radial<1.72 and near<1.1 and span>1.4):
                    continue
                if np.ptp(v[:,1])>1.65*RAD:
                    continue
            colour=_match(_colour(p,line,texture),tone)
            score=4.*size[index]+span/(2.*np.pi)-.75*abs(radial-1.)-1.4*colour
            if distance is not None:
                score+=preference(line)
            scores.append((score,index,(line,paths,closed),'rim' if native else 'cut'))
        return scores

    found = candidates(edges,comp)
    # A head-only asset may not intersect the cut at all, even though its
    # natural lower rim provides a better boundary than a separate collar.
    if not found or (target is None and max(size[item[1]] for item in found)<.88):
        original = (rim < nsource).all(1)
        level=p[rim,1]+SLOPE*p[rim,2]
        original &= level.max(1)<support[lab[rim_rows]]+.95*RAD
        found.extend(candidates(rim[original],lab[rim_rows[original]],True))
    if not found:
        if target is not None:
            raise ValueError('所选片层没有连到可用的前颈边界。' + AGAIN)
        raise ValueError('找不到足够连续的前颈边界。请点选主体皮肤，或将裁线调至下巴与衣领之间。')
    _, component, result, mode=max(found,key=lambda item:item[0])
    line, paths, closed = result
    if trace is not None:
        main = lab==component
        on_body = np.zeros(len(ids),bool)
        on_body[dense[main].ravel()] = True
        trace['mainFaces'] = main
        trace['mainVertices'] = on_body
        trace['attachment']=dict(mode=mode, manual=seed is not None, closed=bool(closed),
                                 componentFaces=int(main.sum()), otherFaces=int((~main).sum()),
                                 realVertices=len(line), candidates=len(found))
    return line, paths, closed


def compress(shorten, S, F, U, move, fit, trace):
    """Keep detached props rigid when possible.

    On a low cut, preserving a straddling fragment independently can split
    a welded UV junction or introduce a new physical overlap. Only in that
    case use the same monotone lower-neck field on the fixed layers, as in
    M1.6. The separate dynamic hair stream is never part of this pass.
    """
    from neck20 import crossings
    from capture import SLOPE, LEVEL
    main = trace.get('mainVertices')
    if main is None or main.all():
        return shorten(S,F,U,len(trace['line']),move,fit)
    selected = trace['mainFaces']
    points = S[main]
    compact = np.cumsum(main)-1
    faces = compact[F[selected]]
    rim = U.copy()
    changed = np.zeros(len(S),bool)
    changed[main] = shorten(points,faces,rim,len(trace['line']),move,fit)
    if changed.any():
        low = S[:,1]+SLOPE*(S[:,2]+.045) < LEVEL+.4*RAD
        low |= changed
        outside = ~selected & low[F].any(1)
        if outside.any():
            # Check temporary weld identities as well as actual indices.
            # A UV copy on another sheet must not drift from its twin.
            xy = np.unique(S[:,:3].round(6),axis=0,return_inverse=True)[1].ravel()
            shared = np.isin(xy[F[outside]],xy[changed]).any()
            if not shared:
                trial = S.copy()
                trial[main] = points
                hits = crossings(trial,F,outside)
                conflict = any(j>=len(F) or selected[i]!=selected[j] for i,j in hits)
            if shared or conflict:
                fit['sharedCompression'] = 'junction' if shared else 'contact'
                return shorten(S,F,U,len(trace['line']),move,fit)
            # In UV splits, exact duplicates may have different normals.
            # Keep the pre-separation search chart for tie breaking, so that
            # releasing an unrelated prop cannot change a skin tangent.
            chart=S.copy()
            try:
                shorten(chart,F,U.copy(),len(trace['line']),move,{})
                trace['tangentChart']=chart[:,:3]
            except ValueError:
                pass
    S[main] = points
    U[:] = rim
    return changed
