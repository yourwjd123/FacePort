"""Geometry-driven cut proposals, separate from applying a user's authored curve."""
import numpy as np
from geometry import R, transform, angle, around, height, prepare, require

TAU = 2*np.pi

def radius(p):
    return np.hypot(p[:,0],p[:,2]+.045)

def proposal(data, original, mode):
    """Propose once on explicit request. Subsequent edits pass directly to result()."""
    o = dict(original)
    if mode == 'default':
        return o
    A, f, T, tags = data[:4]
    A = transform(A,o)
    mask,_,_=data[4] if len(data)>4 else prepare(data,o)
    fs = f[~mask]
    signed = A[:,1]-height(A,o)
    rad = radius(A)
    r = np.median(radius(R))
    # Estimate characteristic scale from vertices around the proposed cut.
    region = np.unique(fs[np.min(abs(signed[fs]),axis=1)<.24*r])
    local = rad[region]
    local = local[(local>.52*r)&(local<1.42*r)]
    require(len(local)>0,'裁线附近没有可识别的颈部，请先手动调整裁线和位置')
    radius0 = float(np.clip(np.median(local),.8*r,1.2*r))
    levels = np.asarray(o['levels'],float)
    meta = dict(mode=mode,radius=radius0,base=levels.tolist())
    if mode == 'lower':
        delta = np.full(len(levels),.15*radius0)
    elif mode == 'adaptive':
        delta = choose(A,fs,signed,radius0,o,meta)
    else:
        raise ValueError('未知裁切方案')
    o['levels'] = (levels-delta).tolist()
    meta['drop'] = delta.tolist()
    o['cut_meta'] = meta
    return o

def choose(A,faces,signed,r,o,meta):
    count = len(o['levels'])
    axis = np.arange(count)*TAU/count
    step = TAU/count
    offsets = r*np.linspace(0,.32,9)
    rows = faces[(signed[faces].min(1)<0)&(signed[faces].max(1)>-offsets[-1])]
    edges = np.unique(np.sort(np.stack([rows,np.roll(rows,-1,axis=1)],axis=2).reshape(-1,2),axis=1),axis=0)
    # Ambiguous or missing arcs are expensive. Score true edge crossings, not
    # screen projections. Each sector votes once regardless of tessellation.
    cost = np.full((count,len(offsets)),np.inf)
    ref = around(R,axis,R)
    nominal = radius(ref)
    for k,drop in enumerate(offsets):
        d = signed+drop
        i,j = edges[(d[edges[:,0]]>=0)!=(d[edges[:,1]]>=0)].T
        if not len(i):continue
        a = A[i]+(A[j]-A[i])*(d[i]/(d[i]-d[j]))[:,None]
        rho = radius(a)
        theta = angle(a)
        outward = np.sin(theta)*a[:,3]+np.cos(theta)*a[:,5]
        valid = (rho>.43*r)&(rho<1.53*r)&(outward>.15)
        for s,q in enumerate(axis):
            diff = (theta-q+np.pi)%TAU-np.pi
            sel = valid & (abs(diff)<step*.65)
            if sel.sum()<2:continue
            rad = rho[sel]
            lo,mid,hi = np.quantile(rad,[.12,.5,.88])
            # Seek a near-vertical neck wall away from flared shoulders and jaw.
            err = abs(mid-nominal[s])/r
            scatter = (hi-lo)/r
            tilt = np.median(abs(a[sel,4]))
            holes = 1-len(np.unique(np.floor(6*(diff[sel]/step+.65)/1.3)))/6
            compression = max(0., (ref[s,1]-np.median(a[sel,1]))/r)
            cost[s,k] = (1.8*err+1.7*scatter+.65*tilt+.35*holes+
                         .20*compression+.18*((drop/r-.16)/.16)**2)
    good = np.isfinite(cost).any(1)
    # Only the initial height proposal may use four or five sectors. A real
    # connected anterior arc and both flanks are still required by guide().
    anterior=(o.get('kind')=='hair' and o.get('nape',{}).get('mode','auto')!='off'
              and good.sum()>=4 and good[0] and good[1] and good[-1])
    require(good.sum()>=count//2 or anterior,'颈部可用截面太少，请将裁线移到前颈和双侧仍有连续皮肤的位置。')
    # Missing sectors under hair inherit neighbouring decisions, with a bias
    # toward the authored height. Optimise the cyclic sequence including 11->0.
    cost[~good] = .055*(offsets/r/.16)**2
    cost[~np.isfinite(cost)] = 5.
    transition = .024*(np.arange(len(offsets))[:,None]-np.arange(len(offsets)))**2
    best = np.inf
    for first in range(len(offsets)):
        value = np.full(len(offsets),np.inf)
        value[first] = cost[0,first]
        parent = []
        for row in cost[1:]:
            cand = value[:,None]+transition
            parent.append(cand.argmin(0))
            value = cand.min(0)+row
        value += transition[:,first]
        if value.min()<best:
            best = value.min()
            ids = [int(value.argmin())]
            for link in reversed(parent):ids.append(int(link[ids[-1]]))
            selected = offsets[ids[::-1]]
    meta.update(coverage=good.tolist(),step=(offsets[1]-offsets[0]).item(),
                method='cyclic_section_v1',raw_drop=selected.tolist())
    return .6*selected+.2*(np.roll(selected,-1)+np.roll(selected,1))
