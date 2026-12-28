"""D2.4 / R1 | Local crown-aware retarget of existing HS2 hair weights.
Head-local +Y up, +Z forward. Slots are from the validated b_09 skeleton.
The 16-channel palette and its 4 influences per vertex remain unchanged.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

ROOT = 15

def _smooth(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)

def _gap(v,tri,limit=.016):
    """Conservative clearance in head widths, including large face triangles."""
    if not len(v) or not len(tri): return np.full(len(v),np.inf)
    near = (tri.min(1) <= v.max(0)+.15).all(1) & (tri.max(1) >= v.min(0)-.15).all(1)
    work = tri[near]
    if not len(work):return np.full(len(v),np.inf)
    samples = [work.reshape(-1,3)]
    for _ in range(10):
        long = (np.linalg.norm(work-np.roll(work,1,axis=1),axis=2)>limit).any(1)
        if not long.any():break
        if long.sum()>500000:raise ValueError("头部三角面尺度异常，请排除身体和衣物再计算头发权重")
        a,b,c = work[long].transpose(1,0,2)
        ab,bc,ca=(a+b)*.5,(b+c)*.5,(c+a)*.5
        samples.extend((ab,bc,ca))
        work = np.concatenate([np.stack(t,1) for t in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
    else:raise ValueError("头部面片跨度过大，请检查单位和顶点")
    # Every true closest point lies at most 'limit' from a sample.
    return np.maximum(0.,cKDTree(np.concatenate(samples)).query(v)[0]-limit)

def _graph(f,v):
    a=f.ravel(); b=np.roll(f,-1,axis=1).ravel()
    ok=a!=b
    a,b=a[ok],b[ok]
    g=csr_matrix((np.ones(len(a)),(a,b)),shape=(len(v),)*2)
    g=g.maximum(g.T).tocsr()
    e,j=g.nonzero()
    lengths=np.linalg.norm(v[e]-v[j],axis=1)
    g.data=1./np.maximum(lengths,np.median(lengths)*.5+1.e-9)
    return g,e,j

def refine(p,t,w,i,head,head_tri,*,crown=None,hold=.5,strength=1.):
    """Return (w, i, JSON stats). crown optionally sets a manual local Z threshold."""
    p,t,w,i,head,head_tri=map(np.asarray,(p,t,w,i,head,head_tri))
    if (min(len(p),len(t),len(head_tri))==0 or w.shape!=i.shape or w.shape!=(len(p),4)
        or np.min(i)<0 or np.max(i)>ROOT or not np.allclose(w.sum(1),1,atol=1e-5)
        or np.min(w)<0 or not np.isfinite(p).all() or not np.isfinite(head).all()):
        raise ValueError("请确认头部选区，且发网格使用原生 09 后发骨架与有效四权重")
    skin=head[np.unique(head_tri)]
    lo,hi=np.quantile(skin[:,0],[.01,.99])
    scale=hi-lo
    if scale<=1.e-10:raise ValueError("面部宽度异常，请检查头模朝向或重新选择头部")
    ref=np.array([.5*(lo+hi),np.quantile(skin[:,1],.01),np.median(skin[:,2])])
    local=(p-ref)/scale
    # Collapse coincident UV split vertices only for solving. No mesh or UV edits.
    _,pick,idx=np.unique(np.rint(local*1.e6),axis=0,return_index=True,return_inverse=True)
    idx=idx.ravel()
    v=local[pick]
    x,y,z=v.T
    middle=abs(x)<.2
    if crown is None:
        if middle.sum()<3:raise ValueError("无法定位颅顶，请指定颅顶冠状面的局部 Z 位置")
        top=middle&(y>=np.quantile(y[middle],.975))
        plane=np.median(z[top])
    else:
        plane=float(crown-ref[2])/scale
        if not np.isfinite(plane):raise ValueError("颅顶冠状面的局部 Z 位置无效")
    seam=cKDTree((skin-ref)/scale).query(v)[0]<1.5e-6
    palette=np.zeros((len(v),16))
    np.add.at(palette,(np.arange(len(pick))[:,None],i[pick]),w[pick])
    previous=palette.copy()
    old=np.clip(1.-palette[:,ROOT],0,1.)
    g,ea,eb=_graph(idx[t],v)
    # Crown is only a front/rear classifier. Preserve the existing back weighting.
    # In front, exclude roots and hair near forehead, cheeks and neck.
    front=_smooth((z-plane)/.105)
    down=_smooth((.48-y)/.70)
    area=(front>0)&(down>0)
    gap=np.zeros(len(v))
    gap[area]=_gap(v[area],(head[head_tri]-ref)/scale)
    clear=_smooth((gap-.013)/.088)
    free=area&~seam&(clear>0)
    # Connected vertical extent rejects loose specks. Retain the 09 front/side
    # chains and the original proximal/distal blend wherever they already move.
    length=np.zeros(len(v))
    if free.any():
        k,cc=connected_components(g[free,:][:,free],directed=False)
        low=np.full(k,np.inf); high=-low
        np.minimum.at(low,cc,y[free]);np.maximum.at(high,cc,y[free])
        length[free]=high[cc]-low[cc]
    flow=clear*_smooth((length-.045)/.115)
    wanted=np.maximum(old,np.clip(down*strength,0,1)*_smooth((.61-y-.25*(hold-.5))/.14))*flow
    amp=old+(wanted-old)*front
    amp[seam]=0.
    fallback=(old<1.e-7)&(amp>0)
    scaled=(old>=1.e-7)
    palette[scaled,:ROOT]*=(amp[scaled]/old[scaled])[:,None]
    palette[~scaled,:ROOT]=0
    palette[:,ROOT]=1.-amp
    for side,main,tip in ((x<0,11,10),(x>=0,2,1)):
        active=side&fallback
        blend=_smooth((.045-y[active])/.46)
        palette[active,main]=amp[active]*(1.-blend)
        palette[active,tip]=amp[active]*blend
    # Smooth only in a narrow set of free front vertices: bounded local
    # squared-Laplacian energy with positional fidelity and hard pins.
    # This is a projected iteration, not a full volumetric BBW solve.
    eligible=area&~seam&(amp>0)&(flow>0)
    delta=np.max(abs(palette-previous),1)>1.e-6
    variable=eligible&((g@delta.astype(float)>0)|delta)
    if variable.any():
        val=np.asarray(g.sum(axis=1)).ravel()
        lap=diags((val>0)*1.)-diags(1./np.maximum(val,1.e-9))@g
        rows=np.flatnonzero(variable|(g@variable.astype(float)>0))
        L=lap[rows]; A=L[:,variable]
        bound=np.asarray(abs(L).sum(axis=1)).max()*np.asarray(abs(A).sum(axis=0)).max()
        step=1./(1.+1.7*bound)
        target=palette[variable].copy()
        for _ in range(18):
            smooth=A.T@(L@palette)
            temp=np.maximum(0.,palette[variable]-step*(palette[variable]-target+1.7*smooth))
            palette[variable]=temp/temp.sum(1,keepdims=True)
        # Short or stiff hair can bunch up at fixed/free boundaries. Additional
        # graph diffusion is used only when the revised front is rougher overall.
        mask=(z[ea]>=plane)&(z[eb]>=plane)
        def energy(q):
            return np.sum(np.square(q[ea[mask],ROOT]-q[eb[mask],ROOT]))
        if energy(palette)>energy(previous):
            ring=g[variable]
            for _ in range(4):
                palette[variable]=.6*palette[variable]+.4*(ring@palette)/val[variable,None]
    active=delta|variable|seam
    W,I=w.copy(),i.copy()
    which=active[idx]
    take=palette[idx[which]]
    ids=np.argsort(-take,axis=1,kind="stable")[:,:4]
    weights=np.take_along_axis(take,ids,axis=1)
    W[which]=weights/weights.sum(1,keepdims=True)
    I[which]=ids
    before=1.-(w*(i==ROOT)).sum(1)
    after=1.-(W*(I==ROOT)).sum(1)
    assert np.allclose(W.sum(1),1.,atol=1.e-6) and np.min(W)>=0
    assert np.max(np.abs(after[seam[idx]]),initial=0.)<1.e-6
    assert np.allclose(after,after[pick][idx],atol=1.e-6), "UV 接缝处的初始根骨权重不一致，请先焊接同位点权重"
    front_free=(free&(flow>.9)&(z>=plane+.105)&(down>.45))[idx]
    metrics=dict(width=float(scale),crownZ=float(plane*scale+ref[2]),anchorHeight=float(.48*scale+ref[1]),
                 vertices=len(p),sharedFixed=int(seam[idx].sum()),weldedVertices=len(v),
                 movingBefore=int((before>.001).sum()),movingAfter=int((after>.001).sum()),
                 released=int(((before<1.e-6)&(after>.001)).sum()),pinned=int(((before>.001)&(after<1.e-6)).sum()),
                 rearMotionChanges=int(((z[idx]<plane)&(abs(after-before)>1.e-6)).sum()),
                 freeFront=int(front_free.sum()),freeFrontMoving=int((front_free&(after>.01)).sum()),
                 freeFrontFloor=float(after[front_free].min()) if front_free.any() else None,
                 maxWeightSumError=float(np.max(np.abs(W.sum(1)-1))),
                 maxEdgeAmplitudeBefore=float(np.max(abs(before[pick][ea]-before[pick][eb]))),
                 maxEdgeAmplitudeAfter=float(np.max(abs(after[pick][ea]-after[pick][eb]))))
    return W,I,metrics

