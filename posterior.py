"""Large posterior cut. The native rim and the front surface are immutable.
Join real side edges, not just the two isolated endpoints of the front arc.
"""
import numpy as np
from scipy.spatial import cKDTree
from geometry import angle, normals, require, smooth, unit
from nape import SCALE, TAU, target, radius, xyz, options
from longcut import _covered,_edge_counts,_surface

def flank_edges(p,f,start,U,n):
    skin=p[:start,:3]
    _,orig,ix=np.unique(skin.round(6),axis=0,return_index=True,return_inverse=True)
    edges,c=_edge_counts(ix.ravel()[f[(f<start).all(1)]])
    adj={}
    for i,j in edges[c==1]:
        adj.setdefault(i,[]).append(j)
        adj.setdefault(j,[]).append(i)
    d,match=cKDTree(skin[orig]).query(U)
    require((d[:n]<1.e-5).all() and (d[n:]>1.e-5).all()
            and all(j in adj.get(i,()) for i,j in zip(match[:n-1],match[1:n])),
            '前颈不是连续单层皮肤，请调节左右裁线，避开衣领和多层发片。')
    used=set(match[:n])
    def side(i,sign):
        path=[match[i]]
        y=skin[orig[path[0]],1]
        while len(path)<len(adj):
            nxt=[j for j in adj.get(path[-1],()) if j not in used]
            if len(nxt)!=1:break
            j=nxt[0];v=skin[orig[j]]
            if (v[0]*sign<.42*SCALE or not .54*SCALE<radius(v[None])[0]<1.42*SCALE
                    or v[1]-y<-.025*SCALE or v[1]-y>1.18*SCALE):break
            path.append(j);used.add(j)
            if v[1]-y>=.88*SCALE:break
        return orig[path]
    return side(n-1,1),side(0,-1)

def chart(v,plane):
    x,y,z=v.T
    return np.c_[angle(v),radius(v),y-x*plane[0]-z*plane[1]-plane[2]]

def surface(p,start,U,gap,left,right,plane,ctrl,H,locks,alpha,diag,adjust):
    L=chart(p[left,:3],plane);J=chart(p[right,:3],plane)
    d,e=L[-1],J[-1]
    require(0<d[0]<np.pi<e[0]<TAU and .45<e[0]-d[0]<4.7,
            '侧颈边缘偏离头部，检查朝向并将后发标为发束。')
    bottom=chart(U[gap],plane)
    require((np.diff(bottom[:,0])>0).all(),'两侧颈圈有折返，请微调局部高度。')
    t=np.linspace(0,1,max(12,int(np.ceil((e[0]-d[0])/.075)))+1)[1:-1]
    theta=d[0]+(e[0]-d[0])*t
    ramp=smooth(np.minimum(t,1-t)*4)
    roof=d[2]+(e[2]-d[2])*t
    roof+=ramp*np.maximum(0,.62*SCALE-roof)
    # Cross-section estimate from visible skin and native body, with smooth
    # side constraints. The user-edited guide applies above the fixed socket.
    goal=target(theta,H,ctrl)
    rad=(1-ramp)*(d[1]+(e[1]-d[1])*t)+ramp*goal
    top=np.c_[theta,rad,roof]
    moved=None
    if adjust:
        from roof import adapt
        candidate=adapt(top,d,e,plane,locks,SCALE,alpha)
        if not np.array_equal(candidate,top):
            moved=np.max(np.abs(candidate-top),axis=0)[1:]/SCALE
            top=candidate
    border=np.vstack([bottom,J[1:],top[::-1],L[:0:-1]])
    src=np.r_[start+gap,right[1:],left[:0:-1]]
    stop=len(gap)+len(right)-1
    linked=np.r_[np.arange(stop),np.arange(stop+len(top),len(border))]
    try:
        q,tri=_surface(border,SCALE)
    except ValueError:
        q,tri=_surface(border,SCALE,enforce_clearance=True)
    # Interpolate a screened radial field in the unrolled chart. The seam
    # copies are constrained to their exact original coordinates and frames.
    i=np.arange(len(border),len(q));phi=q[i,0]
    base=np.interp(phi,bottom[:,0],bottom[:,1])
    rise=(q[i,2]-np.interp(phi,bottom[:,0],bottom[:,2]))/SCALE
    loft=base+(target(phi,H,ctrl)-base)*smooth(rise/.56)
    weight=smooth(np.minimum(phi-bottom[0,0],bottom[-1,0]-phi)/.48)
    q[i,1]=weight*loft+(1-weight)*q[i,1]
    v=xyz(q[:,0],q[:,1],q[:,2]);v[:,1]+=v[:,0]*plane[0]+v[:,2]*plane[1]+plane[2]
    v[linked]=p[src,:3]
    edge=v[stop-1:stop+len(top)+1]
    probes=np.vstack([edge[1:-1],(edge[1:]+edge[:-1])*.5])
    if not _covered(probes,locks,SCALE,alpha):
        from roof import _Curtain
        misses=probes[~_Curtain(locks,SCALE,alpha,probes).visible(probes)]
        if len(misses) and ('uncovered' not in diag or len(misses)<len(diag['uncovered'])):
            diag['uncovered']=misses.tolist()
        raise ValueError('发束未遮住重建上沿，请在俯视图定位缺口，检查发束分色或微调两侧裁线。')
    normal=normals(v,tri);normal[linked]=p[src,3:6]
    a,b,c=v[tri].transpose(1,0,2)
    fn=np.cross(b-a,c-a)
    agreement=(unit(fn)*normal[tri].mean(1)).sum(1)
    require(np.min(agreement)>0 and np.linalg.norm(fn,axis=1).min()>1.e-13 and
            np.min(np.linalg.norm(normal,axis=1))>.8,
            '重建区域发生局部反折，请减小偏移或调整侧颈涂选。')
    uv0=p[start:start+len(U),6:8]
    center=np.linalg.lstsq(np.c_[2*uv0,np.ones(len(U))],(uv0**2).sum(1),rcond=None)[0][:2]
    size=np.median(np.linalg.norm(uv0-center,axis=1))
    # Texture space above the native band, outside the imported UV islands.
    base=np.interp(q[:,0],bottom[:,0],bottom[:,2])
    w=(q[:,2]-base)/max((q[:,2]-base).max(),1.e-8)
    uv=center+np.c_[np.sin(q[:,0]),np.cos(q[:,0])]*(size*(1+.20*w[:,None]))
    uv[:len(gap)]=uv0[gap]
    a,b,c=uv[tri].transpose(1,0,2)
    ab,ac=b-a,c-a
    require(np.all(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]>0),
            '后颈贴图在侧面发生折叠，请微调左右裁线。')
    require(uv[:,1].min()>p[:start,7].max() and uv.max()<1 and uv.min()>0,
            '贴图空间不足，请校正裁线。')
    return np.c_[v,normal,uv],tri,src,linked,len(probes),len(top)+1,moved

def rebuild(p,f,r,band,U,locks,o,trace):
    start=int(np.flatnonzero(band)[0])
    H=np.asarray(trace['nape']['source'])
    ctrl=options(o.get('nape',{}))
    n=len(H);gap=np.r_[np.arange(n-1,len(U)),0]
    left,right=flank_edges(p,f,start,U,n)
    rim=p[r,:3]
    plane=np.linalg.lstsq(np.c_[rim[:,0],rim[:,2],np.ones(len(rim))],rim[:,1],rcond=None)[0]
    def flank(ids,span):
        a=chart(p[ids,:3],plane)
        good=np.flatnonzero((a[:,2]-a[0,2]>.11*SCALE)&(p[ids,1]-p[ids[0],1]>=.22*SCALE))
        require(len(good)>0 and len(ids)>=3,
                '侧颈连续皮肤过短，请略微下移两侧裁线，并检查皮肤与头发分色。')
        index=good[np.argmin(abs(p[ids[good],1]-p[ids[0],1]-span*SCALE))]
        return ids[:max(2,index)+1]
    failed=[]
    diag=trace['nape']
    seen=set()
    spans=(.84,.71,.60,.48,.39,.30)
    options_to_try=[(False,s) for s in spans]
    if not trace.get('defer_roof'):
        options_to_try.extend((True,s) for s in spans)
    for adjust,span in options_to_try:
        if adjust and 'uncovered' not in diag:continue
        try:
            a,b=flank(left,span),flank(right,span)
            pair=(len(a),len(b),adjust)
            if pair in seen:continue
            seen.add(pair)
            new,t,src,copies,count,open_edges,moved=surface(
                p,start,U,gap,a,b,plane,ctrl,H,locks,trace.get('hair_alpha'),diag,adjust)
            break
        except ValueError as exc:failed.append(str(exc))
    else:
        raise ValueError(max(failed,key=failed.count))
    diag.pop('uncovered',None)
    if moved is not None:
        diag['recovery']=dict(method='roof',changedFaces=0,coveredSamples=count,
                              maxInset=float(moved[0]),maxHeight=float(moved[1]))
    require(len(p)+len(new)<200000 and np.isfinite(new).all(),'后颈重建超出顶点限制或数据异常。')
    trace['rear_patch']=dict(method='posterior_reconstruction_v2',firstFace=len(f),faceCount=len(t),
        firstVertex=len(p),vertexCount=len(new),missingEdges=len(gap)-1,
        copyOf=src.tolist(),copies=(len(p)+copies).tolist(),topOpenEdges=open_edges,
        sides=[len(a)-1,len(b)-1],coveredNeutralSamples=count,arc=trace['nape']['arc'],
        gap=trace['nape']['gap'],options=ctrl)
    if 'recovery' in diag:
        trace['rear_patch']['recovery']=diag['recovery']
    return np.vstack((p,new)),np.vstack((f,t+len(p))),r,np.r_[band,np.ones(len(new))],U

