"""N3: adapt only a connected strip of neck skin. No changes to the mesh."""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from geometry import smooth, angle, require

def _weights(P,F,U,ring,eligible,bald=False):
    # Join spatial duplicates only locally for distance propagation; no UV or vertex IDs change.
    width=np.median(np.linalg.norm(ring[:,[0,2]]-np.median(ring[:,[0,2]],0),axis=1))
    tol=max(width*2.5e-5,1e-7)
    D,near=cKDTree(U).query(P)
    seeds=D<tol
    require(seeds.sum()>=3,'未找到可靠的颈部交界，请把裁线移入连续颈部')
    idx=np.unique(np.rint(P/(tol*.2)).astype(np.int64),axis=0,return_inverse=True)[1].ravel()
    ix=idx[F]
    edges=np.unique(np.sort(np.stack([ix.ravel(),np.roll(ix,1,axis=1).ravel()],axis=1)),axis=0)
    q=np.empty((idx.max()+1,3));q[idx]=P
    links=np.linalg.norm(q[edges[:,0]]-q[edges[:,1]],axis=1)
    active=np.zeros(len(q),bool);active[idx[seeds|eligible]]=True
    keep=(links>0)&active[edges].all(1)&(links<width*.65)
    G=coo_matrix((links[keep],edges[keep].T),shape=(len(q),len(q))).tocsr()
    span=np.median(cKDTree(ring).query(U)[0])
    reach=np.clip(3*span,width*.45,width*.56)
    plateau=.08*width
    if bald:
        # A closed source can carry a longer fade. Stop before the first
        # protected triangle, especially where the jaw meets a high cut.
        # Use the same connected surface metric for diffuse and occlusion.
        reach=max(reach,.60*width)
        plateau=.05*width
        limit=np.full(len(P),reach)
        boundary=np.unique(ix[~eligible[F].all(1)])
        boundary=boundary[active[boundary]]
        if len(boundary):
            stop=dijkstra(G,directed=False,indices=boundary,min_only=True,limit=reach)[idx]
            limit=np.minimum(limit,stop)
    dist=dijkstra(G,directed=False,indices=np.unique(idx[seeds]),min_only=True,limit=reach)[idx]
    if bald:
        support=np.maximum(2*plateau,np.minimum(reach,dist+limit))
        w=(1-smooth((dist-plateau)/(support-plateau)))*(seeds|eligible)
    else:
        w=(1-smooth((dist-plateau)/(reach-plateau)))*(seeds|eligible)
    return w,dict(radius=float(width),reach=float(reach),plateau=float(plateau),seed_count=int(seeds.sum()),used_vertices=int((w>0).sum()))

def _paint(uv,F,eligible,w,L):
    # Do not alter any texel used by a protected triangle, including shared UV islands.
    q=uv*L-.5
    pix=np.rint(q).astype(np.int32)
    active=eligible[F].all(1)&(w[F].max(1)>0)
    guard=np.zeros((L,L),np.uint8)
    for tri in pix[F[~active]]:cv2.fillConvexPoly(guard,tri,1)
    guard=cv2.dilate(guard,np.ones((5,5),np.uint8))>0
    # Interpolate distances per texel rather than assigning one constant per triangle.
    mask=np.zeros((L,L),np.float32)
    for t in F[active]:
        a,b,c=q[t];ab=b-a;ac=c-a
        den=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(den)<1.e-7:continue
        x0,y0=np.maximum(np.ceil(q[t].min(0)).astype(int),0)
        x1,y1=np.minimum(np.floor(q[t].max(0)).astype(int),L-1)
        if x1<x0 or y1<y0:continue
        if (x1-x0+1)*(y1-y0+1)>L*L*.04:continue
        y,x=np.ogrid[y0:y1+1,x0:x1+1]
        v=((x-a[0])*ac[1]-(y-a[1])*ac[0])/den
        z=(ab[0]*(y-a[1])-ab[1]*(x-a[0]))/den
        u=1-v-z
        m=mask[y0:y1+1,x0:x1+1]
        np.maximum(m,np.where((u>=-1e-5)&(v>=-1e-5)&(z>=-1e-5),w[t[0]]*u+w[t[1]]*v+w[t[2]]*z,0),out=m)
    # Slivers along UV splits can be smaller than a texel. Seed their actual
    # samples before dilation, subject to the same protected-island guard.
    vertices=np.unique(F[active])
    x,y=pix[vertices].clip(0,L-1).T
    np.maximum.at(mask,(y,x),w[vertices])
    mask[guard]=0
    # Extend the contact colour into unused texels only. The full 16x16 mip
    # footprint and bilinear neighbours can reach outside the retained chart.
    # Never let dilation flatten the geodesic gradient inside a visible triangle.
    unused=mask==0
    pad=24
    fringe=cv2.dilate(mask,np.ones((2*pad+1,2*pad+1),np.uint8))
    mask[unused]=fringe[unused]
    mask[guard]=0
    # At distant LODs an unused margin of 24 px alone is too narrow. Only
    # propagate the flat contact plateau past this point; leave a buffer around
    # *all* other UV islands. Never expand over the reserved bridge chart.
    farther=50
    far=cv2.dilate((mask>=.995).astype('u1'),np.ones((2*farther+1,)*2,'u1'))
    occupied=cv2.dilate((guard|~unused).astype('u1'),np.ones((25,25),'u1'))
    far[int(L*.88):]=0
    mask[(far!=0)&(occupied==0)]=1.
    return mask,guard,unused,pad,pad+farther

def _sample(C,uv):
    # Float bilinear lookup, also for meshes with many cuts.
    return np.vstack([cv2.remap(C,(q[None]*len(C)-.5).astype('f'),None,cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)[0] for q in np.array_split(uv,len(uv)//24000+1)])

def color(C,p,f,band,U,r,eligible,stats,stage,inner_uv=()):
    start=np.flatnonzero(band)[0]
    require(len(eligible)==start,'颈部区域记录缺失，请重新裁切')
    F=f[(f<start).all(1)]
    P=p[:start,:3]
    w,info=_weights(P,F,U,p[r,:3],eligible,stats.get('connectedFade',stats.get('bald',False)))
    L=len(C)
    top=p[start:start+len(U),6:8]
    inner=p[r,6:8]
    # The UV atlas is generated in bridge.connect. Solve its circle centre from actual points.
    center=np.linalg.lstsq(np.c_[inner*2,np.ones(len(inner))],(inner**2).sum(1),rcond=None)[0][:2]
    r0=np.median(np.linalg.norm(inner-center,axis=1))
    r1=np.median(np.linalg.norm(top-center,axis=1))
    require(0<r0<r1 and np.max(p[:start,7])<center[1]-r1,'颈带图集与源贴图重叠，请重新导入')
    tone=C[tuple((center[::-1]*L).astype(int))].astype(float)
    import tone29
    upper,rim=tone29.estimate(C,p[:start],F,U,eligible,w,tone,stats)
    mask,guard,unused,padding,outer_padding=_paint(p[:start,6:8],F,eligible,w,L)
    # Do not repaint very dark hair, jewellery, or high-chroma props sharing the neck chart.
    yy,xx=np.where(mask>0)
    src=C[yy,xx].astype(float)
    chroma=np.linalg.norm((src+8)/(src+8).sum(1,keepdims=True)-(tone+8)/(tone+8).sum(),axis=1)
    lum=(src@[.22,.68,.10])/max(1.,tone@[.22,.68,.10])
    skin=smooth((lum-.18)/.25)*(1-smooth((chroma-.12)/.17))
    # At the cut a hair-painted shadow can share a skin island. Excluding just
    # those dark texels makes alternating skin/hair stripes at the bilinear
    # footprint and then projects them around the missing arc. Give priority
    # to actual connected contact here only. The UV guard stays absolute.
    contact=smooth((mask[yy,xx]-.60)/.37)
    gain=mask[yy,xx]*np.where(unused[yy,xx],1.,skin+(1.-skin)*contact)
    info['contactRescue']=int(((contact>0)&(skin<1)&~unused[yy,xx]).sum())
    mask[yy,xx]=gain
    # The measured low-frequency shade continues across the cut. Reduce
    # edits away from the lip, retaining skin texture and the jaw's shadow.
    tri=F[eligible[F].all(1)&(w[F].max(1)>0)]
    target29=tone29.targets(p[:start],tri,np.column_stack((xx,yy)),L,upper)
    # End the diffuse transfer softly at protected triangles. Their UV
    # border can run straight across the visible cheek on coarse models.
    guard_distance=cv2.distanceTransform((~guard).astype('u1'),cv2.DIST_L2,3)[yy,xx]
    taper=smooth(guard_distance/np.clip(L*.005,4,28))
    gain29=gain*(.30+.70*gain)*np.maximum(taper,smooth((gain-.62)/.27))
    new=np.rint(src+(target29-src)*gain29[:,None]).clip(0,255).astype('u1')
    info['sourceEditMean']=float(np.mean(np.abs(new-src))) if len(src) else 0.
    tone=rim
    C[yy,xx]=new
    assert not guard[yy,xx].any()
    # Match both seam copies after the retained skin has been corrected.
    dist,j=cKDTree(P).query(U)
    keep=dist<1e-5
    require(keep.sum()>=3,'颈部交点不足，请调整裁切高度')
    a=np.arctan2(*(top[keep]-center).T)
    # Account for *all* UV copies at the same cut. Resolve ties deterministically.
    groups=cKDTree(P).query_ball_point(U[keep],r=1.e-5)
    ids=np.concatenate(groups).astype(int)
    offsets=np.r_[0,np.cumsum([len(v) for v in groups])]
    samples=_sample(C,p[ids,6:8]).astype(float)
    end=np.add.reduceat(samples,offsets[:-1],axis=0)/np.diff(offsets)[:,None]
    # When a contact texel is still dark (protected overlapping UV),
    # contain its influence to the observed arc. Never extrapolate that
    # colour through a reconstructed nape under the hair.
    absent=np.flatnonzero(~keep)
    if len(absent):
        theta_fill=np.arctan2(*(top[absent]-center).T)
        a=np.r_[a,theta_fill]
        end=np.vstack([end,tone29.circular(upper,theta_fill)])
    pad=(r1-r0)*.43
    x0,y0=np.floor((center-r1-pad)*L).astype(int)
    x1,y1=np.ceil((center+r1+pad)*L).astype(int)
    require(y0>int(p[:start,7].max()*L)+2 and x0>=0 and x1<=L and y1<=L,'颈带边界安全距离不足')
    y,x=np.ogrid[y0:y1,x0:x1]
    dx=(x+.5)/L-center[0];dy=(y+.5)/L-center[1]
    theta=np.arctan2(dx,dy);rad=np.hypot(dx,dy)
    target=np.stack([np.interp(theta,a,c,period=2*np.pi) for c in end.T],axis=-1)
    # Flat inner border, then gently ease into the retained skin and pad the outer chart.
    blend=tone29.bridge_fraction(rad,r0,r1,inner_uv,center,stats)
    C[y0:y1,x0:x1]=np.rint(tone+(target-tone)*blend[:,:,None]).clip(0,255).astype('u1')
    # Reuse the very same restricted field in the occlusion pass. The native UV
    # island is separate. The lower strip contains only the bridge and rear patch.
    from PIL import Image
    mask[y0:y1,x0:x1]=1
    Image.fromarray(np.rint(mask*255).astype('u1')).save(stage/'collar.png',compress_level=1)
    info.update(tone_version=6,padding=padding,outer_padding=outer_padding,body_rgb=tone.tolist(),upper_samples=int(keep.sum()),changed_source_texels=int(np.any(new!=src,axis=1).sum()),
                protected_texels=int(guard.sum()),protected_edits=0,uv_center=center.tolist(),radius_uv=[float(r0),float(r1)],
                upper_abs_delta=float(np.abs(end[:keep.sum()]-tone).mean()),chart=[int(t) for t in (x0,y0,x1,y1)])
    if not info['changed_source_texels']:info['notice']='源贴图缺少独立可用的颈部像素，仅处理过渡带。'
    stats.update(info)
    return C


