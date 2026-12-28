"""Explicit clipping of source skin. The neck connector does not define the selection."""
import numpy as np
from geometry import angle, around, height, R, N, require, unit, smooth
from scipy.spatial import cKDTree

RAD=.5*np.ptp(R[:,0])
TAU=2*np.pi

def counts(a,f,mask,o):
    d=a[:,1]-height(a,o)
    d[abs(d)<1.e-6]=1.e-6
    k=(d[f[~mask]]>0).sum(1)
    return dict(mode='force',whole=int((k==3).sum()),cut=int(((k>0)&(k<3)).sum()),
                discard=int((k==0).sum()),hair=int(mask.sum()))

def boundary(p,edges,preference=None):
    """Use edge connectivity only to identify the anterior attachment.
    No rim, UV island, component or angular filter may discard a captured face.
    Branches terminate a chain, including those on non-manifold props.
    """
    cuts=np.unique(edges)
    _,first,ix=np.unique(p[cuts,:3].round(6),axis=0,return_inverse=True,return_index=True)
    rep=cuts[first]
    e=ix.ravel()[np.searchsorted(cuts,edges)]
    adj=[set() for v in rep]
    for a,b in e:
        if a!=b:adj[a].add(b);adj[b].add(a)
    paths=[]
    degree=np.array([len(v) for v in adj])
    for start in sorted(range(len(rep)),key=lambda i: degree[i]==2):
        while adj[start]:
            row=[start]
            i=start
            while adj[i]:
                j=min(adj[i])
                adj[i].remove(j)
                adj[j].remove(i)
                row.append(j)
                if j==start or degree[j]!=2:break
                i=j
            if len(row)>3:paths.append(rep[row])
    candidates=[]
    for ids in paths:
        v=p[ids,:3]
        phi=np.unwrap(angle(v))
        if phi[-1]<phi[0]:
            ids=ids[::-1];phi=phi[::-1]
        if ids[0]==ids[-1] and phi[-1]-phi[0]>5.9:
            candidates.append((TAU,ids[:-1]))
        # For a broken section, measured front coverage decides which chain
        # supplies anchors. A side loop or earring cannot win by vertex count.
        for direction in (ids,ids[::-1]):
            theta=np.unwrap(angle(p[direction,:3]))
            for k in np.flatnonzero((np.sin(theta[:-1])<=0)&(np.sin(theta[1:])>0)&(np.cos(theta[:-1])>0)):
                q=theta-TAU*np.round(theta[k]/TAU)
                left=k;right=k+1
                while left>0 and q[left]>-2.85 and q[left-1]-q[left]<.12:
                    left-=1
                while right<len(q)-1 and q[right]<2.85 and q[right]-q[right+1]<.12:
                    right+=1
                seg=direction[left:right+1]
                span=min(2.8,q[right])+min(2.8,-q[left])
                if span>1.1 and min(q[right],-q[left])>.34 and len(seg)>=5:
                    candidates.append((span,seg))
    def score(pair):
        span,ids=pair
        v=p[ids,:3]
        r=np.hypot(v[:,0],v[:,2]+.045)
        base=span-.65*np.median(abs(r/RAD-1))
        return base if preference is None else base+preference(ids)
    require(candidates,'截面没有穿过前侧主体，请把裁线移到下巴与衣领之间，检查正面与发束分组。')
    line=max(candidates,key=score)[1]
    closed=any(ids[0]==ids[-1] and len(line)==len(ids)-1 and
               (np.array_equal(line,ids[:-1]) or np.array_equal(line,ids[:0:-1])) for ids in paths)
    if not closed:
        # Only a continuous front arc supplies attachment points. Keep
        # folded fragments and all other islands as captured skin.
        q=np.unwrap(angle(p[line,:3]))
        k=np.argmin(abs(q-TAU*np.round(np.mean(q)/TAU)))
        left=right=k
        while left>0 and q[left]-q[left-1]>1.e-5 and q[k]-q[left]<2.32:left-=1
        while right<len(q)-1 and q[right+1]-q[right]>1.e-5 and q[right]-q[k]<2.32:right+=1
        line=line[left:right+1]
        require(len(line)>=5 and q[right]-q[left]>.9,
                '前侧裁线遇到折返，请略微调整高度，避开下颌或衣领。')
    return line,paths,closed

def guide(H,o,trace,closed):
    q=np.unwrap(angle(H))
    gap=TAU-(q[-1]-q[0])
    if not closed:
        require(0<gap<TAU-.9,'截面前沿过短或折返，请移动两侧控制点。')
        phi=np.linspace(q[-1],q[0]+TAU,1+max(5,int(np.ceil(gap/.09))))[1:-1]
        back=around(R,phi,R)
        back[:,1]=height(back,o)
        H=np.vstack([H,back])
    if trace is not None:
        trace.update(fill=0. if closed else float(np.degrees(gap)), missing=0 if closed else len(back))
    return H

def backing(p,f,r,band,U,trace):
    """Extend only the free portion of the native interface into the head.
    A smooth arch has zero height at both real endpoints. No strand, UV seam
    or guessed scalp vertex becomes an attachment for the body.
    """
    missing=trace['missing']
    if not missing:return p,f,r,band,U
    start=int(np.flatnonzero(band)[0])
    foot=start+np.r_[np.arange(len(U)-missing-1,len(U)),0]
    v=p[foot,:3].copy()
    base=p[foot]
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))]
    s/=s[-1]
    rim=smooth(np.minimum(s,1-s)*min(9.,.015*trace['fill']+2))
    # Ease the free arch into its two real endpoints. A steep first
    # segment can otherwise pierce a retained low fold at the side.
    rim*=.15+.85*smooth(np.minimum(s,1-s)*7.)
    dist=RAD*np.minimum(.8*rim,2.9*np.minimum(s,1-s))
    shift=np.zeros_like(v)
    shift[:,1]=dist
    shift[:,[0,2]]=-.24*unit(v[:,[0,2]]+[0,.045])*dist[:,None]
    verts=[base.copy()]
    ix=np.arange(len(foot))
    faces=[]
    for w in (.19,.47,.73,1.):
        row=base[1:-1].copy()
        row[:,:3]+=shift[1:-1]*w
        # The hidden lip stays in the padded rim chart.
        row[:,6:]+=(row[:,6:]-[.5,.938])*(.12*w*rim[1:-1,None])
        j=np.r_[0,sum(map(len,verts))+np.arange(missing),len(foot)-1]
        for a,b,c,d in zip(ix,ix[1:],j,j[1:]):
            if a!=c:faces.append((a,b,c))
            if b!=d:faces.append((b,d,c))
        verts.append(row);ix=j
    add=np.vstack(verts)
    faces=np.asarray(faces)
    require(len(p)+len(add)<200000,'头部超出网格容量，请先减面。')
    trace['rear_patch']=dict(method='independent_collar',firstFace=len(f),faceCount=len(faces),
        firstVertex=len(p),vertexCount=len(add),missingEdges=len(foot)-1,
        copyOf=foot.tolist(),copies=(len(p)+np.arange(len(foot))).tolist(),topOpenEdges=len(foot)-1)
    return np.vstack([p,add]),np.vstack([f,len(p)+faces]),r,np.r_[band,np.ones(len(add))],U

# All distances refer to the original game interface, in the user's model frame.
PLANE=np.linalg.lstsq(np.c_[R[:,0],R[:,2],np.ones(len(R))],R[:,1],rcond=None)[0]
SLOPE=-PLANE[1]
LEVEL=PLANE[2]+.045*SLOPE

def propose(A,f,o):
    if o.get('kind')=='bald':
        # Sample the upper part of the native sloping neck wall. Leave
        # enough room below the chin and above clothes on a short neck.
        return dict(levels=[float(LEVEL+.29*RAD)]*12,slope=float(.83*SLOPE))
    # Only suggest a height. Missing sectors under hair have no vote. Use
    # the front of the bust, not the height of the hair or the bounding box.
    level=LEVEL+.40*RAD
    slope=SLOPE
    d=A[:,1]-level+slope*(A[:,2]+.045)
    rows=f[(d[f].min(1)<=0)&(d[f].max(1)>0)]
    x,y=rows.ravel(),np.roll(rows,1,axis=1).ravel()
    hit=(d[x]>0)!=(d[y]>0)
    x,y=x[hit],y[hit]
    if len(x):
        v=A[x,:3]+(A[y,:3]-A[x,:3])*(d[x]/(d[x]-d[y]))[:,None]
        rho=np.hypot(v[:,0],v[:,2]+.045)/RAD
        front=rho[(np.cos(angle(v))>.77)&(rho>.54)&(rho<1.7)]
        if len(front)>4:
            low,mid=np.quantile(front,[.12,.5])
            # A broad projected front and a short posterior wall call for
            # a flatter plane to avoid the chin and clothing. On narrow
            # necks raise the section gradually toward the jaw.
            if low>1.14 and mid>1.29:
                slope*=.5
                level=LEVEL+.28*RAD
                # Prefer a cross section with a consistently outward
                # tangent. A folded layer may be the hem of a collar.
                level,slope=stable_cut(A,f,level,slope)
            else:
                # The registered jaw now has a stable height. Keep the
                # clip above the shoulder flare for narrow and normal
                # necks, reducing it continuously on the approach to a collar.
                level+=RAD*.21*smooth((1.30-mid)/.12)
    return dict(levels=[float(level)]*12,slope=float(slope))


def phase(H):
    x=H[:,[0,2]]
    center=(x.max(0)+x.min(0))*.5
    v=x-center
    phi=np.unwrap(np.arctan2(v[:,0],v[:,1]))
    d=np.linalg.norm(np.roll(x,-1,axis=0)-x,axis=1)
    span=TAU*np.r_[0,np.cumsum(d[:-1])]/d.sum()
    start=np.average(phi-span,weights=d)
    if np.any(np.diff(phi)<=0):
        return span+start
    return phi

from anchor22 import anchor

def prepare(P,F,H,o,tr):
    """Keep pose independent of the cut. Only deform the local attachment."""
    from collar22 import shorten
    fit,move=tr.pop('anchor')
    S=P.copy();S[:,:3]+=move
    U=H+move
    if tr['missing']:
        # Synthetic guide points can extend far below the selected skin.
        # Limit only this unobserved continuation. The genuine arc and
        # input triangles must pass the same physical depth limit.
        n=len(tr['line'])
        gap=U[n:,1]+SLOPE*(U[n:,2]+.045)-LEVEL
        lift=np.maximum(0.,-RAD-gap)
        if lift.any():
            H=H.copy()
            H[n:,1]+=lift
            U[n:,1]+=lift
            fit['guideLift']=float(lift.max())
    from boundary20 import compress
    changed=compress(shorten,S,F,U,move,fit,tr)
    fit.update(protected_count=int((~changed).sum()),rigid_count=int((~changed).sum()),throat={'active':False})
    tr['fit']=fit
    tr['rigid']=~changed
    if changed.any() and tr['missing']:
        tr['_compression_source']=(P,H)
    fit['translation']=move.tolist()
    # Only real contact vertices seed the geodesic colour fade.
    dist=cKDTree(U[:len(tr['line'])]).query(S[:,:3])[0]
    tr['eligible']=(dist<.44*RAD)&tr.get('mainVertices',True)
    ph=phase(H) if not tr['missing'] else np.unwrap(angle(H))
    require(len(P)+len(H)*7+256<200000 and np.isfinite(ph).all(),
            '截取后顶点过多，请对源模减面或调整头发分组。')
    tr['phase']=ph
    uv=lambda a,k: np.c_[.5+.042*k*np.sin(a),.938+.042*k*np.cos(a)]
    row=np.c_[U,unit(around(R,ph,N)),uv(ph,1.)]
    s=len(P)+len(U);r=s+np.arange(len(R))
    return np.vstack([S,row,np.c_[R,N,uv(angle(R),.43)]]),F,r,np.r_[np.zeros(len(P)),np.ones(len(row)+len(R))],U

def join(p,f,r,band,U,locks,o,tr):
    """Loft from the captured section to the exact native skinning and UV lip.

    The additional intermediate rows belong to the rigid head. The final
    three rows use the original gradient of native neck influences.
    """
    from geometry import normals
    from bridge import strip
    from fit4 import native
    from sleeve import weld
    ref=native()
    h=len(U);s=r[0];start=s-h
    if locks is not None and 'hairClearance' not in tr:
        from hairclear21 import deflect
        locks[0][:,:3] += tr['fit']['translation']
        tr['hairClearance'] = deflect(locks, o, tr['fit']['translation'], protected=p[:start,:3], rim=U)
    ph=tr['phase']
    ids=ref['ids'];src=ref['rim'];m=len(src)
    dst=s+np.arange(len(ids))
    top=s+len(ids)+np.arange(m)
    q=angle(ref['p'][src]);q0=angle(R)
    ray=np.c_[np.sin(q0),np.zeros(len(q0)),np.cos(q0)]
    tangent=np.array([0.,1.,0.])-ray*(N[:,1]/np.maximum(.5,(N*ray).sum(1)))[:,None]
    tangent/=np.maximum(.5,tangent[:,1]+SLOPE*tangent[:,2])[:,None]
    base=around(R,q,R)
    nn=unit(around(R,q,N))
    def profile(u):
        return base+around(R,q,tangent)*RAD*.052*u
    # Retain as much of the original first skin ring as fits below the
    # selected source. Reserve space for the native weights and the loft.
    import native22
    actual=ref['p'][src]
    local=native22.height(U)
    span=np.interp(q,ph,local,period=TAU)
    span=np.minimum.reduce((span,np.roll(span,1),np.roll(span,-1)))
    baseL=profile(1.)
    step=around(R,q,tangent)*.060*RAD
    allowance=.62*span-.05*RAD
    ratio=np.clip((allowance-native22.height(baseL))/np.maximum(.008,native22.height(actual)-native22.height(baseL)),0,1)
    # The posterior clearance must cover the turn into the occiput.
    # On open arcs, retain the missing-neck solver's low support profile.
    ratio*=.18+.82*smooth((np.cos(q)+.38)/.8)
    if tr['missing']:ratio[:]=0.
    mix=ratio[:,None]
    L=baseL+(actual-baseL)*mix
    full=ratio==1.
    L[full]=actual[full]
    if not tr['missing']:
        L+=native22.seat(L,q,np.minimum(1.,9.*ratio))
    guide,_=native22.sample(q,native22.height(actual)+.06*RAD)
    step=step*(1.-.28*mix)+(guide-actual)*.28*mix
    if not tr['missing']:nn=unit(nn*(1.-mix)+ref['n'][src]*mix)
    tr['fit']['native22']=dict(coverage=float(ratio.mean()),exactGuides=int(full.sum()),count=len(q))
    nativePts=ref['p'][ids].copy();nativeNormals=ref['n'][ids].copy()
    dd,jj=cKDTree(ref['p'][src]).query(nativePts);upper=dd<1e-6
    nativePts[upper]=L[jj[upper]];nativeNormals[upper]=nn[jj[upper]]
    def row(v,n,a,k):
        uv=np.c_[.5+.042*k*np.sin(a),.938+.042*k*np.cos(a)]
        return np.c_[v,n,uv]
    parts=[p[:s].copy(),row(nativePts,nativeNormals,angle(nativePts),.43),row(L,nn,q,.51)]
    tri=[f,ref['skirt']+s];layers=[]
    prev=start+np.arange(h);a=ph%TAU
    # generated upper taper
    low=around(L,a,L)+around(R,a,tangent)*.06*RAD+around(actual,a,step-around(R,q,tangent)*.06*RAD)
    move=np.array(tr['fit']['translation'])
    for w in (.09,.26,.45,.64,.81,1.):
        u=1-w
        t=u*u*(2.-u)
        if not tr['missing']:
            # Ease the upper endpoint into the nape. Keep the forward
            # transition supported by the native profile under the jaw.
            back=smooth(-np.cos(a))
            front=u**4*(4.-3.*u)
            t=(front+(smooth(u)-front)*back)[:,None]
        if tr.get('orderedLoft') and not tr['missing']:t=smooth(u)
        v=U*t+low*(1-t)
        # Interpolate in oblique height to keep layers ordered when tilted.
        hh=height(v-move,o)+tr['fit']['dy']
        v[:,1]=u*hh+(1-u)*(low[:,1]+SLOPE*(low[:,2]-v[:,2]))
        v[:,1]+=u*(U[:,1]-height(U-move,o)-tr['fit']['dy'])
        if not tr['missing']:
            linear=u*U[:,1]+(1-u)*low[:,1]
            v[:,1]+=back*(linear-v[:,1])
        # A user's cut plane can be steeper than the native one. After
        # compression, interpolation on that plane may dip below the last
        # row and double back. Interpolate actual oblique endpoint heights
        # on a second attempt with both attachment contours held fixed.
        if tr.get('orderedLoft'):
            ordered=u*native22.height(U)+(1-u)*native22.height(low)+LEVEL-SLOPE*(v[:,2]+.045)
            v[:,1]=ordered if tr['missing'] else ordered+.55*back*(v[:,1]-ordered)
        nxt=sum(map(len,parts))+np.arange(h)
        parts.append(row(v,unit(around(R,a,N)),a,1-.37*w))
        tri.append(np.array(strip(prev,nxt,a,a)))
        prev=nxt
    # avoid zero-length step on last generated row
    parts[-1][:,:3]=low
    for i in (3,2,1):
        w=i/4.
        nxt=sum(map(len,parts))+np.arange(m)
        parts.append(row(L+step*w,nn,q,.51+.12*w))
        tri.append(np.array(strip(prev,nxt,a,q)))
        layers.append(nxt.tolist())
        prev=nxt;a=q
    tri.append(np.array(strip(prev,top,a,q)))
    out=np.vstack(parts);ff=np.vstack(tri).astype(int)
    require(len(out)<200000 and np.isfinite(out).all(),'颈带超出容量，请检查裁切线和模型密度。')
    # Only recompute normals on generated rings. Match all seam copies.
    from neck16 import tangent_rows
    tr['fit']['tangentPoints']=tangent_rows(out,ff,len(f),start,h,top[-1]+1,len(tr['line']),RAD,tr.get('tangentGain',1.),tr.get('tangentChart'))
    if tr.get('_fair_contact') or not tr['missing'] or tr['fit'].get('compressedPoints'):
        from seam21 import fair_contact
        fair_contact(out,ff,len(f),start,h,top[-1]+1,len(tr['line']),RAD,order=not tr.get('orderedLoft'))
    ind,ix=weld(out[:,:3])
    n=normals(out[ind,:3],ix[ff])
    copies=ix[start:s]
    shared=np.isin(ix[:start],copies)
    out[start:s,3:6]=n[copies]
    out[start:s,3:6][cKDTree(U).query(p[:start,:3][shared])[1]]=p[:start,3:6][shared]
    out[top[-1]+1:layers[0][0],3:6]=n[ix[top[-1]+1:layers[0][0]]]
    require(np.all(np.linalg.norm(out[start:,3:6],axis=1)>.5),'截面边缘过密或有重合点，请微调裁线。')
    # Ease the generated normals between the source skin and the native
    # rim even when only the front of the neck was available. Leave both
    # user mesh streams untouched.
    def shade_transition():
        shell=out[top[-1]+1:layers[0][0],3:6].reshape(-1,h,3)
        reference=shell.copy()
        upper=out[start:s,3:6]
        lower=unit(around(R,ph,N)) if tr['missing'] else unit(around(actual,ph,nn))
        for normals_row,w in zip(shell,(.09,.26,.45,.64,.81,1.)):
            mid=unit(upper*(1-w)+lower*w)
            weight=.14*4*w*(1.-w)
            normals_row[:]=unit(normals_row*weight+mid*(1-weight))
        # Limit shading correction near sharp turns. Keep the actual
        # geometric field whenever a transition would face into a facet.
        band_faces=ff[len(f):]
        a,b,c=out[band_faces,:3].transpose(1,0,2)
        fn=unit(np.cross(b-a,c-a))
        ids0=top[-1]+1
        for _ in range(6):
            poor=np.sum(fn*out[band_faces,3:6].mean(1),axis=1)<.04
            if not poor.any():break
            where=np.unique(band_faces[poor])-ids0
            where=where[(where>=0)&(where<6*h)]
            shell.reshape(-1,3)[where]=reference.reshape(-1,3)[where]
    shade_transition()
    tr['native']=dict(target=dst,source=ids,top=top,topSource=src,
                      layers=np.asarray(layers),firstFace=len(f),faceCount=len(ref['skirt']))
    from bald_band import condition
    tr['fit']['nativeBand']=condition(out,ff,(ind,ix),top,layers,r,start,RAD)
    if not tr['missing'] and tr['fit'].get('compressedPoints'):
        from collar22 import lighting
        tr['fit']['neckLighting']=lighting(out,ff,len(f),start,h,tr['rigid'],top[-1]+1,RAD)
    return out,ff,r,np.r_[np.zeros(start),np.ones(len(out)-start)],U

def stable_cut(A,f,level,slope):
    from geometry import split
    for drop,tilt in ((0,1),(.06,.86),(.09,.78),(.03,.85),(-.065,1.14)):
        y=level-RAD*drop
        k=slope*tilt
        h=y-k*(A[:,2]+.045)
        sign=A[:,1]>h
        chosen=f[sign[f].any(1)&~sign[f].all(1)]
        trace={}
        try:p,_,line,_,_=split(A,chosen,h,trace,True)
        except ValueError:continue
        if not trace['completeBoundary']:continue
        x=p[line][:,[0,2]]
        v=x-(x.max(0)+x.min(0))*.5
        q=np.unwrap(np.arctan2(v[:,0],v[:,1]))
        rev=-np.minimum(0,np.diff(np.unwrap(np.r_[q,q[0]]))).sum()
        if rev<.01:return y,k
    return level,slope
