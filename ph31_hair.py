from ph31_neck import torso, unit, smooth, contacts
import ph31_clear as clear
from scipy.spatial import cKDTree
import numpy as np
import fringe
def hair_mesh(a,m,r,reg):
    rot,s,shift,_=reg
    mask=a['mask'];A=a['A'];t=a['t']
    ids,ft=np.unique(t[mask],return_inverse=True)
    v=A[ids];ft=ft.reshape(-1,3)
    signed=v[:,1]-m.target[ids]
    signed[abs(signed)<1e-10]=0.
    # Retain every selected face and create a zero-motion boundary along crossing triangles.
    if a['opt']['trimHair']:
        v,ft,_,signed,_=fringe._clip(v,ft,np.zeros(len(v),bool),signed)
    else:
        v,ft,signed,fallback=fringe._divide(v,ft,signed)
        if fallback:raise ValueError('发束切分超出容量，请减少所选面数。')
    hp=v[:,:3]@rot*s+shift;ht=ft[:,::-1].copy();hn=unit(v[:,3:6]@rot)
    radius=.5*np.ptp(r.r[:,0]);depth=np.maximum(-signed,0.)*s
    w=smooth(depth/(radius*(.43+.60*a['opt']['rootHold'])))
    assert not ((signed[ft].min(1)<0)&(signed[ft].max(1)>0)).any()
    assert np.array_equal(w>0,signed<0)
    assert not w[len(ids):].any()
    m.info['hair']=dict(inputPoints=len(ids),inputTris=int(mask.sum()),vertices=len(hp),faces=len(ht),free=int((w>0).sum()),fixed=int((w==0).sum()),cut=len(hp)-len(ids),peak=w.max(),minY=hp[:,1].min(),maxY=hp[:,1].max())
    return dict(hair_p=hp,hair_t=ht,hair_n=hn,hair_uv=v[:,6:],hair_w=w,hair_depth=depth)
def body_field(r,hair):
    clear.B=r.b['v'].astype(float)
    f=r.b['f'].astype(int)
    clear.BF=f[clear.B[f,1].max(1)>hair[:,1].min()-.055]
    clear.BN=r.b['n'].astype(float)
    clear.R=r.r
    clear.RADIUS=.5*np.ptp(r.r[:,0])
    clear._body.cache_clear()
def overlaps(X,f,Y,t):
    S=Y[t]
    S=S[(S.max(1)>X.min(0)).all(1)&(S.min(1)<X.max(0)).all(1)]
    H=X[f]
    H=H[(H.max(1)>Y.min(0)).all(1)&(H.min(1)<Y.max(0)).all(1)]
    tris=np.concatenate([S,H])
    active=np.arange(len(tris))<len(S)
    pairs={(i,j):w for i,j,w in contacts(tris,active,len(S)) if j>=len(S)}
    return np.asarray(list(pairs.values()))
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def groups(p,t,mobile):
    # Connectivity across duplicated UV vertices in the flexible region only.
    _,ix=np.unique(np.round(p,7),axis=0,return_inverse=True);ix=ix.ravel()
    pairs=np.stack((t,np.roll(t,1,axis=1)),axis=2).reshape(-1,2)
    edges=ix[pairs[mobile[pairs].all(1)]]
    mesh=coo_matrix((np.ones(len(edges)),edges.T),shape=(ix.max()+1,)*2)
    return connected_components(mesh,directed=False)[1][ix]
def conform(h,r):
    hp=h['hair_p'];t=h['hair_t'];w=h['hair_w'];d=h['hair_depth']
    raw=hp.copy()
    body_field(r,hp)
    gap,n=clear.clearance(hp)
    free=w>0
    lab=groups(hp,t,free)
    rad=clear.RADIUS
    contact=free&(gap<0)
    stats=[]
    before=len(overlaps(hp,t,r.b['v'],r.b['f']))
    # Cut depth declines in both Y and Z. Derive the tangent Jacobian from the actual cut slope.
    for b in np.unique(lab[contact]):
        q=(lab==b)&free
        if not q.any():continue
        close=contact&q
        direction=np.mean(n[close],axis=0)
        orient=np.sign(direction[2]) or 1.
        axis=unit(np.array([.15*direction[0],.89,orient]))
        pts=hp[q]
        deep=d[q];basis=deep[:,None]*axis
        margin=np.minimum(rad*.225,deep*.125)
        rot=h['rot']
        k=h['cutSlope']
        grad=np.array([0.,-1.,-k])/(rot[1,1]+rot[1,2]*k)
        for alpha in np.arange(.05,1.41,.05):
            arr=pts+alpha*basis
            g0,_=clear.clearance(arr)
            err=np.min(g0-margin)
            if err>0:break
        if err<0:raise ValueError('Shoulder contact could not be resolved without excessive deformation.')
        D=np.eye(3)+np.outer(axis*alpha,grad)
        assert np.linalg.det(D)>.25
        h['hair_n'][q]=unit(h['hair_n'][q]@np.linalg.inv(D))
        stats.append(dict(points=int(q.sum()),contact=int(close.sum()),displacement=float(np.max(np.linalg.norm(arr-pts,axis=1))),minGap=float(g0.min()),factor=float(alpha),axis=axis.tolist()))
        hp[q]=arr
    g,n=clear.clearance(hp)
    after=len(overlaps(hp,t,r.b['v'],r.b['f']))
    quality=clear._preserve_shape(raw,t,hp-raw)
    assert after==0 and np.all(g[free]>=0) and quality==1 and np.array_equal(raw[~free],hp[~free])
    report=dict(contactGroups=stats,restTriangleContactsBefore=before,restTriangleContactsAfter=after,
                tangentPlaneFreeBelowZeroBefore=int(contact.sum()),tangentPlaneFreeBelowZeroAfter=int(np.sum(g[free]<0)),
                minFreeGap=float(g[free].min()),shifted=int(np.sum(np.any(raw!=hp,axis=1))),shiftedFixed=int(np.sum(np.any(raw[~free]!=hp[~free],axis=1))),
                qualityScale=quality,method='connected flexible islands; cut-depth-directed displacement; inverse-transpose normals')
    if 'p' in h:
        inds=np.isin(h['t'],h['guard']).all(1)
        report['collarContactsAfter']=int(len(overlaps(hp,t,h['p'],h['t'][inds])))
        assert report['collarContactsAfter']==0

    return report

def field(h,r):
    neck=h['t'][np.isin(h['t'],h['guard']).all(1)]
    tri=np.concatenate([r.b['v'][r.b['f']], h['p'][neck]])
    nn=np.concatenate([r.b['n'][r.b['f']], h['n'][neck]])
    # Sample a high-resolution local surface, then intersect the nearest tangent
    # with the displacement. At an open edge prefer the actual separation vector.
    samples=[];normals=[]
    for i in range(7):
        for j in range(7-i):
            u=np.array([i,j,6-i-j])/6
            samples.append(u@tri);normals.append(u@nn)
    tree=cKDTree(np.vstack(samples));ns=unit(np.vstack(normals))
    p=h['hair_p'];d,j=tree.query(p,k=8)
    weight=1./(d*d+(.0007)**2)
    weight/=weight.sum(1,keepdims=True)
    near=(tree.data[j]*weight[:,:,None]).sum(1)
    no=unit((ns[j]*weight[:,:,None]).sum(1))
    sep=p-near
    norm=np.linalg.norm(sep,axis=1)
    ratio=(no*unit(sep)).sum(1)
    # Regions beyond the measured cut do not have a skin plane. A radial
    # distance there prevents an arbitrary crown from being labelled inside.
    fringe=(ratio<.75)&(norm>0.002)
    no[fringe]=unit(sep[fringe])
    gap=(no*sep).sum(1)
    assert np.isfinite(gap).all() and np.allclose(np.linalg.norm(no,axis=1),1.)
    return no,gap
def sheets(cloth,Y):
    tris=[];normals=[];points=[];start=0
    for m in cloth.values():
        v=m['v'].astype(float);f=m['f']
        t=f[v[f,1].max(1)>Y]
        points.append(v);normals.append(m['n']);tris.append(start+t);start+=len(v)
    return np.vstack(points),np.vstack(tris),np.vstack(normals)
def fit(h,r,cloth):
    p=h['hair_p'];t=h['hair_t'];w=h['hair_w'];d=h['hair_depth'];rad=clear.RADIUS=.5*np.ptp(r.r[:,0])
    lab=groups(p,t,w>0)
    tree=cKDTree(p)
    v,f,n=sheets(cloth,p[:,1].min()-rad)
    hit=overlaps(p,t,v,f)
    x,y,z=p.T
    center=r.r.mean(0)
    # The local falloff follows actual head-local contacts rather than lifting
    # the full hair sheet, leaving remote hair tips at their incoming position.
    if not len(hit):
        return dict(initial=0,final=0,moved=0,clothes=list(cloth)),v,f
    border=tree.query(hit)[1]
    contacts_tree=cKDTree(hit)
    def falloff(q):
        near=contacts_tree.query(q)[0]/rad
        return smooth((1.65-near)/1.37)
    scale=smooth(d/(rad*2.2))*smooth((rad*1.4-y)/(rad*1.8))*falloff(p)
    out=unit(np.c_[x-center[0],np.zeros(len(x)),z-center[2]])
    start=p.copy()
    ids=np.where(np.isin(lab,np.unique(lab[border]))&(w>0))[0]
    for ang in (1.1,1.4,1.8,2.4):
        for fac in (.4,.36,.43,.45,.5,.55):
            candidate=start.copy()
            basis=unit(out+[0,ang,0])*scale[:,None]
            candidate[ids]+=fac*rad*basis[ids]
            delta=candidate-start
            quality=clear._preserve_shape(start,t,delta)
            if quality!=1.:continue
            hit2=overlaps(candidate,t,v,f)

            if not len(hit2): break
        else: continue
        break
    else:raise ValueError('No candidate')
    p[:]=candidate
    # Transform normals with the Jacobian of the continuous deformation.
    def mapping(q,depth):
        xx,yy,zz=q.T
        radial=unit(np.c_[xx-center[0],np.zeros(len(q)),zz-center[2]])
        amp=smooth(depth/(rad*2.2))*smooth((rad*1.4-yy)/(rad*1.8))*falloff(q)
        return q+unit(radial+[0,ang,0])*amp[:,None]*rad*fac
    k=h['cutSlope'];rot=h['rot'];grad=np.array([0.,-1.,-k])/(rot[1,1]+rot[1,2]*k)
    step=rad*1.e-5
    D=np.stack([(mapping(start[ids]+e,d[ids]+e@grad)-mapping(start[ids]-e,d[ids]-e@grad))/(2.*step) for e in np.eye(3)*step],axis=2)
    assert np.linalg.det(D).min()>.35
    h['hair_n'][ids]=unit(np.einsum('ni,nij->nj',h['hair_n'][ids],np.linalg.inv(D)))
    collar=h['t'][np.isin(h['t'],h['guard']).all(1)]
    bodyhits=overlaps(p,t,r.b['v'],r.b['f'])
    neckhits=overlaps(p,t,h['p'],collar)
    assert len(bodyhits)==len(neckhits)==0 and not delta[w==0].any()
    report=dict(initial=len(hit),final=len(hit2),body=len(bodyhits),neck=len(neckhits),angle=ang,factor=fac,moved=int(np.sum(np.linalg.norm(delta,axis=1)>0)),maxMM=1000*np.linalg.norm(delta,axis=1).max(),fixedMM=1000*np.linalg.norm(delta[w==0],axis=1).max(),minJacobianDet=np.linalg.det(D).min(),quality=quality,clothes=list(cloth))

    return report,v,f
def limit(h,v,f,n,g):
    # Dress may be double-sided and use multiple layers. Measure unsigned clearance and derive direction from closest samples.

    p=h['hair_p'];mobile=h['hair_w']>0
    g=g.copy();n=n.copy()
    # Conservative lower bound on remaining distance to skin and rim.
    skin=torso()
    collar=h['t'][np.isin(h['t'],h['guard']).all(1)]
    fields=[v[f],skin.b['v'][skin.b['f']],h['p'][collar]]
    Q=np.vstack(fields)
    Q=Q[(Q[:,:,1].max(1)>p[:,1].min()-.040)&(np.abs(Q[:,:,0]).min(1)<np.abs(p[:,0]).max()+.040)]
    # An 8x8 surface quadrature is sufficient at the movement guard radius.
    samples=[]
    for i in range(9):
        for j in range(9-i):
            samples.append(np.asarray([i,j,8-i-j])/8@Q)
    points=np.vstack(samples)
    ids=np.where(mobile & (p[:,1]<.055))[0]
    tree=cKDTree(points)
    dist,idx=tree.query(p[ids],k=1,workers=4)
    g[ids]=np.maximum(.00005,dist-.0015)
    n[ids]=unit(p[ids]-points[idx])
    assert np.allclose(np.linalg.norm(n,axis=1),1.)
    return n,g
