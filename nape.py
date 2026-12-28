"""M1.2 posterior reconstruction. Measurements are in the imported bust frame.
No file access, model identity checks or template vertex numbers in this module.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from geometry import angle, around, R, smooth, require, height, unit, sample

TAU=2*np.pi
AXES=np.arange(12)*TAU/12
SCALE=.5*np.ptp(R[:,0])

def options(raw):
    require(isinstance(raw,dict),'请重置颈圈参数')
    mode=raw.get('mode','auto')
    require(mode in ('auto','off','rebuild'),'请选择后颈重建模式')
    out=dict(mode=mode)
    for key in ('depth','width','centerX','centerZ','radial'):
        shift=key.startswith('center')
        array=key=='radial'
        value=raw.get(key,[1.]*12 if array else 0. if shift else 1.)
        try: a=np.asarray(value,float)
        except (TypeError,ValueError,OverflowError):raise ValueError('颈圈参数格式错误，请重置。') from None
        require(a.shape==((12,) if array else ()) and np.isfinite(a).all()
                and ((abs(a)<=.15).all() if shift else (a.min()>=.8 and a.max()<=1.2)),
                '重建宽度、深度和局部半径限 80% 至 120%，偏移限颈半径的 15%。')
        out[key]=a.tolist()
    return out

def radius(v):
    return np.hypot(v[:,0],v[:,2]+.045)

def xyz(q,r,y):
    return np.c_[np.sin(q)*r,y,np.cos(q)*r-.045]

def limits(H):
    a=np.unwrap(angle(H))
    return a[-1]%TAU,a[0]%TAU,TAU-(a[-1]-a[0])

def large_gap(H):
    # A legacy strip can only close an arc contained in the rear half.
    a,b,gap=limits(H)
    return gap>.27 and (gap>=3.05 or max(np.cos(a),np.cos(b))>=0)

def needs(H,o):
    a,b,gap=limits(H)
    mode=o.get('nape',{}).get('mode','auto')
    return (o['kind']=='hair' and mode!='off' and gap>.27 and
            (mode=='rebuild' or o.get('_flankRepair',False) or large_gap(H)))

def refine(data,o):
    """Resolve only the ambiguous sides of a large open cut. Never overrule
    painted skin, painted locks or tagged parts. Rebind from original faces."""
    from geometry import transform,split
    from strand import bind,_parts
    A,f,T,tags,prepared=data
    mask,locks,info=prepared
    if locks is None or o['nape']['mode']=='off':return data
    A=transform(A,o)
    # Fast exact check on just the crossing triangles. The order of edges and
    # connected cut chains is the same as in the full split.
    h=height(A,o)
    s=A[:,1]-h
    s[abs(s)<1.e-6]=1.e-6
    cross=(s[f]>0).sum(1)
    candidate=f[(~mask)&(cross>0)&(cross<3)]
    try:
        pts,_,line,*_=split(A,candidate,h)
    except ValueError:return data
    if not large_gap(pts[line,:3]) or np.asarray(tags).any():return data
    v=A[f].mean(1)
    q=angle(v); r=radius(v)/SCALE
    h=(v[:,1]-around(R,q,R)[:,1])/SCALE
    zone=(r<1.65)&(r>.48)&(h>-.70)&(h<1.15)
    skin=zone&(~mask)&(np.cos(q)>.80)&(h<.40)
    hair=zone&mask
    if min(skin.sum(),hair.sum())<6:return data
    rgb=sample(T,v[:,6:]).astype(float)
    a,b=[np.median(rgb[sel],0) for sel in (skin,hair)]
    if np.linalg.norm(a-b)<42:return data
    score=((rgb-b)@(a-b))/np.sum((a-b)**2)
    free=zone&(np.cos(q)<.71)&(_parts(f,tags,o)==0)
    if not free.any():return data
    out=mask.copy()
    out[free&(score<.72)]=True
    # Smooth the boundary along common edges, never across a depth gap.
    # A single touching vertex is insufficient to identify a connected patch.
    _,w=np.unique(A[:,:3].round(6),axis=0,return_inverse=True)
    t=w.ravel()[f]
    edges=np.sort(np.stack([t,np.roll(t,1,axis=1)],axis=-1).reshape(-1,2),axis=1)
    key=edges[:,0].astype(np.int64)*len(A)+edges[:,1]
    ia=key.argsort(); jj=np.where(np.diff(key[ia])==0)[0]
    nb=np.arange(len(key))//3
    nb[ia[jj]]=ia[jj+1]//3
    nb[ia[jj+1]]=ia[jj]//3
    nb=nb.reshape(-1,3)
    def piece(sel):
        i=np.flatnonzero(sel)
        j=nb[i].ravel();i=np.repeat(i,3);k=sel[j]
        labs=connected_components(coo_matrix((np.ones(k.sum()),(i[k],j[k])),shape=(len(f),len(f))),directed=False)[1]
        return np.bincount(labs)[labs]
    out[free&(piece(~out)<30)]=True
    out[free&(piece(out)<30)]=False
    for _ in range(6):
        votes=out[nb].sum(1)
        out[free&(votes>=2)]=True
        votes=out[nb].sum(1)
        out[free&(votes<=1)]=False
    # Peel inward-facing boundary folds only on the immediate seam.
    pts=A[f,:3];fn=unit(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]))
    dot=fn[:,0]*np.sin(q)+fn[:,2]*np.cos(q)
    for _ in range(4):
        prev=out.copy()
        out[free & (dot<0) & out[nb].any(1)]=True
        if np.array_equal(out,prev): break

    if np.array_equal(mask,out):return data
    require(out.any() and not out.all() and len(np.unique(f[out]))<180000,
            '颈边分离后发束数量超限，请检查涂选。')
    stats=dict(warnings=list(info['warnings']),faces=int(out.sum()),vertices=0,dynamic=0,
               neckBoundaryFaces=int(np.count_nonzero(mask!=out)))
    return (*data[:4],(out,bind(A,f,out,o,stats),stats))

def target(q,H,ctrl):
    # Blend the actual front/side curvature with a native-radius prior.
    x=H[:,[0,2]]+[0,.045]
    s=np.median(np.linalg.norm(x,axis=1))
    cen=np.linalg.lstsq(np.c_[x*2,np.ones(len(x))],(x*x).sum(1),rcond=None)[0][:2]
    cen=np.clip(cen,-.16*SCALE,.16*SCALE)
    r=np.median(np.linalg.norm(x-cen,axis=1))
    base=radius(around(R,q,R))
    measured=np.clip(.65*r+.35*s,.72*SCALE,1.25*SCALE)
    dx,dz=np.sin(q),np.cos(q)
    size=.55*base+.45*measured
    ratio=1/np.hypot(dx/ctrl['width'],dz/ctrl['depth'])
    local=np.interp(q,AXES,ctrl['radial'],period=TAU)
    shift=cen*.42+SCALE*np.array([ctrl['centerX'],ctrl['centerZ']])
    return size*ratio*local+dx*shift[0]+dz*shift[1]

def guide(H,o,trace):
    """Keep all genuine cut points in order. Additional samples are guides,
    not claims of captured skin; final samples inherit the native sleeve."""
    a,b,gap=limits(H)
    arc=TAU-gap
    v2=needs(H,o)
    fill=np.empty((0,3))
    state='closed'
    editable=np.zeros(12,bool)
    msg='已找到完整的颈部截面。'
    if gap>.27:
        if v2 and 0<a<np.pi<b<TAU and np.isclose(b-a,gap):
            state='rebuilt'
            editable=(AXES>a)&(AXES<b)
            ctrl=options(o.get('nape',{}))
            q=np.linspace(a,b,max(7,1+int(np.ceil(gap/.085))))[1:-1]
            r=target(q,H,ctrl)
            ends=radius(H[[-1,0]])
            for t,r0 in zip([a,b],ends):
                r+=(r0-target(np.array([t]),H,ctrl)[0])*(1-smooth(abs(q-t)/.42))
            fill=xyz(q,r,np.zeros(len(q)))
            fill[:,1]=height(fill,o)
            msg='已保留真实前颈，橙色为根据侧颈和身体接口推算的区域。请检查背面与仰视。'
        elif gap<3.05 and o['kind']!='bald' and max(H[0,2],H[-1,2])<.1 and not v2:
            state='legacy'
            raw=np.unwrap(angle(H))
            q=np.linspace(raw[-1],raw[0]+TAU,2+int(gap*6))[1:-1]
            fill=around(R,q,R);fill[:,1]=height(fill,o)
            msg='后颈小缺口沿用 M1 接合，可切换重建模式调整。'
        else:
            state='blocked'
            msg=('颈部皮肤没有形成可用的闭合截面，请开启自动重建或调整裁线。'
                 if o['kind']=='hair' else '光头输入需要完整皮肤，请避开下颌及开放边。')
    full=np.vstack([H,fill]) if len(fill) else H
    diag=dict(state=state,arc=float(np.degrees(arc)),gap=float(np.degrees(gap)),
              source=H.tolist(),fill=fill.tolist(),controls=around(full,AXES,full).tolist(),
              editable=editable.tolist(),message=msg)
    if trace is not None:trace['nape']=diag
    require(state!='blocked',msg)
    if state=='rebuilt':
        require(len(H)>=8 and min(a,TAU-b)>.70 and arc>1.90 and
                np.max(abs(np.diff(np.unwrap(angle(H)))))<.57 and
                np.percentile(radius(H),[10,90])[0]>.55*SCALE and
                np.percentile(radius(H),90)<1.44*SCALE,
                '前颈和两侧有效皮肤不足，请校正朝向、下移裁线或将误选的颈部移出发束。')
        require(np.all((radius(fill)>.48*SCALE)&(radius(fill)<1.6*SCALE)),
                '推算半径超出安全范围，请减小中心偏移或重置颈圈。')
    return full

