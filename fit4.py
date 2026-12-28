"""N4. Rigid head registration followed by a local collar deformation."""
from geometry import *
from bridge import strip
import hashlib
from functools import lru_cache
@lru_cache(maxsize=1)
def native():
    path=ROOT/'assets/reference.npz'
    d=dict(np.load(path))
    p=d['p']; f=d['t'];ix=d['ix']
    assert np.array_equal(p[ix],R) and np.allclose(d['n'][ix],N,atol=1.e-5)
    base=cKDTree(R).query(p)[0]<1e-6
    # Find the actual band of incident triangles. Preserve BOTH sides of UV splits.
    skirt=f[base[f].any(1)]
    top=np.setdiff1d(np.unique(skirt),np.flatnonzero(base))
    unique=np.unique(p[top].round(6),axis=0,return_index=True)[1]
    rim=top[unique]; rim=rim[np.argsort(angle(p[rim]))]
    assert len(skirt)==len(R)+len(rim)
    extra=np.setdiff1d(np.flatnonzero(base),ix)
    ids=np.r_[ix,extra,top]
    inv=np.full(len(p),-1);inv[ids]=np.arange(len(ids))
    assert (inv[skirt]>=0).all()
    d.update(skirt=inv[skirt],ids=ids,rim=rim)
    return d

def radius():
    return .5*np.ptp(R[:,0])

def chin(p,t):
    # Bottom envelope of anterior mid-sagittal sections, safely in front of the body rim.
    rad=radius(); mid=(R[:,0].min()+R[:,0].max())*.5
    i,j=t.ravel(),np.roll(t,1,axis=1).ravel()
    a,b=p[i],p[j]
    levels=[]
    for x in mid+np.linspace(-.28,.28,9)*rad:
        k=(a[:,0]>=x)!=(b[:,0]>=x)
        v=a[k]+(b[k]-a[k])*((x-a[k,0])/(b[k,0]-a[k,0]))[:,None]
        q=v[(v[:,2]>R[:,2].max()+.44*rad)&(v[:,1]>R[:,1].min()-rad*.6)]
        if len(q):levels.append(q[:,1].min())
    require(len(levels)>=6 and np.ptp(levels)<rad*.22,'下颌轮廓不可靠，请校正正面与头部缩放或显式指定垂直位移')
    return np.asarray(levels)
def register(p,t,manual=None):
    ref=native()
    rad=radius()
    if manual is not None:
        require(np.isfinite(manual) and abs(manual)<=.34*rad,'手动位移超出局部颈部安全范围，请调节导入比例')
        return dict(dy=float(manual),manual=True)
    lower=chin(p,t); base=chin(ref['p'],ref['t'])
    delta=float(np.median(base)-np.median(lower))
    require(abs(delta)<.66*rad,'下颌高度偏差过大，请检查导入朝向、位置或比例')
    # Keep some room for the jaw above the reference. No change in facial scale.
    dy=float(np.clip(.90*delta,-.298*rad,.25*rad))
    return dict(dy=dy,manual=False,source_sections=lower.tolist(),native_sections=base.tolist(),
                delta=delta,radius=rad)

def bridge4(p,f,r,band,U,locks,o,trace):
    """Input is the standard N3 result; never change the selected source vertices."""
    ref=native()
    start=int(np.flatnonzero(band)[0]);h=len(U)
    F=f[(f<start).all(1)]
    if 'anchor' in trace:
        info,move=trace.pop('anchor')
        if move[2]:
            info['anchor22']['depthShift']=0.  # complete bare-neck sleeve owns depth
    else:
        info=register(p[:start,:3],F,o.get('shift'))
    delta=info['dy']-info.get('preSeat',0.)
    trace['fit']=info
    if locks is not None:locks[0][:,1]+=delta
    P=p[:start,:3]; P0=P.copy()
    newU=U.copy();highN=p[start:start+h,3:6]
    dist,near=cKDTree(U).query(P0)
    iscut=dist<1e-5
    eligible=trace['eligible'] | iscut
    shift=np.array([0.,delta,0.])
    # Ease only along the collar, with a constant translation on the entire protected region.
    phi=angle(P0)
    local=around(U,phi,U)
    gap=np.linalg.norm(P0-local,axis=1)
    gap[iscut]=0
    width=min(.71*radius(),float(np.min(gap[~eligible],initial=np.inf)))
    require(width>abs(delta)*1.28,'当前下颌缺少平滑过渡空间，请缩小手动位移或调整颈部裁线')
    a=np.clip(gap/width,0.,1.);s=.12
    w=np.where(a<s,a*a/(2*s),np.where(a>1-s,1-s-(1-a)**2/(2*s),a-s/2))/(1-s)
    w[a==1]=1
    w[~eligible]=1.
    relax=around(U,phi,newU-U)
    P[:]=P0+w[:,None]*shift+(1-w[:,None])*relax
    P[iscut]=newU[near[iscut]]
    rigid=w>=1
    trace['rigid']=rigid
    assert np.max(np.abs((P[rigid]-P0[rigid])-shift))<1e-12
    # Transport the original smooth normal using the local displacement gradient.
    original,ix=np.unique(np.round(P0,6),axis=0,return_inverse=True)
    ix=ix.ravel()
    # Keep signed area in the reference tangent plane. Project only offending
    # triangles, with UV copies welded temporarily and locked anchors immutable.
    M=ix[F];movable=np.ones(len(original),bool)
    movable[ix[rigid|iscut]]=False
    coords=np.empty_like(original);coords[ix]=P
    v0,v1,v2=P0[F].transpose(1,0,2)
    old=np.cross(v1-v0,v2-v0)
    size=np.linalg.norm(old,axis=1)
    require((size>1e-14).all(),'原始截面含退化三角形，请微调裁切线位置后重试')
    axis=old/np.maximum(size[:,None],1e-14)
    for it in range(48):
        v0,v1,v2=coords[M].transpose(1,0,2)
        allowed=(np.cross(v1-v0,v2-v0)*axis).sum(1)
        bad=np.flatnonzero((allowed<.20*size)&(size>1e-14))
        if not len(bad):break
        for k in bad:
            ids=M[k]
            tri=coords[ids];x,y,z=tri
            excess=.225*size[k]-np.dot(np.cross(y-x,z-x),axis[k])
            if excess<=0:continue
            grad=np.cross(np.roll(tri,-1,axis=0)-np.roll(tri,1,axis=0),axis[k])*movable[ids,None]
            coords[ids]+=grad*(excess/max(np.sum(grad*grad),1e-18))
    require(not len(bad),'颈部压缩可能导致面片翻转，请降低下移量或调整裁切线')
    P[~(rigid|iscut)]=coords[ix[~(rigid|iscut)]]
    info['area_iterations']=it
    info['width']=float(width)
    def norm_at(a):
        coords=np.empty_like(original);coords[ix]=a
        return normals(coords,ix[F])[ix]
    n0=norm_at(P0);n1=norm_at(P)
    blend=(1-smooth(gap/(radius()*.29)))[:,None]
    newN=unit(p[:start,3:6]+(n1-n0))
    newN=unit((1-blend)*newN+blend*around(newU,phi,highN))
    eligible &= ~rigid
    ok=eligible&(np.linalg.norm(newN,axis=1)>.8)
    p[:start,3:6][ok]=newN[ok]
    p[:start,3:6][iscut]=highN[near[iscut]]
    def fn(points):
        a,b,c=points[F].transpose(1,0,2)
        return np.cross(b-a,c-a)
    before=fn(P0);after=fn(P)
    flip=(before*after).sum(1)<=0
    info['rotated_over_90']=int(flip.sum())
    require(not flip.any(),'颈带局部异常，请调整垂直位移')
    info['rigid_count']=int(rigid.sum())
    info['protected_count']=int((~trace['eligible']).sum())
    return p,f,r,band,newU
