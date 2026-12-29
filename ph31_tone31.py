"""PlayHome-specific source-to-skin transfer. Work in the calibrated collar's tilted plane."""
from functools import lru_cache
import hashlib
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from ph31_neck import ROOT, interp, smooth, tau
from tone29 import weights, median, circular, Y, GRID, BINS
from neckshade import _weights, _paint, _sample

BODY_PATH='abdata/custommaterial/cf_m_body_00ph'
BODY_HASH='c7ce8879d66aef941b46344bf56b776e71f8e6e3fb1c99fc2e806075989ec6f9'

@lru_cache(1)
def _local(path,stamp):
    import UnityPy
    from ph_library import PINS
    with np.load(ROOT/'ph31_material31.npz',allow_pickle=False) as lut:
        response=lut['response']
        cheek=lut['native']
        gloss=lut['shine']
    # Do not include the game textures in the download or place files in abdata.
    if PINS.get(BODY_PATH)!=BODY_HASH:
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=BODY_HASH:
                raise ValueError('PlayHome 律子身体材质版本不匹配，请核对游戏目录。')
    env=UnityPy.load(str(path))
    for obj in env.objects:
        if obj.type.name!='Texture2D':continue
        tx=obj.read()
        if tx.m_Name!='cf_t_body_00_00_04ph':continue
        if tx.m_Width!=6144 or tx.m_Height!=6144:break
        raw=cv2.resize(np.asarray(tx.image.convert('RGBA')),(4096,4096),interpolation=cv2.INTER_LINEAR)
        body=cv2.LUT(raw,response.reshape(256,1,4))
        if _stamp(path)!=stamp:raise ValueError('读取时 PlayHome 身体材质已改变，请重试。')
        body.flags.writeable=False
        return body,cheek,gloss
    raise ValueError('在 PlayHome 中未找到匹配的律子身体材质。')

def _stamp(path):
    st=path.stat()
    return st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns

def native():
    from ph_library import default,checked,safe
    try:
        game=checked(default())
        f=safe(game,BODY_PATH)
        body,cheek,shine=_local(f,_stamp(f))
    except OSError as e:
        raise ValueError('需要先选择有效的 PlayHome 64 位游戏目录，以读取律子的身体材质。') from e
    return body.copy(),cheek,shine

def sectors(H,m,r,base,lower):
    # Only the retained connected surface votes. Temporary nape points carry
    # borrowed UVs for geometry and must never vote, nor seed the UV mask.
    count=m.trueCount
    F=m.t[:m.info['sourceTris']]
    real=m.line<count
    line=m.line[real]
    P=m.p[:count]
    uv=m.u[:count]
    eligible=np.ones(count,bool)
    w,props=_weights(P,F,P[line],r.r,eligible)
    radius=props['radius']
    q=m.alpha[m.ix[:count]]
    tri=F[(w[F].max(1)>.02)&real[m.ix[F]].all(1)]
    a,b,c=P[tri].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    mix=np.array([[1/3]*3,[.72,.14,.14],[.14,.72,.14],[.14,.14,.72]])
    shade=np.broadcast_to(base,(BINS,3)).astype(float).copy()
    support=np.zeros(BINS)
    if len(tri):
        mapped=np.einsum('ij,kja->kia',mix,uv[tri]).reshape(-1,2)
        rgb=_sample(H,mapped)[:,:3].astype(float)
        phase=np.angle(np.exp(1j*q[tri])@mix.T).ravel()
        size=np.repeat(np.minimum(area,4*np.median(area)),len(mix))
        vote=size*(w[tri]@mix.T).ravel()*weights(rgb,base)
        for i,angle in enumerate(GRID):
            offset=np.abs((phase-angle+np.pi)%tau-np.pi)
            use=(offset<.34)&(vote>0)
            mass=vote[use]*(1.-(offset[use]/.34)**2)**2
            if mass.sum()<=1.e-14:continue
            shade[i]=median(rgb[use],mass)
            support[i]=mass.sum()
    good=support>1.e-14
    confidence=np.zeros(BINS)
    if good.any():confidence=np.clip(support/(np.median(support[good])*.55),0.,1.)
    reliable=confidence*(.2+.8*smooth((np.cos(GRID)+.62)/.95))
    trust=float(smooth((reliable.sum()-1)/(BINS*.16)))
    typical=median(shade,reliable) if trust else base
    level=max(25.,float(base@Y))
    typical=base+trust*np.clip(typical-base,-.43*level,.24*level)
    confidence*=1-smooth((abs((shade-typical)@Y)/level-.15)/.22)
    def blur(v):return gaussian_filter1d(v,1.75,axis=0,mode='wrap')
    local=typical+blur(confidence[:,None]*np.clip(shade-typical,-.17*level,.17*level))
    # Preserve the PH response at the lower anchor. Limit luminance changes
    # by the physical run to this anchor, not the model name or source type.
    bottom=interp(GRID,m.beta,lower)[:,:3]
    span=np.linalg.norm(interp(GRID,m.alpha,m.p[m.line])-interp(GRID,m.beta,r.r),axis=1)/radius
    room=smooth((span-.10)/.16)
    length=smooth((span-.085)/.33)
    diff=local-base
    luma=(diff@Y)[:,None]
    target=base+(.52+.27*length[:,None])*luma+(.64+.23*length[:,None])*(diff-luma)
    target=bottom+(target-bottom)*(.5+.5*blur(confidence)[:,None])
    delta=target-bottom
    budget=1+(level*(.066+.254*length)-1.)*room
    change=np.maximum(np.abs(delta@Y),(1.-room)*np.max(abs(delta),axis=1))
    upper=np.clip(bottom+delta*np.minimum(1.,budget/np.maximum(1.,change))[:,None],0,255)
    # Retain fine original shading except in the contact footprint.
    L=len(H)
    mask,guard,unused,_,_=_paint(uv,F,eligible,w,L)
    mask[int(L*.876):]=0
    y,x=np.where(mask>0)
    g=mask[y,x]
    old=H[y,x,:3].astype(float)
    fit=weights(old,base)
    fade=cv2.distanceTransform((~guard).astype('u1'),cv2.DIST_L2,3)[y,x]
    gain=g*(.30+.70*g)*np.maximum(smooth(fade/np.clip(L*.005,4,28)),smooth((g-.62)/.27))
    gain*=np.where(unused[y,x],1.,fit+(1.-fit)*smooth((g-.60)/.37))
    assert not guard[y,x].any()
    # Interpolate via local phase on the registered surface, including UV splits.
    n=min(L,1024)
    field=np.zeros((n,n,3),'f');empty=np.ones((n,n),'uint8')
    values=circular(upper,q)
    coords=np.rint(uv*n-.5).astype('i')
    for row in F[w[F].max(1)>0]:
        cv2.fillConvexPoly(empty,coords[row],0)
        cv2.fillConvexPoly(field,coords[row],tuple(values[row].mean(0)))
    if not (empty==0).any():raise ValueError('颈部缺少可采样的贴图区域，请调整裁线。')
    _,label=cv2.distanceTransformWithLabels(empty,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((int(label.max())+1,3),'f')
    lut[label[empty==0]]=field[empty==0]
    atlas=cv2.GaussianBlur(lut[label],(5,5),.93)
    target=_sample(atlas,(np.c_[x,y]+.5)/L)
    original=_sample(H,uv[line])[:,:3].astype(float)
    H[y,x,:3]=np.rint(old+(target-old)*gain[:,None]).clip(0,255).astype('u1')
    top=_sample(H,m.u[m.line]).astype(float)
    top[~real,:3]=circular(upper,m.alpha[~real])
    edit=abs((original-top[real,:3])@Y)
    front=np.cos(m.alpha[real])>-.12
    stats=dict(direction='source_to_body',sourceLumaEdit=float(np.median(edit[front] if front.any() else edit)),
               confidence=trust,accepted=int(good.sum()),sectors=BINS,realArc=int(real.sum()),
               protectedEdits=0,spanRatio=float(np.median(span)),flags=[] if trust else ['low_support'])
    return upper,top,stats

def torso(B,r,m,upper,base):
    # Apply only the residual hue and angular variation on the real torso.
    # The original alpha channel is the game's subsurface mask.
    radius=.5*np.ptp(r.r[:,0])
    p=r.b['v']
    dist=np.linalg.norm(p[:,None]-r.r[None],axis=2)
    near=dist.argmin(1)
    d=dist.min(1)/radius
    phase=m.beta[near]
    avg=upper.mean(0)
    residual=avg-base
    local=.20*np.clip(residual-residual@Y,-12,12)+.24*circular(upper-avg,phase)
    n=1024
    F=r.b['f']
    F=F[(d[F]<1.5).any(1)]
    uv=r.b['uv']*[1,-1]+[0,1]
    q=uv*n-.5
    field=np.zeros((n,n,3),'f')
    for t in F:
        a,b,c=q[t];v,u=b-a,c-a
        denom=v[0]*u[1]-v[1]*u[0]
        if abs(denom)<1e-8:continue
        x0,y0=np.maximum(0,np.floor(q[t].min(0)).astype(int))
        x1,y1=np.minimum(n,np.ceil(q[t].max(0)).astype(int)+1)
        y,x=np.mgrid[y0:y1,x0:x1]
        s=((x-a[0])*u[1]-(y-a[1])*u[0])/denom
        z=((y-a[1])*v[0]-(x-a[0])*v[1])/denom
        ok=(s>=0)&(z>=0)&(s+z<=1)
        vals=np.column_stack((1-s[ok]-z[ok],s[ok],z[ok]))
        span=vals@d[t]
        atten=smooth((span-.18)/.44)*(1-smooth((span-.18)/1.2))
        field[y[ok],x[ok]]=atten[:,None]*(vals@local[t])
    field=cv2.GaussianBlur(field,(5,5),.8)
    for i in range(3):
        offset=cv2.resize(field[:,:,i],B.shape[1::-1],interpolation=cv2.INTER_LINEAR)
        B[:,:,i]=np.rint(B[:,:,i]+offset).clip(0,255).astype('u1')

def audit(H,B,m,r,stats):
    real=m.line<m.trueCount
    uv=m.u[m.line[real]]
    hi=m.u[-len(m.line):][real]
    lo=m.u[m.src:m.src+len(m.beta)]
    ub=r.b['uv'][r.rim]*[1,-1]+[0,1]
    upper=[];lower=[]
    for i in range(5):
        for im1,im2,a,b,record in [(H,H,uv,hi,upper),(H,B,lo,ub,lower)]:
            err=abs(_sample(im1,a)[:,:3].astype(float)-_sample(im2,b)[:,:3]).max(1)
            record.append([round(float(np.percentile(err,95)),2),int(err.max())])
        if i<4:
            H=cv2.resize(H,(len(H)//2,)*2,interpolation=cv2.INTER_AREA)
            B=cv2.resize(B,(len(B)//2,)*2,interpolation=cv2.INTER_AREA)
    stats.update(upperMipP95Max=upper,lowerMipP95Max=lower,bodyLipError=lower[0][1])
    if upper[0][0]>5:stats['flags'].append('uv_edge')
    if lower[0][0]>5:stats['flags'].append('body_border')
