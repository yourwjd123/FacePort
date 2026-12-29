"""Static transfer into a measured PlayHome character. No source or game meshes edited."""
from pathlib import Path
import sys,struct,json,argparse
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parent/'assets'
from bridge import strip
from neck_intersections import contacts
tau=np.pi*2
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-14)
def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
def sortphase(p,k):
    z=p[:,2]-k*p[:,1]
    x=p[:,0]
    return np.mod(np.arctan2((x-(x.min()+x.max())/2)/np.ptp(x),(z-(z.min()+z.max())/2)/np.ptp(z)),tau)
def interp(q,x,v):
    return np.stack([np.interp(q,x,col,period=tau) for col in v.T],axis=-1)
def spline(q,x,v):
    s=np.argsort(x);x=x[s];v=v[s]
    return CubicSpline(np.r_[x,x[0]+tau],np.vstack([v,v[0]]),bc_type='periodic')(q)
def circle(q,v):
    return np.c_[.5+np.sin(q)*(.028+.022*v),.938+np.cos(q)*(.028+.022*v)]

from functools import lru_cache
from scipy.optimize import least_squares
import geometry, capture, boundary20
@lru_cache(1)
def reference():
    with np.load(ROOT/'ph31_calibration.npz',allow_pickle=False) as archive:
        a=dict(archive)
    def mesh(prefix):
        return {k:a[prefix+'_'+k] for k in ['v','n','f']+(['uv'] if prefix in ('h','b') else [])}
    values={k:a[k].item() if not a[k].shape else a[k] for k in 'rim r bn q resid tip jaw k height eyes'.split()}
    r=SimpleNamespace(**values,metrics=json.loads(str(a['metrics'])),h=mesh('h'),b=mesh('b'),
                      cloth={str(k):mesh(k) for k in a['cloth']})
    assert np.max(abs(r.b['v'][r.rim]-r.r))<1.e-7
    return r

@lru_cache(1)
def body():
    with np.load(ROOT/'ph31_ritsuko.npz',allow_pickle=False) as f:
        assert np.allclose(f['bp'][f['bix']],reference().r,atol=2e-6)
        return tuple(f['b'+key] for key in ('p','t','uv','n'))

def torso():
    p,t,u,n=body()
    return SimpleNamespace(r=reference().r,b=dict(v=p,n=n,uv=u,f=t))

def cast(p, t, xy):
    a, b, c = p[t].transpose(1,0,2)
    def cross(x,y):
        return x[:,0]*y[:,1] - x[:,1]*y[:,0]
    r, s = b-a, c-a
    det = cross(r,s)
    m = det > 1.e-12
    a,b,c,r,s,det = [q[m] for q in (a,b,c,r,s,det)]
    points = []
    for coord in xy:
        q = coord-a[:,:2]
        u, v = cross(q,s)/det, cross(r,q)/det
        hit = (u>=-1.e-7)&(v>=-1.e-7)&(u+v<=1.0000001)
        if not np.any(hit):
            raise ValueError('Eye or lip landmark out of geometry')
        points.append([*coord,(a[:,2]+r[:,2]*u+s[:,2]*v)[hit].max()])
    return np.array(points)


def pose(a,r):
    scl=r.height
    eyes=r.eyes
    assert len(eyes)==2
    eyeY=np.mean([x[:,1].mean() for x in eyes]);depth=np.mean([np.max(x[:,2]) for x in eyes])
    eyeX=np.mean([abs(x[:,0].mean()) for x in eyes])
    mid=a['landmarks'][:8].mean(0)
    half=np.ptp(a['landmarks'][:8,0].reshape(2,4).mean(1))*.5
    d=a['nose'][1]-a['jaw']
    p=a['p'][np.unique(a['t'][~a['mask']])]
    jaw=p[(np.abs(p[:,1]-a['jaw'])<.15*d)&(p[:,2]>a['nose'][2]-.66*d)&(abs(p[:,0]-a['nose'][0])<.4*d)]
    top=a['p'][a['p'][:,1]>a['jaw']+2.15*d]
    if len(jaw)<3 or len(top)<3:raise ValueError('无法测量额顶或下颌，请检查导入模型与头部朝向。')
    def params(z):
        angle,gain,up,front=z
        c=np.cos(angle);s=np.sin(angle)
        rot=np.array([[-1.,0,0],[0,c,-s],[0,s,c]])
        sc=gain*scl/d
        chin=np.min(jaw@rot[:,1])
        center=.65*a['nose'][0]+.35*mid[0]
        move=np.array([sc*center,r.jaw-sc*chin+up*scl,r.tip[2]-sc*(a['nose']@rot[:,2])+front*scl])
        return rot,sc,move,chin
    def residual(z):
        angle,gain,up,front=z
        rot,sc,move,chin=params(z)
        eye=mid@rot*sc+move
        nose=a['nose']@rot*sc+move
        topY=(np.quantile(top@rot[:,1],.98)-chin)*sc
        # Hair may extend above the target crown. It never defines the skull height.
        return [(eye[1]-eyeY)/(.015*scl),(eye[2]-depth)/(.030*scl),(half*sc-eyeX)/(.012*scl),
                (nose[1]-r.tip[1])/(.025*scl),max(0,scl*.99-topY)/(.026*scl),
                angle/.12,up/.01,front/.016]
    sol=least_squares(residual,[0.,.29,0.,0.],bounds=([-.24,.21,-.024,-.04],[.24,.42,.024,.04]))
    if not sol.success or max(abs(sol.fun[:4]))>5.:raise ValueError('眼鼻比例超出律子标定范围，请校正正面朝向及双眼标记。')
    rot,sc,move,chin=params(sol.x)
    opt=a['opt']
    move[1]+=opt.get('neckTrim',0.)*r.metrics['gap']+opt.get('shift',0.)*sc
    report=dict(pitch=float(np.degrees(sol.x[0])),scale=sc,raise_mm=sol.x[2]*scl*1000,front_mm=sol.x[3]*scl*1000,
                sourceEye=(mid@rot*sc+move).tolist(),targetEye=[0.,eyeY,depth],eyeHalfWidth=half*sc,nativeEyeHalfWidth=eyeX,
                nose=(a['nose']@rot*sc+move).tolist(),targetNose=r.tip.tolist(),nativeJaw=r.jaw,chin=chin*sc+move[1],
                sourceHairToJaw=(np.max(top@rot[:,1])-chin)*sc,nativeSkullHeight=scl)
    return (rot,sc,move,chin),report
def section(a,r,opt,reg):
    rot,s,shift,_=reg
    P=a['p']@rot*s+shift;k=r.k*opt.slope
    rad=.5*np.ptp(r.r[:,0]);center=np.mean(r.r[:,0]);front=r.r[:,2].max()
    gate=smooth((P[:,2]-front+.718*rad)/(.69*rad))*smooth((1.02*rad-abs(P[:,0]-center))/(.69*rad))
    high=(r.r[:,1]+k*r.r[:,2]).max()+opt.gap*r.height
    target=a['p'][:,1]+(high+gate*opt.throat*rad-P[:,1]-k*P[:,2])/s/(rot[1,1]+rot[1,2]*k)
    return target+a['delta']
def actual(a,ht):
    tr={}
    v,t,line,idx,paths=geometry.split(a['A'],a['t'][~a['mask']],ht,tr,True,boundary20.context(a['mask'],a['opt'],a['T']))
    used,faces=np.unique(t,return_inverse=True)
    return v[used],faces.reshape(-1,3),np.searchsorted(used,line),tr,used
def options(gap=.043,slope=1.,throat=.10):
    return SimpleNamespace(gap=gap,slope=slope,throat=throat,tone=1.,neck_tone=.94,surface=.35,deocclude=.46)
def complete(A,k,base,beta,bn,points,normals,u,ix):
    # Match a real anterior arc only, build the missing posterior sector entirely from the measured PH collar.
    # Angular distance is evaluated in the same head-local cross-section for both interfaces.
    B=base.copy();B[:,2]-=k*B[:,1]
    mid=.5*(B.max(0)+B.min(0))
    q=np.unwrap(np.arctan2((A[:,0]-mid[0])/np.ptp(B[:,0]),(A[:,2]-k*A[:,1]-mid[2])/np.ptp(B[:,2])))
    if q[0]>q[-1]:q=q[::-1];ix=ix[::-1];A=A[::-1]
    q-=tau*round((q[0]+q[-1])*.5/tau)
    # Nonmonotone lateral folds are not allowed to determine the connection.
    zero=np.argmin(abs(q));lo=hi=zero
    while lo>0 and q[lo]-q[lo-1]>1e-6:lo-=1
    while hi<len(q)-1 and q[hi+1]-q[hi]>1e-6:hi+=1
    q=q[lo:hi+1];ix=ix[lo:hi+1];A=A[lo:hi+1]
    if q[0]>=-.48 or q[-1]<=.48 or q[-1]-q[0]>=tau-.12:raise ValueError('可连接前颈过短，请手动点选颈部皮肤或微调裁线。')
    gap=q[0]+tau-q[-1]
    rear=np.linspace(q[-1],q[0]+tau,int(np.ceil(gap/.062))+1)
    t=(rear-rear[0])/gap
    rim=spline(rear,beta,base)
    normal=unit(spline(rear,beta,bn))
    step0,step1=A[-1]-rim[0],A[0]-rim[-1]
    lift=np.median((A[:,1]+k*A[:,2]))-np.median(base[:,1]+k*base[:,2])
    step=step0*(1-t[:,None])+step1*t[:,None]
    nominal=np.zeros_like(rim)
    nominal[:,1]=max(.27*np.ptp(B[:,0]),lift)
    nominal[:,2]=-nominal[:,1]*.24
    # Trim the lateral bulge before reaching the central nape.
    weight=np.maximum(0.,1.-np.minimum(t,1.-t)*7)
    step=nominal+(step-nominal)*weight[:,None]
    X=(rim+step)[1:-1]
    # Rear skin borrows the hidden jaw texture sample. These are transient
    # guide points, never submitted to the GPU as unattached vertices.
    anchor=ix[abs(q).argmin()]
    line=np.r_[ix,len(points)+np.arange(len(X))]
    n=np.vstack([normals,normal[1:-1]])
    uv=np.vstack([u,np.tile(u[anchor],(len(X),1))])
    return np.vstack([points,X]),n,uv,line,np.r_[q,rear[1:-1]]%tau,len(ix)
def build(r,a,o,reg):
    rot,s,shift,src_chin=reg
    k=r.k*o.slope
    cutY=section(a,r,o,reg)
    plane=rot@np.array([0.,1.,k])
    offset=(r.r[:,1]+k*r.r[:,2]).max()+o.gap*r.height-shift[1]-k*shift[2]
    offset/=s
    pts,t,line,tr,used=actual(a,cutY)
    B=r.r;beta=sortphase(B,k);bn=r.bn
    p=pts[:,:3]@rot*s+shift;t=t[:,::-1];n=unit(pts[:,3:6]@rot)
    closed=tr['attachment']['closed']
    if closed:
        aa=sortphase(p[line],k)
        closed=np.all(np.diff(np.unwrap(aa))>0) or np.all(np.diff(np.unwrap(aa))<0)
    if closed:
        u=pts[:,6:];realArc=len(line);alpha=sortphase(p[line],k)
        if np.diff(np.unwrap(alpha)).mean()<0:line=line[::-1];alpha=alpha[::-1]
    else:
        p,n,u,line,alpha,realArc=complete(p[line],k,B,beta,bn,p,n,pts[:,6:],line)
    if not np.all(np.diff(np.unwrap(alpha))>0):raise ValueError('颈部截面折返，请调整裁线。')
    idx=np.argsort(alpha);alpha=alpha[idx];line=line[idx];A=p[line]
    if max(np.diff(np.r_[alpha,alpha[0]+tau]))>.6:raise ValueError('前颈边界过于稀疏，请检查发束分组与裁线。')
    v=(p-shift)@rot.T/s
    v[:len(pts)]=pts[:,:3]
    # Smooth the normals through the UV cut without changing source vertex positions.
    qq=np.arange(512)*tau/512
    field=unit(gaussian_filter1d(interp(qq,alpha,n[line]),4.,axis=0,mode='wrap'))
    distance,which=cKDTree(A).query(p)
    w=smooth(1-distance/(s*.062))[:,None]
    n=unit((1-w)*n+w*interp(alpha[which],qq,field))
    surfaceCount=len(p);reference=v.copy()
    P=[p];N=[n];U=[u];J=[np.full(len(p),-1,dtype=int)];W=[np.zeros(len(p))];F=[]
    anchors=np.arange(len(B))+surfaceCount
    levels=[(beta,0.)]+[(np.arange(48 if j==1 else 96 if j<4 else 192)*tau/(48 if j==1 else 96 if j<4 else 192),j/8.) for j in range(1,8)]+[(alpha,1.)]
    for num,(q,vv) in enumerate(levels):
        a0=spline(q,beta,B);b0=unit(spline(q,beta,bn));a1=interp(q,alpha,A);b1=unit(interp(q,qq,field))
        L=a1-a0
        # Hermite endpoints use the two measured normal fields. The chord component is
        # retained for sections whose tangent direction is nearly perpendicular to the bridge.
        d0=L-(L*b0).sum(1,keepdims=True)*b0
        d1=L-(L*b1).sum(1,keepdims=True)*b1
        V=a0+smooth(vv)*L+vv*(1-vv)**2*d0-vv**2*(1-vv)*d1
        no=unit(b0*(1-vv)+b1*vv)
        if 0<vv<1 and o.surface:
            # Respect the implicit Hermite surface instead of allowing the shading to
            # pivot too early. Blend only in the band interior, never at the anchors.
            dU=np.roll(V,-1,axis=0)-np.roll(V,1,axis=0)
            dV=6*vv*(1-vv)*L+(1-4*vv+3*vv*vv)*d0+(3*vv*vv-2*vv)*d1
            surf=unit(np.cross(dU,dV))
            if np.median(np.sum(no*surf,1))<0:surf=-surf
            mix=4*vv*(1-vv)*o.surface
            no=unit(no*(1-mix)+mix*unit(gaussian_filter1d(surf,len(q)/65.,axis=0,mode='wrap')))
        if vv==0:V=B;no=bn
        if vv==1:V=A;no=n[line]
        cur=np.arange(len(q))+sum(map(len,P))
        if num:F.extend(strip(cur,prev,q,prior))
        P.append(V);N.append(no);U.append(circle(q,vv))
        J.append(r.rim if vv==0 else np.full(len(q),-1,dtype=int));W.append(np.full(len(q),float(vv==0)))
        prior=q;prev=cur
    p=np.vstack(P);n=unit(np.vstack(N));u=np.vstack(U);j=np.concatenate(J);weight=np.concatenate(W)
    f=np.array(F)
    def signs(f):
        tri=p[f]
        return (unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))*unit(n[f].sum(1))).sum(1)
    if np.median(signs(f))<0:f=f[:,::-1]
    assert np.array_equal(p[anchors],B)
    assert np.all(np.isfinite(n)) and len(p)<200000 and np.median(signs(t))>.7
    info=dict(scale=s,offset=shift.tolist(),slope=k,sourceCutY=offset,rotation=rot.tolist(),cutZSlope=plane[2]/plane[1],targetSkullHeightM=r.height,nativeHeightM=r.height,chinM=src_chin*s+shift[1],nativeChinM=r.jaw,
       targetNose=(a['nose']@rot*s+shift).tolist(),nativeNose=r.tip.tolist(),sourcePoints=surfaceCount,sourceTris=len(t),bridgeTris=len(f),
       points=len(p),tris=len(t)+len(f),cutVertices=len(A),bodyAnchors=len(B),nativeRimErrorM=r.resid,bridgeReversed=int((signs(f)<0).sum()),
       minNormalAgreement=float(signs(f).min()),sourceGeometryResidualM=float(abs((p[:surfaceCount]-shift)@rot.T/s-reference).max()*s),
       sourceFront=A[0].tolist(),bodyFront=B[0].tolist())
    # Exact count of intersections involving the new surface, independent of source-only intersections.
    pf=p.astype('f').astype(float)
    tri=np.concatenate([pf[t],pf[f],r.b['v'][r.b['f']].astype(float)])
    active=np.zeros(len(tri),bool);active[len(t):len(t)+len(f)]=True
    hits={(i,k) for i,k,x in contacts(tri,active,len(t)+len(f))}
    info['bridgeIntersections']=len(hits)
    ids=np.where(tri[:len(t)].min(1)[:,1]<B[:,1].max()+.002)[0]
    other=np.concatenate([tri[ids],tri[len(t)+len(f):]])
    act=np.arange(len(other))<len(ids)
    info['sourceBodyIntersections']=len({(i,k) for i,k,x in contacts(other,act,len(ids)) if k>=len(ids)})
    info.update(attachment=tr["attachment"],realArc=realArc,rearSamples=len(A)-realArc,keptOriginal=int(np.sum(used<len(a["p"]))),sourcePoints=len(pts))
    return SimpleNamespace(target=cutY,trueCount=len(pts),p=p,n=n,u=u,t=np.vstack([t,f]),j=j,w=weight,info=info,alpha=alpha,beta=beta,line=line,scale=s,dist=distance,ix=which,src=surfaceCount)
def trim(m,r):
    # Drop the transient extension support vertices, retain every real scalp point and skin UV seam.
    used,ft=np.unique(m.t,return_inverse=True)
    assert np.array_equal(used,np.r_[np.arange(m.trueCount),np.arange(m.src,len(m.p))])
    m.t=ft.reshape(-1,3)
    for name in ('p','n','u','j','w'):setattr(m,name,getattr(m,name)[used])
    m.info.update(points=len(m.p),tris=len(m.t))
    guard=np.r_[np.where(m.dist[:m.trueCount]<1.e-7)[0],np.arange(m.trueCount,len(m.p))]
    assert np.max(abs(m.p[m.j>=0]-r.b['v'][m.j[m.j>=0]]))<1.e-7
    return guard

