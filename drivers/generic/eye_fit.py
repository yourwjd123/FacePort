"""Place native rotating eyeballs under isolated eyelid paths in head bind coordinates."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from UnityPy.helpers.MeshHelper import MeshHandler

def eye_parts(env):
    out={}
    for o in env.objects:
        if o.type.name!='SkinnedMeshRenderer':continue
        r=o.read()
        if not r.m_Bones:continue
        m=r.m_Mesh.read()
        if m.m_Name not in ('o_eyebase_L','o_eyebase_R'):continue
        q=r.m_Bones[0].read()
        while q.m_Father.path_id:q=q.m_Father.read()
        if q.m_GameObject.read().m_Name!='p_cf_head_02':continue
        s=m.m_Name[-1]
        assert s not in out
        out[s]=(r,m)
    if set(out)!=set('LR'):raise ValueError('未找到左右原生眼球')
    return out
def read_mesh(m):
    h=MeshHandler(m);h.process()
    return np.array(h.m_Vertices),np.array(h.get_triangles()[0]),np.array(h.m_UV0),np.array(h.m_Normals),np.array(h.m_Tangents)
def bind_center(m,side):
    q=m.m_BindPose[side*2]
    return -np.array([q.e03,q.e13,q.e23])
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def fit_shell(x,upper,lower,common):
    # Normalization makes all regularization terms eye-relative.
    margin=np.vstack((upper,lower))
    lo,hi=margin[:,0].min(),margin[:,0].max()
    width=hi-lo
    if width<=1.e-8:raise ValueError('眼缘宽度异常')
    def ordered(a):
        if a[0,0]>a[-1,0]:a=a[::-1]
        xi,i=np.unique(a[:,0],return_index=True)
        return np.interp(xs,xi,a[i,1])
    xs=np.linspace(lo,hi,81)
    a,b=ordered(upper),ordered(lower)
    aperture=np.maximum(0.,a-b)
    if aperture.max()<.03*width:raise ValueError('请使用双眼睁开的中性模型')
    w=aperture**2
    xc=np.average(xs,weights=w)
    yc=np.average((a+b)*.5,weights=w)
    o=np.array([xc,yc,np.percentile(x[:,2],96)])
    v=(x-o)/width
    ring=(margin-o)/width
    def residual(z):
        c=z[:3];r=common/width
        dr=np.linalg.norm(v-c,axis=1)-r
        dr2=np.linalg.norm(ring-c,axis=1)-r
        # Favor inset near each rim; reprojection of full eye must still span the slit.
        xy=np.linalg.norm((ring-c)[:,:2],axis=1)
        return np.r_[dr-.019,1.9*np.minimum(dr2-.017,0),7.*np.minimum(r-.035-xy,0),
                     .68*c[1],.4*c[0]]
    z=least_squares(residual,[0.,0.,-.68],bounds=([-.29,-.13,-1.6],[.29,.13,-.30]),loss='soft_l1',f_scale=.04).x
    center=o+z[:3]*width
    radius=common
    # Project an unconstrained centre onto the intersection of corner discs.
    # The robust fit can otherwise sacrifice an isolated, recessed canthus.
    mid=(margin[:,:2].min(0)+margin[:,:2].max(0))*.5
    def covers(xy):
        return np.max(np.linalg.norm(margin[:,:2]-xy,axis=1)) <= radius-.018*width
    if not covers(center[:2]):
        if not covers(mid):raise ValueError('眼裂比例异常，请校正眼角和上下眼睑。')
        lo,hi=0.,1.
        for _ in range(18):
            t=(lo+hi)/2
            if covers(mid+t*(center[:2]-mid)):lo=t
            else:hi=t
        center[:2]=mid+lo*(center[:2]-mid)
    rdiff=np.linalg.norm(margin-center,axis=1)-radius
    if rdiff.min()<width*.004:
        # Back off until no neutral rim point lies inside the mathematical sphere.
        dz=np.sqrt(np.maximum(0,(radius+.004*width)**2-np.sum((margin[:,:2]-center[:2])**2,1)))
        center[2]=min(center[2],np.min(margin[:,2]-dz))
    rdiff=np.linalg.norm(margin-center,axis=1)-radius
    clearance=radius-np.linalg.norm((margin-center)[:,:2],axis=1)
    if clearance.min()<.001*width or np.median(rdiff)>.32*width:raise ValueError('眼表偏离球面过大，请复核眼角和睑缘')
    # The two pupil centres come from their own opening centroid. No colour image is required.
    pole=(o[:2]-center[:2])/radius
    pole[1]+=.045*aperture.max()/radius
    pole=np.r_[pole,np.sqrt(1.-pole@pole)]
    info=dict(center=center.tolist(),radius=float(radius),axis=pole.tolist(),width=float(width),
              contactClearance=np.percentile(rdiff,[0,50,100]).tolist(),xyReserve=float(clearance.min()))
    return center,radius,pole,info

def adapt(m,side,c,r,pole):
    v,t,uv,n,tg=read_mesh(m)
    piv=bind_center(m,side)
    rays=v-piv
    dist=np.linalg.norm(rays,axis=1)
    valid=dist>np.median(dist)*.5
    # Native iris centre is the mesh UV pole. Rotate all geometry without sliding any UVs.
    j=np.argmin(np.linalg.norm(uv-.5,axis=1))
    forward=unit(rays[j])
    turn,_=Rotation.align_vectors(pole[None],forward[None])
    rays=unit(rays)
    a=np.arccos((rays@forward).clip(-1,1))
    # Roll the very back of the native hemisphere behind the equator for off-axis gaze.
    # Central rings, including iris and pupil textures, retain their original angular sampling.
    start=np.deg2rad(59.)
    end=np.deg2rad(90.)
    target=a+np.deg2rad(32.)*np.clip((a-start)/(end-start),0.,1.)**1.5
    lat=unit(rays-(rays@forward)[:,None]*forward)
    q=turn.apply(np.cos(target)[:,None]*forward+np.sin(target)[:,None]*lat)
    q[~valid]=0.
    p=c+r*q
    n=q.copy();n[~valid]=-pole
    tg[:,:3]=turn.apply(tg[:,:3])
    tg[:,:3]=unit(tg[:,:3]-n*np.sum(n*tg[:,:3],axis=1)[:,None])
    assert np.allclose(np.linalg.norm(tg[:,:3],axis=1),1.)
    return p,t,uv,n,tg,j

def assemble(env,dev):
    """Fit the checked native topology to the measured optical axes; no GLB template."""
    parts=eye_parts(env)
    with np.load(dev/'ocular.npz',allow_pickle=False) as spec:
        C,R,A=spec['center'],spec['radius'],spec['axis']
    P=[];F=[];G=[];U=[];N=[];T=[]
    for i,s in enumerate('LR'):
        v,f,u,n,tangent,j=adapt(parts[s][1],i,C[i],R[i],A[i])
        F.extend(f+len(P));G.extend([i]*len(f));P.extend(v);N.extend(n);T.extend(tangent);U.extend(u*[1,-1]+[0,1])
    return dict(p=np.float32(P),t=np.int32(F),uv=np.array(U),n=np.float32(N),group=np.int32(G),center=C,radius=R,tangent=np.float32(T))
