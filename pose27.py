"""Read-only pose diagnostics for a failed binocular fit.

Coordinates are calibrated before clipping. Only a rotation is proposed.
No landmark, source vertex or manual setting is rewritten by this module.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)


def _cloud(p,tri,origin,width):
    # Work in face widths from the nasal tip. Limit the depth of the support
    # and the chance that a dense eyebrow, hair card or earring dominates.
    xyz=(p-origin)/width
    region=(abs(xyz[:,0])<.47)&(abs(xyz[:,1])<.46)&(abs(xyz[:,2]+.19)<.28)
    t=tri[region[tri].any(1)]
    if len(t)<85:raise ValueError('正面几何不足')
    v=xyz[t]
    normal=_unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
    normal=np.where(normal[:,2:]<0,-normal,normal)
    q=v.mean(1)
    ok=(abs(q[:,0])<.43)&(abs(q[:,1])<.41)&(q[:,2]<.055)&(q[:,2]>-.387)&(normal[:,2]>.22)
    q=q[ok];normal=normal[ok]
    # Bound density by an isotropic grid, averaging positions and normals
    # for all triangles in each occupied cell. UV splits are irrelevant.
    _,j=np.unique(np.rint(q/.013).astype(np.int32),axis=0,return_inverse=True)
    j=j.ravel()
    counts=np.bincount(j)
    if len(counts)<135:raise ValueError('可用的正面采样不足')
    def reduce(a):
        return np.stack([np.bincount(j,c)/counts for c in a.T],axis=1)
    q=reduce(q);n=_unit(reduce(normal))
    return q,n


def _mirror(q,n,direction,steps):
    """Robust point-to-plane ICP between a surface and its own reflection.

    Estimate only the two slopes and the offset of a single mirror plane.
    The centre and geometry of the failed spheres never become constraints.
    """
    x,y,z=q.T
    # Pair the nasal ridge, orbits, upper cheeks and lower cheeks.
    region=(abs(x)<.34)&(y>-.24)&(y<.335)&(z>-.325)
    p=q[region];u=n[region]
    if len(p)<95:raise ValueError('缺少双侧眼眶及面颊')
    tree=cKDTree(q)
    a=_unit(np.asarray(direction,float))
    h=0.
    for it in range(steps+1):
        dist=p@a-h
        r=p-2*dist[:,None]*a
        rn=u-2*(u@a)[:,None]*a
        d,j=tree.query(r)
        w=n[j]
        delta=r-q[j]
        err=(delta*w).sum(1)
        dot=(rn*w).sum(1)
        good=(d<(.08 if it<4 else .055))&(dot>.54)&(abs(dist)>.013)
        if good.sum()<85:raise ValueError('双侧对称面约束不足')
        med=float(np.median(abs(err[good])))
        if it==steps:break
        # Refine in the tangent basis of the normal. Residuals are in face
        # widths. Robust weights reject occlusions and unilateral expressions.
        dy=_unit(np.array([0.,1.,0.])-a[1]*a)
        basis=np.stack((dy,np.cross(a,dy)),axis=1)
        wn=w@a
        J=np.column_stack([-2*((p@basis)*wn[:,None]+dist[:,None]*(w@basis)),2*wn])
        noise=np.clip(1.9*med,.0025,.025)
        weight=good*dot.clip(0,1)**2/(1+(err/noise)**2)/(1+(d/.03)**2)
        H=J.T@(J*weight[:,None])
        if np.linalg.cond(H)>1.e5:raise ValueError('镜像平面不稳定')
        update=np.linalg.solve(H,-J.T@(weight*err))
        a=_unit(a+basis@update[:2].clip(-.085,.085))
        h+=float(np.clip(update[2],-.03,.03))
    # Report independent support on both sides, avoiding a nasal ridge on
    # its own being mistaken for a complete bilateral observation.
    g=good&(np.abs(err)<.016)
    support=np.array([[int((g&(s*dist>.065)&b).sum()) for s in (-1,1)]
                      for b in (p[:,1]>.12,p[:,1]<.08)])
    return dict(axis=a,offset=h,support=support,error=med,coverage=float(g.mean()))


def _angles(a):
    return np.degrees([np.arctan2(a[2],a[0]),0.,-np.arctan2(a[1],np.hypot(a[0],a[2]))])


def _sagittal(q):
    """Sagittal inclinations of bridge, inner cheek, malar and jaw strips."""
    x,y,z=q.T
    angles=[]
    for u in (-.247,-.169,-.098,0.,.098,.169,.247):
        for lo,hi in ((-.188,.159),(-.106,.276),(-.19,.31)):
            ends=[]
            for v in (lo,hi):
                rho=((x-u)/.048)**2+((y-v)/.056)**2
                ids=np.flatnonzero(rho<1)
                if len(ids)<4:break
                # Sample a local front surface. Median plane depth rejects
                # dark, disconnected lashes and resists different densities.
                pts=q[ids]
                med=np.median(pts[:,2])
                near=abs(pts[:,2]-med)<.055
                if near.sum()<4:break
                a=pts[near]
                design=np.column_stack((np.ones(len(a)),a[:,0]-u,a[:,1]-v))
                beta=np.linalg.lstsq(design,a[:,2],rcond=None)[0]
                if np.linalg.norm(beta[1:])>2.5:break
                ends.append(beta[0])
            angles.append(np.degrees(np.arctan2(ends[1]-ends[0],hi-lo)) if len(ends)==2 else np.nan)
    return np.array(angles)


@lru_cache(maxsize=1)
def _reference():
    import miwa24,landmarks
    data=miwa24.head()
    p=data['p']
    c,w=landmarks.frame(p)
    tip=c-np.array([0,.073*w,0.])
    return _sagittal(_cloud(p,data['t'],tip,w)[0])


def _pitch(q,correction):
    # Mirroring cannot determine absolute pitch. Compare only the slopes
    # of paired sagittal sections to the unmodified game reference.
    R=Rotation.from_euler('yxz',correction,degrees=True)
    vote=_reference()-_sagittal(R.apply(q))
    ok=np.isfinite(vote)&(abs(vote)<26.)
    if ok.sum()<9:return 0.,0.,int(ok.sum()),None
    median=np.median(vote[ok])
    spread=float(np.median(abs(vote[ok]-median)))
    left,right=vote[:9],vote[-9:].reshape(3,3)[::-1].ravel()
    both=np.isfinite(left+right)
    agreement=float(np.median(abs(left[both]-right[both]))) if both.sum()>=4 else 15.
    confidence=min(1.,ok.sum()/17.)*np.exp(-.5*((spread/4.)**2+(agreement/5.)**2))
    return float(median),float(confidence),int(ok.sum()),spread


def _estimate(A,f,mask,failure):
    import landmarks
    centers=np.asarray(failure['centers'],float)
    radius=float(failure['radius'])
    if not (centers.shape==(2,3) and np.isfinite(centers).all() and
            np.isfinite(radius) and radius>0 and centers[1,0]>centers[0,0]):
        raise ValueError('无法核对左右眼球中心')
    axis=centers[1]-centers[0]
    eye=_unit(axis)
    face=f[~np.asarray(mask,dtype=bool)]
    if not len(face):raise ValueError('缺少可测量的非发束表面')
    p=A[:,:3]
    center,w=landmarks.frame(p[np.unique(face)])
    if not (.21<np.linalg.norm(axis)/w<.65 and .053<radius/w<.235 and eye[0]>.92):
        raise ValueError('眼球中心或半径超出面部尺度')
    tip=center-np.array([0,.073*w,0.])
    q,n=_cloud(p,face,tip,w)
    first=_mirror(q,n,[1.,0.,0.],13)
    second=_mirror(q,n,eye,13)
    angle=lambda a,b:float(np.degrees(np.arccos(np.clip(a@b,-1,1))))
    mismatch=angle(first['axis'],second['axis'])
    normal=_unit(first['axis']+second['axis'])
    discrepancy=angle(normal,eye)
    coverage=min(first['coverage'],second['coverage'])
    med=max(first['error'],second['error'])
    support=np.minimum(first['support'],second['support'])
    # Check three independent pieces of evidence: the mirror fit, its
    # stability from a second seed, and agreement with the eye direction.
    score=min(1.,coverage/.78)*min(1.,support.min()/35.)
    score*=np.exp(-.5*((med/.012)**2+(mismatch/2.4)**2+(discrepancy/6.0)**2))
    score*=np.exp(-.5*(max(abs(first['offset']),abs(second['offset']))/.075)**2)
    # The fitted centre vector is useful for the optical constraint when it
    # agrees with the actual surface. It is not evidence for absolute pitch.
    eye_weight=.55*np.exp(-.5*(discrepancy/8.)**2)
    optical=_unit((1-eye_weight)*normal+eye_weight*eye)
    proposed=_angles(optical)
    pitch,pitch_conf,samples,scatter=_pitch(q,proposed)
    pitch_conf*=min(1.,coverage/.78)
    raw=proposed.copy();raw[1]=pitch
    # Pitch is weakly observable. A change does not itself improve common
    # pivot eccentricity: leave small or disputed estimates alone.
    if pitch_conf>=.76 and abs(pitch)>3.:
        proposed[1]=np.sign(pitch)*(abs(pitch)-2.)*pitch_conf
    bounded=np.clip(proposed,[-9.,-4.,-8.],[9.,4.,8.])
    if np.linalg.norm(raw[[0,2]])>13.:score*=.3
    if np.linalg.norm(bounded)>10.:bounded*=10./np.linalg.norm(bounded)
    correction=np.round(bounded,3)
    r=Rotation.from_euler('yxz',correction,degrees=True)
    before=float(np.linalg.norm(axis[1:])/(2*radius))
    after=float(np.linalg.norm(r.apply(axis)[1:])/(2*radius))
    report=dict(eyeAngles=_angles(eye).tolist(),mirrorAngles=_angles(normal).tolist(),
                axisAgreementDeg=discrepancy,seedDifferenceDeg=mismatch,
                surfaceCoverage=coverage,mirrorResidual=med,support=support.tolist(),
                pitchSamples=samples,pitchScatterDeg=scatter,
                observedRatio=before,projectedRatio=after,
                normalizedEyeSpan=float(np.linalg.norm(axis)/w))
    return dict(angles=correction.tolist(),rawAngles=raw.tolist(),confidence=float(score),
                pitchConfidence=float(pitch_conf),diagnostics=report)


def estimate(A,f,T,mask,o,failure):
    """Recommend a bounded EXTRA rigid rotation [yaw,pitch,roll], in degrees.

    Compose R_extra * R_current with scipy's extrinsic 'yxz' convention.
    T and o are accepted to match the preparation API. No texture, saved
    marker or file identity can override the measured bilateral geometry.
    The projected ratio is diagnostic only. Always refit and validate.
    """
    try:
        return _estimate(A,f,mask,failure)
    except (ValueError,KeyError,TypeError,FloatingPointError,np.linalg.LinAlgError) as err:
        return dict(angles=[0.,0.,0.],rawAngles=[0.,0.,0.],confidence=0.,
                    pitchConfidence=0.,diagnostics=dict(reason=str(err)))
