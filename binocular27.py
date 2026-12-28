"""HS2 paired eye constraints and bounded registration retries.

Measurements live in the same aligned frame as the neutral D5 mesh. The
independent fit, native pivots, scales and centres of passing eyes are untouched.
"""
import numpy as np
from scipy.spatial.transform import Rotation

LIMIT=.12

def offset(C,R):
    pivot=C.copy()
    pivot[:,1:]=pivot[:,1:].mean(0)
    return float(np.max(np.linalg.norm(C-pivot,axis=1)/R))


class PairOffset(ValueError):
    """Only this failure is eligible for a correction. No string matching."""
    def __init__(self,facts):
        self.facts=facts
        dy,dz=abs(np.diff(np.array(facts['centers'])[:,1:],axis=0)[0])
        dimension='前后深度' if dz>dy else '上下高度'
        super().__init__(f'双眼拟合的{dimension}差较大，转轴偏心 {facts["ratio"]:.1%}，上限 {LIMIT:.0%}。'
                         '请核对左右转向、侧倾和两眼的眼角与上下睑。')


def facts(C,R,work,z):
    return dict(centers=C.tolist(),radius=float(R.min()),ratio=offset(C,R),
                center=work.center.tolist(),width=float(work.w),marks=z[:8].tolist())


def joint(C,R):
    """Nearest feasible solution for a common Y/Z pivot with one-sided travel.

    The independent fit already provides the maximum safe depth per eye.
    Moving forward would undo its clearance against the animated lids. Leave
    X/Y, radii and optical axes fixed; minimise squared posterior displacement.
    Reject large shifts or vertical mismatch instead of burying one eye.
    """
    if not (np.isfinite(C).all() and np.isfinite(R).all() and R.min()>0):return
    dy,dz=np.diff(C[:,1:],axis=0)[0]
    bound=2*(LIMIT-.003)*float(R.min())
    if abs(dy)>=bound:return
    move=abs(dz)-np.sqrt(max(0.,bound*bound-dy*dy))
    if not 0.<move<=.045*R.min():return
    after=C.copy()
    side=int(dz>0)
    after[side,2]-=move
    if offset(after,R)>LIMIT:return
    return after,dict(side=side,recess=float(move),relative=float(move/R[side]),
                      before=offset(C,R),after=offset(after,R))


def clearance(work,frames,rims,C,R,pivot):
    """Sample neutral and every D5 lid rim at the actual HS2 gaze pivots.

    Test the full border segments as well as their endpoints. The inner lining
    is deliberately inside the eyeball and is excluded. Check before lining.
    """
    rotations=Rotation.from_euler('yx',[[h,v] for h in (-18,0,18) for v in (-12,0,12)],
                                  degrees=True)
    gap=[];coverage=[]
    for j,edges in enumerate(rims):
        rim=work.v[edges,:3]
        poses=np.stack([rim]+[rim+delta[edges] for delta in frames.values()])
        origin=rotations.apply(C[j]-pivot[j])+pivot[j]
        # Minimum distance from each moving sphere centre to the lid edges.
        start=poses[:,:,0,None,:]-origin[None,None,:,:]
        edge=(poses[:,:,1]-poses[:,:,0])[:,:,None,:]
        k=np.clip(-np.sum(start*edge,axis=-1)/np.maximum(np.sum(edge*edge,axis=-1),1.e-20),0.,1.)
        gap.append(float(np.linalg.norm(start+k[...,None]*edge,axis=-1).min()-R[j]))
        coverage.append(float(R[j]-np.linalg.norm(rim[:,:,:2,None]-origin[:,:2].T,axis=2).max()))
    return dict(minGap=gap,neutralCover=coverage,frames=len(frames),directions=len(rotations))


def reliable(probe,R):
    return bool(np.isfinite(probe['minGap']+probe['neutralCover']).all()
                and min(probe['minGap'])>=0. and min(probe['neutralCover'])>0.
                and probe['frames']==39 and probe['directions']==9)


def trial_angles(o,failure,estimate):
    """Only refine well-supported offsets, and keep user-defined pose/marks."""
    if o.get('landmarks') or any(o['angles']):return []
    delta=np.diff(np.asarray(failure['centers']),axis=0)[0]
    radius=float(failure['radius'])
    if not (1.6*radius<delta[0]<6.*radius and LIMIT<failure['ratio']<.53):return []
    # Rotation convention matches geometry.transform and the pose controls.
    x,y,z=delta
    axial=np.degrees([np.arctan2(z,x),0.,-np.arctan2(y,np.hypot(x,z))])
    geo=np.asarray(estimate['angles'],float)
    if not estimate['confidence']>=.65 or not np.isfinite(geo).all():return []
    # Use the independent mirror fit to authorise a rotation. The fused
    # direction also contains the optical fit and cannot vote for itself.
    independent=np.asarray(estimate['diagnostics']['mirrorAngles'],float)
    if independent.shape!=(3,) or not np.isfinite(independent).all():return []
    observed=axial[[0,2]]; predicted=independent[[0,2]]
    overlap=np.dot(observed,predicted)
    if overlap<.24*np.dot(observed,observed):return []
    if overlap<.68*np.linalg.norm(predicted)*np.linalg.norm(observed):return []
    direction=np.zeros(3)
    for i in (0,2):
        if abs(axial[i])<.65 or geo[i]*axial[i]<=0:continue
        magnitude=min(abs(axial[i]),abs(geo[i])*1.2)
        direction[i]=np.copysign(magnitude,axial[i])
    proposals=[]
    def add(angles):
        bounded=np.clip(angles,[-10.,-3.,-7.],[10.,3.,7.])
        step=np.round(bounded*2)/2
        if np.linalg.norm(step)<.5:return
        applied=Rotation.from_euler('yxz',step,degrees=True).apply(delta)
        if np.linalg.norm(applied[1:])>=.85*np.linalg.norm(delta[1:]):return
        if any(np.allclose(step,other) for other in proposals):return
        proposals.append(step.tolist())
    # Try a conservative fraction first. Re-fit at each pose rather than
    # transforming cached eyeballs or reusing vertices of an earlier crop.
    add(direction*.80)
    add(direction)
    if estimate.get('pitchConfidence',0.)>=.65 and abs(geo[1])>=.5:
        add(direction+[0.,geo[1],0.])
    else:
        add(direction*.60)
    return proposals[:3]


def eye_anchor(o,failure,angles):
    """Re-express a rigid rotation around the observed binocular front.

    For a mesh registered around the face, rotating about the default pivot
    may displace the chin relative to the collar. Undo the measured seating
    translation before changing the pivot. Never replace an authored offset.
    """
    if o['offset']!=[0.,.07,0.]:return
    t=np.asarray(o['offset'],float)
    eye=np.mean(failure['centers'],axis=0)+[0.,0.,failure['radius']]-failure['translation']
    arm=eye-(t+[0.,.4,0.])
    delta=arm-Rotation.from_euler('yxz',angles,degrees=True).apply(arm)
    if not .001*failure['width']<np.linalg.norm(delta)<.12*failure['width']:return
    return (t+delta).tolist()
