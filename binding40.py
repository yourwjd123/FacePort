"""HS2 private head rig. Keep the authored vertices; move the inverse bind frames."""
from pathlib import Path
from functools import lru_cache
import hashlib,json
import numpy as np

# Calibrated game hierarchy, not imported model indices.
ROOT=30
SEAM=(23,24,26,30,38)
SIDES=(('L',3,(0,1,2,40)),('R',4,(5,9,10,11)))
SHAPE={'Eye_ty':(19,2),'Eye_tz':(21,3),'Eye_tx':(20,1),'Eye_rz':(24,6),
       'EyePos_rz':(24,6),'Eye_sx':(22,7),'Eye_sy':(23,8)}

def endpoint(name):
    return SHAPE[name.removeprefix('cf_s_').removesuffix('_L').removesuffix('_R')]

@lru_cache(maxsize=1)
def reference():
    with np.load(Path(__file__).resolve().parent/'assets/bind40.npz',allow_pickle=False) as f:
        d={n:f[n] for n in f.files}
    assert d['names'][ROOT]=='cf_J_FaceRoot_s' and d['params'].shape==(59,)
    assert d['rest'].shape==(43,4,4) and np.allclose(d['rest'][ROOT],np.eye(4),atol=1e-6)
    return d

def initial(track,name):
    param,_=endpoint(name)
    u=reference()['params'][param]*24.
    return float(np.interp(u,np.arange(25),track))

def eye_curve(name,column,neutral,d):
    """The eyelids follow EyePos, not the separately rotating eye / pupil joints."""
    param,c=endpoint(name)
    assert c==column
    raw=reference()[name].astype(float)
    if c==6:
        raw=np.unwrap(raw,period=360.)
    offset=raw-initial(raw,name)
    # Taper travel to the optical radius of this particular import. A full
    # original-controller sweep is excessive for narrow eyes or a shallow socket.
    if c<=3:
        scale=float(np.clip(np.min(d['radius'])/.18,.42,1.))
        limit=scale*{19:.023,20:.024,21:.015}[param]
        offset*=min(.62,limit/max(abs(offset).max(),1.e-8))
    elif c==6:
        # Avoid rotating the socket back to its original angle as Eye_rz moves.
        # A small counter rotation keeps gaze travel close to the original range.
        offset*=.075 if 'EyePos' in name else .31
    else:
        offset*=min(.52,.145/max(abs(offset).max(),1.e-8))
    curve=(neutral+offset).astype('<f4')
    assert abs(initial(curve,name)-neutral)<2e-6 and np.ptp(curve)>1e-5
    return curve

def joint_frames(dev):
    cal=reference()
    rest=cal['rest'].copy()
    if (dev/'generic.npz').is_file():
        from drivers.generic.eye_patch import _pivots
        from scipy.spatial.transform import Rotation
        with np.load(dev/'ocular.npz',allow_pickle=False) as d:
            pivots=_pivots(d)
        for (side,eye,children),center in zip(SIDES,pivots):
            # EyePos is a sibling of the four lid joints. Factor out its
            # original counter rotation before moving the common parent.
            key='cf_s_EyePos_rz_'+side
            angle=initial(np.unwrap(cal[key].astype(float),period=360.),key)
            rot=np.eye(4)
            rot[:3,:3]=Rotation.from_euler('z',angle,degrees=True).as_matrix()
            socket=np.eye(4)
            socket[:3,3]=center
            kids=list(children)
            rest[kids]=socket@rot@np.linalg.inv(rest[eye])@rest[kids]
            rest[eye]=socket
    assert np.isfinite(rest).all() and np.min(np.linalg.det(rest[:,:3,:3]))>.25
    return rest

def pose_bytes(m):
    return np.array([[[getattr(q,'e'+str(i)+str(j)) for j in range(4)]
                      for i in range(4)] for q in m.m_BindPose],dtype='<f4')

def digest(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()

def materialize(dev,skin,V,F,mesh):
    from mapping40 import apply
    baseline=skin.copy()
    before=digest(V)
    mapping=apply(dev,skin,V,F)
    assert digest(V)==before
    stay=np.unique(np.where(((baseline['w']>0)&(baseline['i']!=ROOT)).any(axis=1))[0])
    with np.load(dev/'native_band.npz',allow_pickle=False) as a:
        protected=np.unique(np.r_[stay,a['target'],a['top'],a['layers'].ravel()])
    assert np.array_equal(skin[protected],baseline[protected]),'颈部原生权重被改写'
    ids=skin['i'];w=skin['w']
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1.000001
    assert np.max(abs(w.sum(1)-1))<1e-5 and ids.max()<43
    facial=np.flatnonzero(np.any((ids!=ROOT)&(w>0),axis=1))
    facial=np.setdiff1d(facial,protected)
    assert not np.any(np.isin(ids[facial],(23,24,26,38))&(w[facial]>0))
    used=np.unique(ids[facial][w[facial]>0])
    movable=used[used!=ROOT].astype(int)
    rest=joint_frames(dev)
    old=pose_bytes(mesh)
    new=old.copy()
    new[movable]=np.linalg.inv(rest[movable]).astype('<f4')
    assert np.array_equal(old[list(SEAM)],new[list(SEAM)])
    # The workbench never changes vertex positions, normals, tangents, UVs or
    # expression deltas in order to compensate the native customizer pose.
    matrices=rest@new
    error=float(np.max(abs(matrices[np.r_[movable,ROOT]]-np.eye(4))))
    assert error<1e-6
    check=dict(mapped=int(len(facial)),bones=movable.tolist(),collar=len(protected),
               neutralMatrixError=error,weights=digest(skin),bind=digest(new),mapping=mapping)
    (dev/'binding40.json').write_text(json.dumps(check,ensure_ascii=False,indent=2,
        default=lambda v:v.tolist()),'utf8')
    np.savez_compressed(dev/'skin40.npz',indices=ids,weights=w,protected=protected,bind=new)
    return old.tobytes(),new.tobytes(),check

def verify(dev,m,h,expected):
    actual=pose_bytes(m)
    assert digest(actual)==expected['bind']
    with np.load(dev/'skin40.npz',allow_pickle=False) as d:
        ix=d['indices'];w=d['weights']
        assert np.array_equal(actual,d['bind'])
        assert np.array_equal(ix,np.asarray(h.m_BoneIndices)) and np.array_equal(w,np.asarray(h.m_BoneWeights))
        protected=d['protected']
    assert np.allclose(w.sum(1),1,atol=1e-5) and np.isfinite(w).all() and w.min()>=0
    X=joint_frames(dev)@actual
    active=np.zeros(len(w),bool)
    active[protected]=True
    v=np.asarray(h.m_Vertices)
    neutral=np.zeros_like(v,dtype=float)
    for column in range(4):
        M=X[ix[:,column]]
        neutral+=(np.einsum('nij,nj->ni',M[:,:3,:3],v)+M[:,:3,3])*w[:,column,None]
    drift=np.linalg.norm(neutral-v,axis=1)
    assert drift[~active].max()<2e-6
    return dict(expected,neutralVertexError=float(drift[~active].max()))
