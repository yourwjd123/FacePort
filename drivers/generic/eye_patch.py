"""Patch only this head's two eye meshes, four eye transforms and native head shape tracks."""
from pathlib import Path
import json,struct
import numpy as np
from scipy.spatial.transform import Rotation
from .eye_fit import eye_parts,read_mesh,bind_center
from UnityPy.helpers.MeshHelper import MeshHandler

TRACKS={'cf_s_Eye_ty','cf_s_Eye_tz'}
TRACKS.update('cf_s_'+piece+'_'+s for s in 'LR' for piece in ('Eye_tx','Eye_rz','Eye_sx','Eye_sy','EyePos_rz'))

def _vec(x):return np.array([x.x,x.y,x.z])
def _poses(m):
    return np.array([[[getattr(q,'e'+str(i)+str(j)) for j in range(4)] for i in range(4)] for q in m.m_BindPose],dtype='<f4')
def _replace(data,old,new):
    if len(old)!=len(new) or data.count(old)!=1:raise ValueError('眼球资源二进制布局不符')
    return data.replace(old,new)
def _read_shape(o):
    b=bytearray(o.read().m_Script.encode('utf8','surrogateescape'))
    n=struct.unpack_from('<I',b)[0]
    pos=4;tracks={}
    for i in range(n):
        k=b[pos];pos+=1
        name=b[pos:pos+k].decode('utf8');pos+=k
        frames=struct.unpack_from('<I',b,pos)[0];pos+=4
        a=np.frombuffer(b,'<f4',count=frames*10,offset=pos).reshape(-1,10)
        assert np.array_equal(a[:,0].view('<i4'),np.arange(frames))
        assert name not in tracks
        tracks[name]=a
        pos+=40*frames
    assert pos==len(b) and TRACKS<=set(tracks)
    return b,tracks

def _pivots(d):
    # HS2's active skeleton supports separate X but shared Y/Z eye tracking.
    # Keep the optical centres fitted independently. Only the gaze pivot shares Y/Z.
    ans=d['center'].copy()
    ans[:,1:]=ans[:,1:].mean(axis=0)
    if np.max(np.linalg.norm(ans-d['center'],axis=1)/d['radius'])>.12:
        raise ValueError('双眼位置偏差过大，请校正头模朝向或复核两侧眼缘')
    return ans
def _eye_parameters(env,d,tracks,parts):
    import library
    a,=[o for o in env.objects if o.type.name=='TextAsset' and o.read().m_Name=='preset_head_02']
    params=library.unpack(a.read().m_Script.encode('utf8','surrogateescape'))['shapeValueFace']
    def at(name,i,row):
        # 25 linear key samples in the stock cf_customhead controller.
        b=tracks['cf_s_'+name][:,row]
        return float(np.interp((len(b)-1)*params[i],np.arange(len(b)),b))
    sx=at('FaceBase_sx',0,7)
    fz=at('FaceUp_tz',1,3)
    fy=at('FaceUp_ty',2,2)
    edits={}
    for i,s in enumerate('LR'):
        tr,rest=_hierarchy(parts[s][0],i)
        loc={}
        while tr.m_Father.path_id:
            loc[tr.m_GameObject.read().m_Name]=_vec(tr.m_LocalPosition)
            tr=tr.m_Father.read()
        root=loc['cf_J_FaceBase'];center=_pivots(d)[i]
        base=center-root-loc['cf_J_FaceRoot']-loc['cf_J_FaceUp_ty']-loc['cf_J_FaceUp_tz']
        # Compensate only eye pose tracks, leaving face, neck, hair and all shared assets untouched.
        offset=np.array([(center[0]-root[0])*(1./sx-1),loc['cf_J_FaceUp_ty'][1]-fy,loc['cf_J_FaceUp_tz'][2]-fz])
        edits.update({
            'cf_s_Eye_tx_'+s:(1,base[0]+offset[0]),
            'cf_s_Eye_ty':(2,base[1]+offset[1]),
            'cf_s_Eye_tz':(3,base[2]+offset[2]),
            'cf_s_Eye_rz_'+s:(6,0.),
            'cf_s_EyePos_rz_'+s:(6,0.),
            'cf_s_Eye_sx_'+s:(7,1./sx),
            'cf_s_Eye_sy_'+s:(8,1.)})
    assert set(edits)==TRACKS
    state=dict(shapeFace012=params[:3],scaleX=sx,faceUpY=fy,faceUpZ=fz)
    return edits,state

def _shape(o,env,d,parts):
    # Recenter all six optical controls on the custom head without moving the gaze pivot.
    from binding40 import eye_curve
    raw=o.get_raw_data()
    b,tracks=_read_shape(o);before=bytes(b)
    edits,state=_eye_parameters(env,d,tracks,parts)
    for name,(i,value) in edits.items():
        assert len(tracks[name])==25
        tracks[name][:,i]=eye_curve(name,i,value,d) if d['socketControls'] else value
    state['socketControls']=d['socketControls']
    return _replace(raw,before,bytes(b)),state

def _controller_center(r,i,tracks,state):
    # Evaluate the active 02 preset from the packed joint hierarchy and animation tracks.
    tr,rest=_hierarchy(r,i)
    loc={}
    while tr.m_Father.path_id:
        loc[tr.m_GameObject.read().m_Name]=_vec(tr.m_LocalPosition)
        tr=tr.m_Father.read()
    s='LR'[i];sx=state['scaleX'];base=loc['cf_J_FaceBase']
    from binding40 import initial
    def value(name,i):return initial(tracks[name][:,i],name)
    assert abs(sx*value('cf_s_Eye_sx_'+s,7)-1.)<1e-6
    up=loc['cf_J_FaceUp_ty'].copy();up[1]=state['faceUpY']
    uz=loc['cf_J_FaceUp_tz'].copy();uz[2]=state['faceUpZ']
    pos=np.array([value('cf_s_Eye_tx_'+s,1),value('cf_s_Eye_ty',2),value('cf_s_Eye_tz',3)])
    return loc['cf_J_FaceRoot']+base+np.array([sx,1,1])*(up+uz+pos+loc['cf_J_Eye_s_'+s])
def _asset(env):
    obj,=[o for o in env.objects if o.type.name=='TextAsset' and o.read().m_Name=='cf_anmShapeHead_02']
    return obj
def _hierarchy(r,i):
    # Local rest transforms in this specific, hash-checked 02 prefab are axis aligned.
    tr=r.m_Bones[2*i].read();items={}
    while True:
        name=tr.m_GameObject.read().m_Name
        assert name not in items
        assert np.allclose(_vec(tr.m_LocalScale),1.,atol=1.e-5)
        assert np.max(np.abs(_vec(tr.m_LocalRotation)))<1e-5
        items[name]=tr
        if not tr.m_Father.path_id:break
        tr=tr.m_Father.read()
    s='LR'[i]
    assert list(items)[:4]==['cf_J_eye_rs_'+s,'cf_J_look_'+s,'cf_J_EyePos_rz_'+s,'cf_J_Eye_s_'+s]
    return items['cf_J_Eye_s_'+s],sum(_vec(x.m_LocalPosition) for x in items.values())
def _data(dev):
    with np.load(Path(dev)/'eyeballs.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    report=json.loads((Path(dev)/'binding40.json').read_bytes())
    # A failed surface correspondence must not move only the globes.
    d['socketControls']=bool({3,4}.issubset(report['bones']))
    return d
def _local(d,i):
    faces=d['t'][d['group']==i]
    ids=np.unique(faces)
    assert np.array_equal(ids,np.arange(ids[0],ids[-1]+1)) and len(ids)==148
    return d['p'][ids],faces-ids[0],d['uv'][ids],d['n'][ids],d['tangent'][ids]

def patch_eyes(env,dev):
    d=_data(dev);parts=eye_parts(env)
    obj=_asset(env)
    edits={obj.path_id:_shape(obj,env,d,parts)[0]}
    objects={o.path_id:o for o in env.objects}
    for i,s in enumerate('LR'):
        r,m=parts[s]
        v,t,uv,n,tg=_local(d,i)
        p,tri,origin,_,_=read_mesh(m)
        assert np.array_equal(t,tri) and np.allclose(origin,uv*[1,-1]+[0,1],atol=1e-7)
        assert len(m.m_BindPose)==4 and not m.m_Shapes.vertices
        tr,rest=_hierarchy(r,i)
        center=d['center'][i]
        assert np.linalg.norm(rest-bind_center(m,i))<1.e-5
        # The shared skeleton's Eye_s translation is zero. Make the private prefab identical.
        # All initial translation lives on the actual Eye_t tracks in cf_anmShapeHead_02.
        shift=tr.m_Father.read()
        assert shift.m_GameObject.read().m_Name=='cf_J_Eye_t_'+s
        old_s=_vec(tr.m_LocalPosition)
        new_t=_vec(shift.m_LocalPosition)+old_s+_pivots(d)[i]-rest
        for transform,new in ((tr,np.zeros(3)),(shift,new_t)):
            raw=transform.object_reader.get_raw_data()
            old=_vec(transform.m_LocalPosition)
            assert raw[28:40]==np.asarray(old,'<f4').tobytes()
            edits[transform.object_reader.path_id]=raw[:28]+np.asarray(new,'<f4').tobytes()+raw[40:]

        obj=objects[r.m_Mesh.path_id]
        raw=obj.get_raw_data()
        # Retain names and references to both native iris and gaze bones.
        poses=_poses(m);patched=poses.copy()
        assert np.allclose(poses[:,:3,:3],np.eye(3),atol=1e-5)
        for k in (0,1):
            patched[k*2:k*2+2,:3,3]-=_pivots(d)[k]-bind_center(m,k)
        raw=_replace(raw,poses.tobytes(),patched.tobytes())
        old=bytes(m.m_VertexData.m_DataSize)
        a=bytearray(old)
        block=np.frombuffer(a,'<f4',count=10*len(p)).reshape(-1,10)
        assert np.array_equal(block[:,:3],p) and len(a)==len(p)*80
        block[:,:3]=v;block[:,3:6]=n;block[:,6:]=tg
        # A tiny opposite-eye influence in the source would twist the socket under disconjugate gaze.
        # No pupil joint weights on this native bundle. Pupil scale/colour/offset are material settings.
        weight=np.frombuffer(a,dtype=[('w','<f4',4),('b','<u4',4)],offset=48*len(p),count=len(p))
        assert (weight['b'][:,0]==i*2).all() and np.min(weight['w'][:,0])>.97
        weight['w']=0.;weight['w'][:,0]=1.
        weight['b']=0;weight['b'][:,0]=2*i
        raw=_replace(raw,old,a)
        # Conservative full-sphere bounds for turned poses.
        bounds=struct.pack('<6f',*center,*([d['radius'][i]+.003]*3))
        for box in [m.m_LocalAABB,*[sub.localAABB for sub in m.m_SubMeshes]]:
            prior=struct.pack('<6f',*_vec(box.m_Center),*_vec(box.m_Extent))
            assert prior in raw or bounds in raw
            if prior in raw:
                assert raw.count(prior)<=2
                raw=raw.replace(prior,bounds)
        edits[obj.path_id]=raw
    assert len(edits)==7 and all(len(b)==objects[q].byte_size for q,b in edits.items())
    return edits

def verify_eyes(env,dev):
    d=_data(dev);parts=eye_parts(env)
    a=_asset(env)
    proof,state=_shape(a,env,d,parts)
    assert proof==a.get_raw_data()
    _,tracks=_read_shape(a)
    reports={}
    for i,s in enumerate('LR'):
        r,m=parts[s];v,t,uv,n,tg=_local(d,i)
        actual=read_mesh(m)
        assert np.array_equal(actual[0],v) and np.array_equal(actual[1],t)
        assert np.allclose(actual[2]*[1,-1]+[0,1],uv,atol=1.e-7)
        assert np.array_equal(actual[3],n) and np.array_equal(actual[4],tg)
        _,pivot=_hierarchy(r,i)
        assert np.linalg.norm(bind_center(m,i)-pivot)<1.e-6
        assert np.linalg.norm(_pivots(d)[i]-pivot)<1.e-6
        pose=_controller_center(r,i,tracks,state)
        assert np.linalg.norm(pose-pivot)<1.e-6
        assert np.linalg.norm(_vec(m.m_LocalAABB.m_Center)-d['center'][i])<1.e-6
        h=MeshHandler(m);h.process()
        inds=np.array(h.m_BoneIndices);weights=np.array(h.m_BoneWeights)
        assert (inds[:,0]==2*i).all() and (weights[:,0]==1.).all()
        assert np.allclose(weights[:,1:],0.)
        assert len(r.m_Materials)==1
        mat=r.m_Materials[0].read()
        assert mat.m_Name=='c_m_eye_02'
        assert {'_MainTex','_Texture2','_Texture3','_Texture4'}<=set(dict(mat.m_SavedProperties.m_TexEnvs))
        j=np.argmin(np.linalg.norm(uv-.5,axis=1));offset=v[j]-pivot
        points=[]
        for y,x in [(0,0),(-24,0),(24,0),(0,-17),(0,17)]:
            q=Rotation.from_euler('yx',[y,x],degrees=True).apply(offset)+pivot
            points.append(q.tolist())
            assert abs(np.linalg.norm(q-pivot)-np.linalg.norm(offset))<1e-6
        assert points[1][0]<points[0][0]<points[2][0] and points[3][1]>points[0][1]>points[4][1]
        reports[s]=dict(material=mat.m_Name,bone=r.m_Bones[i*2].read().m_GameObject.read().m_Name,pivot=pivot.tolist(),opticalCenter=d['center'][i].tolist(),
                        predictedControllerCenter=pose.tolist(),bindOffset=float(np.linalg.norm(bind_center(m,i)-pivot)),poleSweeps=points)
    return dict(kind='D4.1 native archive readback + analytical rotation',tracked=sorted(TRACKS),state=state,eyes=reports)
