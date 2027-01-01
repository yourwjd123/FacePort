"""Static facial graft for a single pinned HS2 head. No game writes."""
import struct, hashlib
import numpy as np
import UnityPy
from UnityPy.helpers.MeshHelper import MeshHandler
from UnityPy.streams import EndianBinaryReader
from pathlib import Path

N=4439
def sha(b):return hashlib.sha256(b).hexdigest()
def put(a,i,v):struct.pack_into('<I',a,i,int(v))
def num(a,i):return struct.unpack_from('<I',a,i)[0]
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-10)
def arrays(m):
 h=MeshHandler(m);h.process()
 return h,np.array(h.m_Vertices),np.array(h.get_triangles()[0])
def extend(o,m,mode):
 h,p,t=arrays(m)
 assert len(p)==N and t.shape==(8516,3) and len(m.m_SubMeshes)==1 and m.m_IndexFormat==0
 assert len(m.m_BindPose)==43 and not m.m_MeshCompression
 idx=bytes(m.m_IndexBuffer);blob=bytes(m.m_VertexData.m_DataSize)
 assert np.array_equal(t,np.frombuffer(idx,'<u2').reshape(-1,3))
 d=np.load('dev/'+mode+'.npz')
 final,F,uv,normals0,ring,g,use=d.values()
 src=np.arange(len(final))
 meta=dict(mode=mode,groups=np.bincount(g).tolist(),neck=len(ring),geometryHash=sha(Path('dev/'+mode+'.npz').read_bytes()),preview=sha(Path('dev/'+mode+'HD.png').read_bytes()))
 n=len(final);assert n<200000 and F.max()==n-1
 tri=F.astype('<u4')
 U=uv*[1,-1]+[0,1]
 V=np.zeros((n,10),'<f4');V[:,:3]=final;V[:,3:6]=normals0
 A,B,C=final[F].transpose(1,0,2);X,Y,Z=U[F].transpose(1,0,2)
 D=Y-X;E=Z-X;sign=np.sign(D[:,0]*E[:,1]-D[:,1]*E[:,0])[:,None]
 tangent=np.zeros_like(final);bitan=tangent.copy()
 for ind in F.T:
  np.add.at(tangent,ind,((B-A)*E[:,1,None]-(C-A)*D[:,1,None])*sign)
  np.add.at(bitan,ind,((C-A)*D[:,0,None]-(B-A)*E[:,0,None])*sign)
 normal=V[:,3:6]
 tangent-=normal*(tangent*normal).sum(1)[:,None]
 k=np.linalg.norm(tangent,axis=1)<1.e-9
 tangent[k]=np.cross(normal[k],np.eye(3)[abs(normal[k]).argmin(1)])
 V[:,6:9]=norm(tangent)
 V[:,9]=np.where((np.cross(normal,tangent)*bitan).sum(1)<0,-1,1)
 b=np.zeros(n,dtype=[('rgba','u1',4),('uv','<f4',6)])
 b['rgba']=255;b['uv'][:,:2]=U
 skin=np.zeros(n,dtype=[('w','<f4',4),('i','<u4',4)])
 skin['w'][:,0]=1;skin['i'][:,0]=30
 from scipy.spatial import cKDTree
 seam=np.load('dev/outer.npz')
 assert len(ring)==28 and np.array_equal(final[ring],seam['R'])
 assert np.allclose(V[ring,3:6],seam['N'],atol=1e-4)
 dist,c=cKDTree(p).query(final[ring])
 assert dist.max()==0 and len(np.unique(c))==28
 skin['w'][ring]=np.array(h.m_BoneWeights)[c]
 skin['i'][ring]=np.array(h.m_BoneIndices)[c]
 V[ring,3:6]=np.array(h.m_Normals)[c]
 V[ring,6:10]=np.array(h.m_Tangents)[c]
 from native_skin import apply_band
 apply_band(Path("dev"),skin,V,b,h,F)
 from binding40 import materialize
 before_bind,after_bind,rig=materialize(Path("dev"),skin,V,F,m)
 side=h.m_BindPose if hasattr(h,'m_BindPose') else m.m_BindPose
 assert abs(side[30].e00-1)<1e-6
 def pad(x):return x+bytes(-len(x)%16)
 newdata=pad(V.tobytes())+pad(b.tobytes())+skin.tobytes()
 raw=static(o,m,n)
 assert raw.count(before_bind)==1
 raw=raw.replace(before_bind,after_bind)
 bounds(raw,m,final)
 put(raw,20,tri.size);put(raw,36,n)
 vi=raw.index(blob);ii=raw.index(idx)
 assert num(raw,vi-4)==len(blob) and num(raw,vi-68)==N and num(raw,ii-4)==len(idx) and num(raw,ii-8)==0
 put(raw,ii-8,1);put(raw,vi-68,n);put(raw,vi-4,len(newdata));put(raw,ii-4,tri.nbytes)
 out=raw[:ii]+tri.tobytes()+raw[ii+len(idx):vi]+newdata+raw[vi+len(blob):]
 return bytes(out),dict(p=V[:,:3],tri=tri,vertex=sha(newdata),rig=rig,uv=U.astype('f'),meta=meta)
def static(o,m,count=None):
 raw=bytearray(o.get_raw_data());vs=m.m_Shapes.vertices
 if vs:
  hdr=b''.join(struct.pack('<9fI',*[v for item in (x.vertex,x.normal,x.tangent) for v in (item.x,item.y,item.z)],x.index) for x in vs[:4])
  pos=raw.index(hdr);assert num(raw,pos-4)==len(vs)
  deltas=np.frombuffer(raw,'<u4',count=10*len(vs),offset=pos).reshape(-1,10)
  deltas[:,:9]=0
  if count is not None:deltas[:,9]=np.minimum(deltas[:,9],count-1)
 return raw

def bounds(raw,m,p):
 lo=p.min(0)-.002;hi=p.max(0)+.002
 box=struct.pack('<6f',*((hi+lo)/2),*((hi-lo)/2))
 for a in [m.m_LocalAABB]+[s.localAABB for s in m.m_SubMeshes]:
  old=struct.pack('<6f',*[v for r in [a.m_Center,a.m_Extent] for v in [r.x,r.y,r.z]])
  if old in raw:
   assert any(old) and raw.count(old)<=len(m.m_SubMeshes)+1
   raw[:]=raw.replace(old,box)
def accessory(o,m,names):
 raw=static(o,m)
 old=bytes(m.m_VertexData.m_DataSize);n=m.m_VertexData.m_VertexCount
 buf=bytearray(old)
 arr=np.frombuffer(buf,'<f4',count=n*10).reshape(-1,10)
 assert np.array_equal(arr[:,:3],arrays(m)[1]),m.m_Name
 # Keep the object names, but suppress duplicate native eyes, tears and mouth.
 arr[:,:3]=[0,.38,0]
 return bytes(raw.replace(old,buf))
def rebuild(bundle,key,uid,mode):
 env=UnityPy.load(bundle);native=env.file;cab,stream=native.files
 f=native.files[cab];data=f.reader.bytes;hd=f.header
 assert hd.version==17 and hd.file_size==len(data) and hd.endian=='<'
 obj,=[o for o in env.objects if o.type.name=='Mesh' and o.read().m_VertexData.m_VertexCount==N and o.read().m_Name=='o_head']
 modified,expected=extend(obj,obj.read(),mode)
 data=bytearray(data);changed={};expected['parts']={}
 for o in env.objects:
  if o.type.name!='SkinnedMeshRenderer':continue
  r=o.read();root=r.m_Bones[0].read()
  while root.m_Father.path_id:root=root.m_Father.read()
  if root.m_GameObject.read().m_Name!='p_cf_head_02':continue
  names=[b.read().m_GameObject.read().m_Name for b in r.m_Bones]
  part=f.objects[r.m_Mesh.path_id]
  if part.path_id==obj.path_id:
   from binding40 import reference
   assert names==list(reference()['names']),names
   continue
  m=part.read();print(m.m_Name,flush=True)
  new=accessory(part,m,names);assert len(new)==part.byte_size
  data[part.byte_start:part.byte_start+part.byte_size]=new
  changed[part.path_id]=new;expected['parts'][part.path_id]=m.m_Name
 assert len(changed)==7
 data=bytes(data)
 diff=len(modified)-obj.byte_size
 assert len(modified)>0
 gap=bytes(-diff%8);diff+=len(gap)
 # Rewrite v17 object table while preserving unrelated bytes and alignment.
 header=bytearray(data[:hd.data_offset]);struct.pack_into('>I',header,4,len(data)+diff)
 for o in f.objects.values():
  start=o.byte_start-hd.data_offset
  sig=struct.pack('<qII',o.path_id,start,o.byte_size)
  pos=header.index(sig)
  assert header.count(sig)==1
  if o.path_id==obj.path_id:put(header,pos+12,len(modified))
  elif o.byte_start>obj.byte_start:put(header,pos+8,start+diff)
 block=bytes(header)+data[hd.data_offset:obj.byte_start]+modified+gap+data[obj.byte_start+obj.byte_size:]
 newcab='CAB-'+sha(uid.encode())[:32]
 oldpath=b'chara/38/fo_head_38.unity3d'
 assert len(key)==len(oldpath) and block.count(oldpath)==2
 def rename(b):return b.replace(cab.encode(),newcab.encode()).replace(oldpath,key.encode())
 block=rename(block)
 rd=EndianBinaryReader(block);rd.flags=f.flags
 native.files={newcab:rd,newcab+'.resS':native.files[stream]}
 packed=native.save('lz4')
 expected.update(cab=newcab,mesh=obj.path_id,delta=diff,others={o.path_id:sha(rename(changed.get(o.path_id,o.get_raw_data()))) for o in f.objects.values() if o.path_id!=obj.path_id})
 return packed,expected






