from rig import *
from source import source
from PIL import Image
from scipy.spatial import cKDTree
texid=2135177059095899926
def hairfile(game,slot,hk):
 row=dict(zip(db['lstKey'],db['dictList'][8]))
 row.update(ID=str(slot),Name='Workbench18',MainAB=hk,TexAB=hk,TexD='fp'+Path(hk).stem,TexC='fp'+Path(hk).stem)
 return 'so_hair_b_fp'+str(slot),'\r\n'.join(['300','0','Assets/Illusion/assetbundle/list/characustom/00/'+'so_hair_b_fp'+str(slot)+'.bytes',','.join(db['lstKey']),','.join(row[k] for k in db['lstKey'])])+'\r\n'
def native_hair_shading():
 from color import colors
 return Path('dev/alpha.png').exists() or not Path('dev/A.npz').is_file() or np.percentile(colors.mean(1),91)<8 or np.median(colors.mean(1))>140
def pixels():
 # Hair shader multiplies the diffuse map by card colour.
 T=source()[3]
 out=Image.fromarray(T).convert('RGBA')
 alpha=Path('dev/alpha.png')
 if alpha.exists():
  with Image.open(alpha) as opacity:
   assert opacity.size==out.size
   out.putalpha(opacity.convert('L'))
 return out
def mesh():
 p,t,u,n,w,i,_=np.load('dev/locks.npz').values()
 assert len(p)<180000 and len(m.m_SubMeshes)==1
 u=u*[1,-1]+[0,1]
 n=norm(n);a,b,c=p[t].transpose(1,0,2);x,y,z=u[t].transpose(1,0,2)
 d=y-x;v=z-x
 tan=np.zeros_like(p);bit=np.zeros_like(p)
 sign=np.sign(d[:,0]*v[:,1]-d[:,1]*v[:,0])[:,None]
 for j in t.T:
  np.add.at(tan,j,((b-a)*v[:,1:2]-(c-a)*d[:,1:2])*sign)
  np.add.at(bit,j,((c-a)*d[:,:1]-(b-a)*v[:,:1])*sign)
 tan-=n*(tan*n).sum(1)[:,None]
 bad=np.linalg.norm(tan,axis=1)<1e-9
 tan[bad]=np.cross(n[bad],np.eye(3)[np.abs(n[bad]).argmin(1)])
 V=np.c_[p,n,norm(tan),np.where((np.cross(n,tan)*bit).sum(1)<0,-1,1)].astype('<f4')
 S=np.zeros(len(p),dtype=[('w','<f4',4),('i','<u4',4)])
 S['w']=w;S['i']=i
 def pad(x):return x+bytes(-len(x)%16)
 buf=pad(V.tobytes())+pad(u.astype('<f4').tobytes())+S.tobytes()
 m.m_VertexData.m_VertexCount=len(p);m.m_VertexData.m_DataSize=buf
 m.m_IndexFormat=1; m.m_IndexBuffer=t.astype('<u4').tobytes()
 sub=m.m_SubMeshes[0];sub.indexCount=t.size;sub.vertexCount=len(p)
 # Preserve the native minimum and expand for off-centre, long or moving tips.
 low,high=p.min(0),p.max(0)
 swing=(1-np.where(i==15,w,0).sum(1)).max()
 ext=np.maximum(2.,np.maximum(np.abs(low),np.abs(high))+.1+np.ptp(p[:,1])*.32*swing)
 for bound in [sub.localAABB,m.m_LocalAABB,r.m_AABB]:
  for axis,v in zip('xyz',ext):
   old=abs(getattr(bound.m_Center,axis))+getattr(bound.m_Extent,axis)
   setattr(bound.m_Center,axis,0.)
   setattr(bound.m_Extent,axis,float(max(old,v)))
 r.save()
 m.save()
def dynamics(env):
 return {o.path_id:sha(o.get_raw_data()) for o in env.objects if o.type.name=='MonoBehaviour' and root(o.read())==key}
def buildhair(game,hk,cab):
 mesh()
 bundle=e.file;old,ss=bundle.files;file=bundle.files[old]
 for o in e.objects:
  if o.type.name=='AssetBundle':ab=o
  if o.type.name=='Mesh' and o.path_id!=m.object_reader.path_id:
   obj=o.read()
   if obj.m_Name=='cf_O_hairback_09_02':
    obj.m_IndexBuffer=bytes(len(obj.m_IndexBuffer));obj.save()
 tex=file.objects[texid].read()
 tex.m_Name='fp'+Path(hk).stem
 tex.set_image(pixels(),target_format=4,mipmap_count=11);tex.save()
 mat=r.m_Materials[0].read()
 for k,v in mat.m_SavedProperties.m_TexEnvs:
  if k=='_MainTex':
   v.m_Texture.m_FileID=0;v.m_Texture.m_PathID=texid
  if k=='_ColorMask' and native_hair_shading():continue
  if k in ('_BumpMap','_DetailMask','_Occlusion','_ColorMask'):
   auxTex=v.m_Texture.read()
   col={'_BumpMap':(255,128,128,128),'_DetailMask':(128,128,128,128),'_Occlusion':(255,255,255,255),'_ColorMask':(255,0,0,255)}[k]
   img=Image.new('RGBA',(32,32),col)
   if k=='_Occlusion':
    from color import colors
    from grain24 import make
    if native_hair_shading():
     gray=np.array(pixels().convert('L').resize((1024,1024)),dtype='f')
     gain=np.clip(.84+.16*gray/max(1.,float(np.median(colors.mean(1)))),.80,1.)
     img=Image.fromarray(np.rint(gain*255).astype('uint8')).convert('RGBA')
    else:img=make('dev',colors)
    img.save('dev/grain_check.png')
    assert auxTex.m_ColorSpace==0
   auxTex.set_image(img,target_format=4,mipmap_count=max(1,min(11,min(img.size).bit_length()-2)) if k=='_Occlusion' and not native_hair_shading() else 4);auxTex.save()
 props=mat.m_SavedProperties
 props.m_Floats=[(k,{'_HighLight':.32,'_DetailScale':0.,'_Metallic':0.,'_Mesh_onoff':0.}.get(k,v)) for k,v in props.m_Floats]
 from color import tint
 for label,v in props.m_Colors:
  if label in ('_TopColor','_Color','_UnderColor'):v.r,v.g,v.b=tint
  if label=='_Specular':v.r,v.g,v.b=.048,.042,.04
 mat.save()
 d=ab.read_typetree();d['m_Name']=d['m_AssetBundleName']=hk
 name,record=next((k,v) for k,v in d['m_Container'] if k.endswith('/'+key+'.prefab'))
 start=record['preloadIndex'];tab=d['m_PreloadTable'][start:start+record['preloadSize']]
 target={'m_FileID':0,'m_PathID':texid}
 tab=[target if o['m_PathID']==-4364012955727989761 else o for o in tab]
 assert target in tab
 record['preloadIndex']=0
 d['m_PreloadTable']=tab+[target]
 d['m_Container']=[(name,record),('assets/illusion/assetbundle/prefabs/chara/tex/'+tex.m_Name+'.png',dict(preloadIndex=len(tab),preloadSize=1,asset=target))]
 ab.save_typetree(d)
 from UnityPy.streams import EndianBinaryReader
 rd=EndianBinaryReader(file.save().replace(old.encode(),cab.encode()));rd.flags=file.flags
 bundle.files={cab:rd,cab+'.resS':bundle.files[ss]}
 packed=bundle.save('lz4')

 return packed
def validate(packed,cab):
 env=UnityPy.load(packed)
 assert set(env.file.files)=={cab,cab+'.resS'}
 assert dynamics(env)==dynamics(UnityPy.load(blob)) and len(dynamics(env))==11
 obj=next(o.read() for o in env.objects if o.path_id==m.object_reader.path_id)
 h1,p1,t1=arrays(obj);p,t,u,n,w,i,_=np.load('dev/locks.npz').values()
 assert np.array_equal(p1,p.astype('f')) and np.array_equal(t1,t)
 assert np.allclose(h1.m_BoneWeights,w) and np.array_equal(h1.m_BoneIndices,i)
 assert np.allclose(h1.m_UV0,u*[1,-1]+[0,1])
 assert np.isfinite(h1.m_Tangents).all() and np.allclose(np.sum(w,axis=1),1) and i.max()<16
 mat=next(o.read() for o in env.objects if o.path_id==r.m_Materials[0].path_id)
 assert next(v.m_Texture.read().object_reader.path_id for k,v in mat.m_SavedProperties.m_TexEnvs if k=='_MainTex')==texid
 envs=dict(mat.m_SavedProperties.m_TexEnvs)
 occ=envs['_Occlusion'].m_Texture.read()
 assert (occ.m_Width,occ.m_Height)==((1024,1024) if native_hair_shading() else pixels().size) and occ.m_ColorSpace==0
 assert occ.m_MipCount==(4 if native_hair_shading() else max(1,min(11,min(pixels().size).bit_length()-2))) and np.array_equal(np.asarray(occ.image),np.asarray(Image.open("dev/grain_check.png")))
 if not native_hair_shading():assert np.array_equal(np.array(envs['_ColorMask'].m_Texture.read().image)[0,0],[255,0,0,255])
 assert obj.m_IndexFormat==1 and np.max(t)<len(p)
 assert dict(mat.m_SavedProperties.m_Floats)['_DetailScale']==0
 assert obj.m_BindPose==m.m_BindPose
 assert not any(next(o.read() for o in env.objects if o.type.name=='Mesh' and o.read().m_Name=='cf_O_hairback_09_02').m_IndexBuffer)
 for o in env.objects:
  if o.type.name=='Texture2D':
   tx=o.read()
   if tx.m_StreamData.size:assert len(tx.get_image_data())==tx.m_StreamData.size
   if o.path_id==texid:assert np.array_equal(np.asarray(tx.image),np.asarray(pixels()))
 print('verified',len(p),len(t),len(dynamics(env)))
if __name__=='__main__':
 data=buildhair(game,'chara/fp/123456789012.unity3d','CAB-'+'2'*32)
 validate(data,'CAB-'+'2'*32)






