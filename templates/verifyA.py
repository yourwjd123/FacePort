from mesh11 import *
import library as lib
import zipfile,xml.etree.ElementTree as ET
def verify(card,mod,initial,exp,guid,key,slot):
 a,b=lib.validate(initial),lib.validate(card)
 for k in a[2]:
  if k not in ('Parameter','Custom','KKEx'):assert b[2][k]==a[2][k]
 assert lib.unpack(b[2]['Parameter'])==dict(lib.unpack(a[2]['Parameter']),fullname='Workbench18 动态发型')
 def tail(v):return v[4+num(v,0):]
 def bodydata(v):
  c=tail(v[2]['Custom']);return lib.unpack(c[4:4+num(c,0)]),tail(c)
 ao,ar=bodydata(a);bo,br=bodydata(b)
 assert bo==dict(ao,skinId=slot+3) and ar==br and b[3]==dict(a[3],headId=slot,skinId=slot+1)
 from color import tint
 block=tail(tail(b[2]['Custom']))
 back=lib.unpack(block[4:4+num(block,0)])['parts'][0]
 assert back['id']==slot+2 and all(np.allclose(back[k][:3],tint) for k in ('baseColor','topColor','underColor'))
 mi=lib.manifest(mod);ci=lib.info(card)
 assert mi['guid']==ci['guid']==guid and mi['slots']==ci['slots']==[str(slot),str(slot+1)]
 refs=[lib.unpack(v) for v in lib.unpack(b[2]['KKEx'])[lib.RES][1]['info']]
 assert [(v['Property'],v['CategoryNo'],v['ModID'],v['Slot']) for v in refs]==[('ChaFileFace.headId',210,guid,slot),('ChaFileFace.skinId',211,guid,slot+1),('ChaFileHair.HairBack',300,guid,slot+2),('ChaFileBody.skinId',231,guid,slot+3)]
 with zipfile.ZipFile(mod) as z:
  assert not z.testzip() and len(z.namelist())==9
  def row(i,cat):
   csv=z.read(z.namelist()[i]).decode().splitlines()
   assert csv[0]==str(cat)
   return dict(zip(csv[3].split(','),csv[4].split(','),strict=True))
  hd=row(1,210);skin=row(2,211)
  dynamic=Path('dev/generic.npz').is_file()
  assert dynamic==('drive' in exp)
  if dynamic:assert hd['ShapeAnime']=='cf_anmShapeHead_02' and hd['Preset']=='preset_head_02'
  assert hd['MainAB']==key and hd['MainData']=='p_cf_head_02' and hd['ID']==skin['HeadID']==str(slot)
  assert skin['ID']==str(slot+1) and skin['MainTex']==exp['name']+'_t' and skin['MainAB']==exp['sk']
  from skin3 import check
  check(z.read('abdata/'+exp['sk']),exp['sc'],exp['sk'])
  hair=row(4,300)
  assert hair['ID']==str(slot+2) and hair['MainData']=='p_c_hair_b_09_00' and hair['MainAB']==exp['hk']
  from hairbundle import validate
  validate(z.read('abdata/'+exp['hk']),exp['hc'])
  import body
  bd=row(7,231);assert bd['ID']==str(slot+3) and bd['MainAB']==exp['bk'] and bd['MainTex']=='fp'+Path(exp['bk']).stem+'_t'
  body.check(z.read('abdata/'+exp['bk']),exp['bc'],exp['bk'],'Tone')
  env=UnityPy.load(z.read('abdata/'+key))
 assert set(env.file.files)=={exp['cab'],exp['cab']+'.resS'}
 for label in ('MainData','ShapeAnime','MatData','Preset'):
  assert any(Path(n).stem.lower()==hd[label].lower() for n in env.container)
 assert len(env.objects)==len(exp['others'])+1
 active=[]
 for o in env.objects:
  if o.path_id==exp['mesh']:m=o.read()
  else:assert sha(o.get_raw_data())==exp['others'][o.path_id]
  if o.type.name=='Texture2D':
   tex=o.read()
   if tex.m_StreamData.size:assert len(tex.get_image_data())==tex.m_StreamData.size
  if o.type.name=='SkinnedMeshRenderer':
   r=o.read()
   if r.m_Mesh.path_id!=exp['mesh']:continue
   assert len(r.m_Bones)==43
   root=r.m_Bones[0].read()
   while root.m_Father.path_id:root=root.m_Father.read()
   active.append(root.m_GameObject.read().m_Name)
 assert active==['p_cf_head_02']
 h,p,t=arrays(m);s=m.m_SubMeshes[0]
 n=len(p)
 assert n==s.vertexCount==len(exp['p']) and s.indexCount==t.size and t.max()==n-1
 assert np.array_equal(p,exp['p']) and np.array_equal(t,exp['tri']) and sha(bytes(m.m_VertexData.m_DataSize))==exp['vertex']
 assert np.isfinite(p).all() and np.allclose(np.sum(h.m_BoneWeights,axis=1),1,atol=.001)
 assert np.max(h.m_BoneIndices)<43 and np.min(h.m_BoneIndices)>=0
 assert m.m_IndexFormat==1 and np.all(np.array(h.m_BoneIndices)[:,0]==30)
 assert np.array_equal(np.array(h.m_UV0),exp['uv'])
 assert np.allclose(np.linalg.norm(h.m_Normals,axis=1),1,atol=.001)
 assert np.isfinite(h.m_Tangents).all()
 for o in env.objects:
  if o.path_id in exp['parts']:
   assert np.ptp(arrays(o.read())[1],axis=0).max()==0
 if dynamic:
  from drivers.generic.mesh11 import check as check_drive
  drive=check_drive(env,Path('dev'),exp['drive'])
 else:
  for v in m.m_Shapes.vertices:assert v.index<n and v.vertex.x==v.vertex.y==v.vertex.z==0
 import preview
 from PIL import Image
 with Image.open('dev/face.png') as atlas:preview.T=np.asarray(atlas.convert('RGB'))
 uv=np.array(h.m_UV0)*[1,-1]+[0,1]
 view_p,view_t,view_n=p,t,np.asarray(h.m_Normals)
 if dynamic:
  from drivers.generic.ocular import preview as preview_globes
  view_p,view_t,view_n,uv=preview_globes(Path('dev'),'rest',p,t,view_n,uv)
 Image.fromarray(np.hstack([preview.draw(view_p,view_t,ang,sz=410,mode='source',attrs=uv,ns=view_n,zoom=.414,center=(0,.651,.06)) for ang in (0,.75,1.57,3.14)])).save(mod.parent/'preview.png')
 report=dict(vertices=n,triangles=len(t),indexBits=32,parts=list(exp['parts'].values()),vertexHash=exp['vertex'],objectGrowth=exp['delta'])
 if dynamic:report['drive']=drive
 return report








