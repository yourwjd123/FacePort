from package import *
from patch import readmesh
from fit import *
import UnityPy,glob,xml.etree.ElementTree as ET
with zipfile.ZipFile('FacePort03.zipmod') as z:
 assert z.testzip()==None
 xml=ET.fromstring(z.read('manifest.xml'))
 csv=z.read(z.namelist()[1]).decode().splitlines()
 row=dict(zip(csv[3].split(','),csv[4].split(','),strict=True))
 original=zipfile.ZipFile(Path(__file__).resolve().parents[1]/'inputs/cards.zip')
 orig=parse(original.read('HS2ChaF_20200620160650375.png'))[2]
 b=parse(Path('FacePort03.png').read_bytes())[2]
 for k in orig:
  if k not in {'Custom','Parameter','KKEx'}:assert b[k]==orig[k]
 def face(blocks):
  x=blocks['Custom'];i=4+int.from_bytes(x[:4],'little')
  return unpack(x[4:i]),x[i:]
 old,rem=face(orig);new,rem2=face(b)
 assert rem==rem2 and new==dict(old,headId=SLOT,skinId=SKIN)
 x=unpack(b['KKEx']);skinref=unpack(x[RES][1]['info'].pop())
 skinrows=z.read(z.namelist()[2]).decode().splitlines()
 skinrow=dict(zip(skinrows[3].split(','),skinrows[4].split(','),strict=True))
 assert int(skinrow['ID'])==int(xml.find('faceSkinInfo').get('skinID'))==skinref['Slot']==SKIN and int(skinrow['HeadID'])==SLOT and skinref['CategoryNo']==211
 ref=unpack(x[RES][1]['info'].pop())
 assert x==unpack(orig['KKEx'])
 assert ref['Property']==PROP and ref['ModID']==xml.findtext('guid')==GUID and ref['Slot']==int(row['ID'])==SLOT and ref['CategoryNo']==int(csv[0])
 print('card ok',row)
 env=UnityPy.load(z.read('abdata/'+row['MainAB']))
 for key in ['MainData','ShapeAnime','Preset','MatData']:
  assert any(Path(n).stem.lower()==row[key].lower() for n in env.container)
 results={}
 for o in env.objects:
  if o.type.name=='Texture2D':
   m=o.read()
   if m.m_StreamData.size:assert len(m.get_image_data())==m.m_StreamData.size
  if o.type.name!='SkinnedMeshRenderer':continue
  r=o.read();m=r.m_Mesh.read()
  if m.m_Name!='o_head':continue
  t=r.m_Bones[0].read()
  while t.m_Father.path_id:t=t.m_Father.read()
  q,tr,A,h=readmesh(m);d=np.load('M%d.npz'%len(q))
  assert np.array_equal(A,d['A']) and np.array_equal(tr,d['t']) and np.array_equal(h.m_UV0,d['uv'])
  assert len(r.m_Bones)==len(m.m_BindPose)==43 and np.allclose(np.sum(h.m_BoneWeights,axis=1),1,atol=.001)
  assert np.array_equal(h.m_BoneWeights,d['weights']) and np.array_equal(h.m_BoneIndices,d['indices'])
  name=t.m_GameObject.read().m_Name
  stat=metrics(d['p'],q,tr)
  stat['poseFlips']=sum(metrics(d['p']+a,q+a,tr)['flips'] for a in A)
  assert name not in results and stat['changed']>0 and stat['flips']==stat['poseFlips']==0
  results[name]=stat
  print(name,stat)
  np.save('Q%d.npy'%len(q),q)

 assert {k:v['vertices'] for k,v in results.items()}=={'p_cf_head_01':4438,'p_cf_head_01_hit':9811,'p_cf_head_00':4418,'p_cf_head_00_hit':3254}
 Path('verification.json').write_text(json.dumps(results,indent=2))
