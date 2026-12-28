import UnityPy,hashlib,numpy as np
from PIL import Image
from source import source
from pathlib import Path
def pixels(mode):return {'t':Image.open('dev/body.png').convert('RGBA')}
def skin(game,key,cab,mode):
 data=(game/'abdata/chara/00/ft_skin_b_00.unity3d').read_bytes()
 assert hashlib.sha256(data).hexdigest()=='a90de4a3b53ca654161d3806f2340644f636d8730ea1cd14e9c8cc019f424267'
 e=UnityPy.load(data);bundle=e.file;f=next(iter(bundle.files.values()))
 images=pixels(mode)
 keep={};names={}
 for o in e.objects:
  if o.type.name=='AssetBundle':ab=o;continue
  if o.type.name!='Texture2D':continue
  m=o.read()
  if m.m_Name!='cf_body_00_t':continue
  kind=m.m_Name[-1];m.m_Name='fp'+key.split('/')[-1].split('.')[0]+'_'+kind
  m.set_image(images[kind],target_format=4,mipmap_count=11 if kind=='t' else 10)
  assert m.m_TextureSettings.m_WrapU==0 and m.m_TextureSettings.m_WrapV==0
  m.m_TextureSettings.m_WrapV=1
  m.save()
  keep[o.path_id]=o;names[o.path_id]=m.m_Name
 d=ab.read_typetree();d['m_Name']=d['m_AssetBundleName']=key
 rows=[];tab=[]
 for k,r in d['m_Container']:
  pid=r['asset']['m_PathID']
  if pid not in keep:continue
  r['preloadIndex']=len(tab);tab.append(r['asset'])
  rows.append(('assets/illusion/assetbundle/prefabs/chara/tex/'+names[pid]+'.png',r))
 assert len(rows)==1
 d['m_Container']=rows;d['m_PreloadTable']=tab;ab.save_typetree(d)
 keep[ab.path_id]=ab;f.objects=keep
 bundle.files={cab:f}
 out=bundle.save('lz4')
 check(out,cab,key,mode)
 return out
def check(out,cab,key,mode):
 e=UnityPy.load(out)
 assert list(e.file.files)==[cab] and len(e.container)==1
 images=pixels(mode)
 for k,r in e.container.items():
  m=r.read();assert Path(k).stem==m.m_Name
  assert (m.m_TextureSettings.m_WrapU,m.m_TextureSettings.m_WrapV)==(0,1)
  assert np.array_equal(np.array(m.image.convert('RGBA')),np.array(images[m.m_Name[-1]]))
 assert next(o for o in e.objects if o.type.name=='AssetBundle').read().m_Name==key

def csv(game,key,uid,slot):
 import library,native09
 b=(game/'abdata/list/characustom/00.unity3d').read_bytes()
 assert hashlib.sha256(b).hexdigest()=='83e777a8945575f21ccbbca1d6a13822ff3549c540ff8375cd3d4573daf7aa3a'
 d=library.unpack(native09.asset(b,'ft_skin_b_00'))
 assert d['categoryNo']==231
 fields=d['lstKey'];row=dict(zip(fields,d['dictList'][0]))
 assert row['MainTex']=='cf_body_00_t'
 row.update(ID=str(slot),Name='FP Tone',MainAB=key,MainTex='fp'+uid[20:]+'_t')
 name='ft_skin_b_fp'+uid
 return name,'\r\n'.join(['231','0','Assets/Illusion/assetbundle/list/characustom/00/'+name+'.bytes',','.join(fields),','.join(row[k] for k in fields)])+'\r\n'

