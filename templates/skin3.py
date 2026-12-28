import UnityPy,hashlib,numpy as np
from PIL import Image
from source import source
from pathlib import Path
def skin(game,key,cab):
 data=(game/'abdata/chara/30/ft_skin_f_30.unity3d').read_bytes()
 assert hashlib.sha256(data).hexdigest()=='0fcae493bb1ee1c0c9886f7c58335f71e8707ac003f228c529acefb608d52264'
 e=UnityPy.load(data);bundle=e.file;f=next(iter(bundle.files.values()))
 pix=np.array(Image.open('dev/face.png'))
 images={'t':Image.fromarray(pix).convert('RGBA'),'n':Image.open('dev/normal.png').convert('RGBA'),'o':Image.open('dev/occlusion.png').convert('RGBA')}
 keep={};names={}
 for o in e.objects:
  if o.type.name=='AssetBundle':ab=o;continue
  if o.type.name!='Texture2D':continue
  m=o.read()
  if not m.m_Name.startswith('cf_head_02_00_'):continue
  kind=m.m_Name[-1];m.m_Name='fp'+key.split('/')[-1].split('.')[0]+'_'+kind
  m.set_image(images[kind],target_format=4,mipmap_count=11);m.save()
  keep[o.path_id]=o;names[o.path_id]=m.m_Name
 d=ab.read_typetree();d['m_Name']=d['m_AssetBundleName']=key
 rows=[];tab=[]
 for k,r in d['m_Container']:
  pid=r['asset']['m_PathID']
  if pid not in keep:continue
  r['preloadIndex']=len(tab);tab.append(r['asset'])
  rows.append(('assets/illusion/assetbundle/prefabs/chara/tex/'+names[pid]+'.png',r))
 assert len(rows)==3
 d['m_Container']=rows;d['m_PreloadTable']=tab;ab.save_typetree(d)
 keep[ab.path_id]=ab;f.objects=keep
 bundle.files={cab:f}
 out=bundle.save('lz4')
 check(out,cab,key)
 return out
def check(out,cab,key):
 e=UnityPy.load(out)
 assert list(e.file.files)==[cab] and len(e.container)==3
 for k,r in e.container.items():
  m=r.read();assert Path(k).stem==m.m_Name
  if m.m_Name.endswith('_n'):assert np.array_equal(np.array(m.image.convert('RGBA')),np.array(Image.open('dev/normal.png')))
  if m.m_Name.endswith('_o'):assert np.array_equal(np.array(m.image.convert('RGB')),np.array(Image.open('dev/occlusion.png')))
  if m.m_Name.endswith('_t'):
   assert np.array_equal(np.array(m.image.convert('RGB')),np.array(Image.open('dev/face.png')))
   raw=np.frombuffer(m.get_image_data(),np.uint8).reshape(-1,4)
   assert m.m_TextureFormat==4 and m.m_MipCount>=5
   assert len(raw)==sum((m.m_Width>>i)*(m.m_Height>>i) for i in range(m.m_MipCount))
   assert np.all(raw[:,3]==255),'头部基础色缩小层透明度不一致'
 assert next(o for o in e.objects if o.type.name=='AssetBundle').read().m_Name==key
if __name__=='__main__':
 import sys
 print(len(skin(Path(sys.argv[1]),'chara/fp/0123456789.unity3d','CAB-'+'e'*32)))





