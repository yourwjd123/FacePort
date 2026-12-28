from pathlib import Path
import struct,io,uuid,msgpack,zipfile
from PIL import Image, ImageDraw
GUID='local.faceport.f3bf9a.tripo03'
SLOT=782031
SKIN=782032
PROP='ChaFileFace.headId'
RES='com.bepis.sideloader.universalautoresolver'
AB='chara/fp/fp_head_03.unity3d'
def unpack(b):return msgpack.unpackb(b,strict_map_key=False)
def pack(x):return msgpack.packb(x,use_bin_type=True,use_single_float=True)
def parse(a):
 i=8
 while True:
  tag=a[i+4:i+8];i+=12+int.from_bytes(a[i:i+4],'big')
  if tag==b'IEND':break
  if i>=len(a):raise ValueError('PNG')
 end=i;i+=4
 def string():
  nonlocal i
  n=0
  for k in range(5):
   c=a[i];i+=1;n|=(c&127)<<(7*k)
   if c<128:break
  i+=n;return a[i-n:i]
 assert string().decode()=='【AIS_Chara】'
 string();i+=4+int.from_bytes(a[i:i+4],'little')
 string();uid=string();assert len(uid)==36
 prefix=a[end:i-36]
 n=int.from_bytes(a[i:i+4],'little');h=unpack(a[i+4:i+4+n]);start=i+12+n
 assert len(a)-start==int.from_bytes(a[start-8:start],'little')
 return prefix,h,{e['name']:a[start+e['pos']:start+e['pos']+e['size']] for e in h['lstInfo']}
def card(a):
 prefix,h,b=parse(a)
 c=b['Custom'];n=int.from_bytes(c[:4],'little');f=c[4:4+n]
 assert unpack(f)['headId']==1 and f.count(pack('headId')+pack(1))==1
 f=f.replace(pack('headId')+pack(1),pack('headId')+pack(SLOT))
 skin=unpack(f)['skinId']
 assert f.count(pack('skinId')+pack(skin))==1
 f=f.replace(pack('skinId')+pack(skin),pack('skinId')+pack(SKIN))
 b['Custom']=struct.pack('<I',len(f))+f+c[4+n:]
 x=unpack(b['KKEx']);lst=x[RES][1]['info']
 assert not any(unpack(y)['Property']==PROP for y in lst)
 lst.append(pack(dict(ModID=GUID,Slot=SLOT,LocalSlot=100000000+SLOT,Property=PROP,CategoryNo=210)))
 lst.append(pack(dict(ModID=GUID,Slot=SKIN,LocalSlot=100000000+SKIN,Property='ChaFileFace.skinId',CategoryNo=211)))
 b['KKEx']=pack(x)
 pa=unpack(b['Parameter']);pa['fullname']='FP03 '+pa['fullname'];b['Parameter']=pack(pa)
 data=b''
 for e in sorted(h['lstInfo'],key=lambda v:v['pos']):
  block=b[e['name']];e['pos']=len(data);e['size']=len(block);data+=block
 header=pack(h)
 pic=Image.open(io.BytesIO(a)).convert('RGBA')
 draw=ImageDraw.Draw(pic);draw.rectangle((0,pic.height-25,pic.width,pic.height),fill='#183839')
 draw.text((8,pic.height-21),'FP03  /  BASE PORTRAIT',fill='white')
 buf=io.BytesIO();pic.save(buf,format='PNG')
 result=buf.getvalue()+prefix+str(uuid.uuid4()).encode()+struct.pack('<I',len(header))+header+struct.pack('<Q',len(data))+data
 _,_,out=parse(result)
 assert out==b and unpack(out['Custom'][4:4+len(f)])['headId']==SLOT
 return result
def mod(bundle,table):
 d=unpack(table)
 assert d['categoryNo']==210
 row=dict(zip(d['lstKey'],d['dictList'][1]))
 assert row['MainData']=='p_cf_head_01'
 row.update(ID=str(SLOT),Name='FacePort 03',MainManifest='abdata',MainAB=AB)
 csv='\r\n'.join(['210','0','Assets/Illusion/assetbundle/list/characustom/00/fo_head_faceport03.bytes',','.join(d['lstKey']),','.join(row[k] for k in d['lstKey'])])+'\r\n'
 xml=f'<manifest schema-ver="1"><guid>{GUID}</guid><name>FacePort 03</name><version>0.3.0</version><author>FacePort</author><game>HoneySelect2</game><faceSkinInfo skinID="{SKIN}" headID="{SLOT}" headGUID="{GUID}"/></manifest>'
 with zipfile.ZipFile('FacePort03.zipmod','w',compression=zipfile.ZIP_STORED) as z:
  z.writestr('manifest.xml',xml)
  z.writestr('abdata/list/characustom/00/fo_head_faceport03.csv',csv)
  skin=unpack(Path('ft_skin_f_00.bin').read_bytes())
  row=dict(zip(skin['lstKey'],skin['dictList'][11]))
  assert row['HeadID']=='1' and skin['categoryNo']==211
  row.update(ID=str(SKIN),HeadID=str(SLOT),Name='FacePort 03 Skin')
  lines=['211','0','Assets/Illusion/assetbundle/list/characustom/00/ft_skin_f_faceport03.bytes',','.join(skin['lstKey']),','.join(row[k] for k in skin['lstKey'])]
  z.writestr('abdata/list/characustom/00/ft_skin_f_faceport03.csv','\r\n'.join(lines)+'\r\n')
  z.write(bundle,'abdata/'+AB)

if __name__=='__main__':
 mod('fp_head_03.unity3d',Path('fo_head_00.bin').read_bytes())
 with zipfile.ZipFile(Path(__file__).resolve().parents[1]/'inputs/cards.zip') as z:
  name='HS2ChaF_20200620160650375.png'
  out=card(z.read(name))
  print(unpack(parse(out)[2]['Parameter'])['fullname'])
  Path('FacePort03.png').write_bytes(out)
