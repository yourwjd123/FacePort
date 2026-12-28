from pathlib import Path
import json,zipfile,cv2,numpy as np,UnityPy
folder=max(Path('成品/A').iterdir())
rep=json.loads(Path('dev',folder.name,'report.json').read_bytes())
a=np.load('dev/A.npz')
uv=a['uv'][a['ring']]
from geometry import BU,B,BF,R,cKDTree
dist,ix=cKDTree(R).query(B)
edges=np.vstack([BF[:,[0,1]],BF[:,[1,2]],BF[:,[2,0]]])
edges=edges[(dist[edges]<1e-5).all(1)]
edges=np.unique(np.sort(edges,axis=1),axis=0)
pairs=[]
for k in range(len(R)):
 q=edges[np.all(np.sort(ix[edges],1)==sorted([k,(k+1)%len(R)]),axis=1)]
 assert len(q)==1,(k,q)
 i,j=q[0]
 if ix[i]!=k:i,j=j,i
 pairs.append([BU[i],BU[j]])
bu=np.array(pairs)
if Path('dev/native_band.npz').exists() and bool(np.load('dev/native_band.npz')['material']):
 from native_skin import source_segments,native
 ref=native()
 uv=source_segments(ref,ref['ix'])
else:
 uv=np.stack([uv,np.roll(uv,-1,axis=0)],axis=1)
def read(key,pts):
 with zipfile.ZipFile(next(folder.glob('*.zipmod'))) as z:
  env=UnityPy.load(z.read('abdata/'+rep[key]))
 tx=next(o.read() for o in env.objects if o.type.name=='Texture2D' and o.read().m_Name.endswith('_t'))
 if key=='bodyKey':assert tx.m_TextureSettings.m_WrapV==1 and tx.m_TextureSettings.m_WrapU==0
 assert tx.m_TextureFormat==4 and tx.m_MipCount>=5
 data=tx.get_image_data()
 assert np.all(np.frombuffer(data,np.uint8)[3::4]==255),key
 w=tx.m_Width;offset=0;out=[]
 s=np.linspace(0,1,15)[None,:,None]
 q=(pts[:,:1]*(1-s)+pts[:,1:]*s).reshape(1,-1,2)
 for n in range(5):
  img=np.frombuffer(data,np.uint8,w*w*4,offset).reshape(w,w,4)[::-1]
  if not n:assert np.array_equal(img[:,:,:3],np.asarray(tx.image.convert('RGB')))
  out.append(cv2.remap(img,(q*w-.5).astype('f'),None,1,borderMode=cv2.BORDER_REPLICATE)[0,:,:3].astype(int))
  offset+=w*w*4;w//=2
 return np.array(out)
err=np.abs(read('texturePath',uv)-read('bodyKey',bu)).max((1,2))
print('mip RGB',err)
Path('dev/mips.json').write_text(json.dumps(dict(maxRGB=err.tolist(),samplesPerLevel=420)))
assert err[0]==0 and err.max()<=3


