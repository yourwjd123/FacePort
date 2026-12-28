"""Rebind an explicit, annotated drive project to the edited source surface.
No GLB-name, SHA or mesh-index based choice of a character. The frozen poses
are local annotations for their original surface, not a landmark detector.
"""
from pathlib import Path
from scipy.spatial import cKDTree
import json,hashlib,shutil
import numpy as np
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parent
def need(ok,msg):
 if not ok:raise ValueError(msg)
def arr(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profile(code):
 need(code in ('full','lower'),'无法识别驱动标注')
 a=ROOT/'calibrations'/code
 for name,h in json.loads((a/'manifest.json').read_bytes()).items():
  need(Path(name).name==name and sha(a/name)==h,'驱动标注文件变化，请恢复原件')
 return a
def keys(t):return list(map(tuple,np.sort(t,axis=1)))
def difference(t,b):
 rows=set(keys(b));return np.array([k not in rows for k in keys(t)])
def save(to,file,x):np.savez(to/(file+'.npz'),**x)
def read(a,file):return json.loads((a/(file+'.json')).read_bytes())
def write(a,file,x):(a/(file+'.json')).write_text(json.dumps(x,indent=1,ensure_ascii=False,allow_nan=False),'utf8')
def tex(src,base,dst,mask):
 with Image.open(src) as art,Image.open(base) as im:
  need(art.size==mask.size and im.size==tuple(2*x for x in art.size),'标注图集分辨率与当前原图不匹配')
  im.paste(art.convert(im.mode),(0,0),mask)
  im.save(dst,compress_level=2)
def setup(stage,code):
 d=profile(code);out=stage/'drive';out.mkdir(exist_ok=True)
 orig=arr(d/'raw.npz');old=arr(d/'A.npz');neutral=arr(stage/'A.npz')
 P,T,U,H,_,G,_=old.values()
 O,Q,W,_,_,S,_=orig.values()
 p,t,u,h,r,g,_=neutral.values()
 m=len(O);n=len(p)
 assert np.array_equal(P[:m],O)
 # Rigid height only. UV correspondences must also agree in 3-D.
 du,near=cKDTree(2*u).query(W)
 hit=du<1.e-7
 msg='驱动标注与当前网格不匹配。请选用对应的原始 GLB、默认姿态与比例，或切换为静态头模。'
 need(hit.sum()>.45*m,msg)
 shift=np.median(p[near[hit]]-O[hit],axis=0)
 xyz=O+shift
 delta,ids=cKDTree(np.c_[p,u*2]).query(np.c_[xyz,W])
 need((delta<1.e-6).sum()>.40*m,msg)
 band=arr(stage/'native_band.npz')
 vm=arr(stage/'vertex_map.npz')
 # Surface edited at the jaw: use the same source UV and the closest
 # original skin point, and never transfer expression onto generated bands.
 jaw=(delta>=1.e-6)&hit
 ix=np.flatnonzero(jaw)
 choices=cKDTree(2*u).query_ball_point(W[ix],1.e-7)
 width=np.ptp(arr(d/'eyeballs.npz')['center'][:,0])
 for j,options in zip(ix,choices):
  candidates=np.array([k for k in options if vm['origin'][k]==0 and vm['region'][k]<2],int)
  if not len(candidates):continue
  distances=np.linalg.norm(xyz[j]-p[candidates],axis=1)
  if distances.min()<.30*width:ids[j]=candidates[distances.argmin()];delta[j]=0.
 valid=delta<1.e-6
 ids[~valid]=-1
 lut=np.r_[ids,n+np.arange(len(P)-m)]
 # Explicitly separate D's historical hair transfer from its eye and lip cuts.
 rem=difference(Q,T)&(S==0)
 add=difference(T,Q)
 if (d/'hair.npz').exists():rem &= difference(Q,arr(d/'hair.npz')['t'])
 mapped=ids[Q[rem]]
 need((mapped>=0).all() and not difference(mapped,t).any(),'眼口附近被裁切或被选作头发，请复核分色与裁线。')
 drop=~difference(t,mapped)
 need(drop.sum()==rem.sum() and not g[drop].any(),'眼口面不唯一或裁线进入驱动区')
 need((lut[T[add]]>=0).all(),msg)
 final=np.vstack([t[~drop],lut[T[add]]]).astype('i4')
 labels=np.r_[g[~drop],G[add]].astype('i4')
 pos=np.vstack([p,P[m:]+shift])
 uv=np.vstack([u,U[m:]/2])
 normals=np.vstack([h,H[m:]])
 assert final.min()>=0 and final.max()<len(pos) and np.isfinite(pos).all()
 protected=np.unique(np.r_[band['target'],band['top'],band['layers'].ravel(),r])
 need(not np.intersect1d(protected,mapped).size,'裁线过高，触及驱动区')
 live=np.zeros(len(P),bool);live[T.ravel()]=True
 ok=live&(lut>=0)&~np.isin(lut,protected)
 # Eyelid and mouth atlas is fitted to the same source triangles, in the
 # original upper-left quadrant. Leave neck and native normal atlas alone.
 changed=np.r_[np.linalg.norm(U[:m]-W,axis=1)>1.e-8,np.ones(len(P)-m,bool)]&ok
 selected=changed[T].any(1)|add
 need((lut[T[selected]]>=0).all(),msg)
 uv[lut[changed]]=U[changed]*.5
 with Image.open(d/'face.png') as image:w,l=image.size
 mask=np.zeros((l,w),'u1')
 for tri in np.rint(U[T[selected]]*[w,l]-.5).astype('i4'):cv2.fillConvexPoly(mask,tri,255)
 mask=cv2.dilate(mask,np.ones((7,7),'u1'))
 Image.fromarray(mask).save(out/'charts.png')
 tex(d/'face.png',stage/'face.png',out/'face.png',Image.fromarray(mask))
 save(out,'A',dict(p=pos,t=final,uv=uv,n=normals,ring=r,group=labels,use=np.arange(len(pos))))
 first=int(band['firstFace']);count=int(band['faceCount'])
 band['firstFace']=first-int(drop[:first].sum())
 s=band['firstFace']
 assert np.array_equal(final[s:s+count],t[first:first+count])
 save(out,'native_band',band)
 fmap=np.cumsum(~drop)-1;fmap[drop]=-1
 save(out,'drive_map',dict(nToFinal=np.arange(n),dToFinal=lut,nFaces=fmap,dAdded=np.flatnonzero(add),removed=np.flatnonzero(drop),protected=protected,shift=shift))
 def remap(row):return [remap(x) for x in row] if isinstance(row,list) else int(lut[row])
 for key in ['lid_pairs','lid_rims']:
  doc=remap(read(d,key));need('-1' not in str(doc),msg);write(out,key,doc)
 lashes=arr(d/'lash_map.npz')
 for k in ('vertices','anchor','tip'):lashes[k]=lut[lashes[k]]
 lookup={tuple(row):i for i,row in enumerate(final)}
 lashes['tri']=np.array([lookup[tuple(row)] for row in lashes['vertices']])
 assert np.array_equal(final[lashes['tri']],lashes['vertices'])
 save(out,'lash_map',lashes)
 # Apply the stricter of the two neck constraints once. Source motion was
 # already tapered by D; cap its length instead of multiplying two fades.
 damp=np.ones(len(pos));damp[:n]=vm['jaw_fade'];damp[protected]=0
 movement={}; clipped={}
 for key in ['close','mouth_pose','vowels','expressions']+(['brows','squint'] if code=='full' else []):
  pack=arr(d/(key+'.npz'))
  for k in list(pack):
   if not k.endswith('delta'):continue
   nk=k[:-5]+'n';a=pack[k];active=np.linalg.norm(a,axis=1)>0
   need(np.all(ok[active]),'动作范围超过有效皮肤，请恢复默认裁线与发束分组。'+key+' '+str((active&~ok).sum()))
   src=np.flatnonzero(active);dest=lut[src]
   need(len(np.unique(dest))==len(dest),'动作标注有重叠，请恢复源模型拓扑')
   delta=np.zeros_like(pos);normal=normals.copy()
   dist=np.linalg.norm(a[src],axis=1)
   cap=np.minimum(1.,damp[dest]*dist.max()/dist)
   delta[dest]=a[src]*cap[:,None]
   guide=pack[nk][src]+normals[dest]-H[src]
   normal[dest]=guide/np.maximum(1.e-10,np.linalg.norm(guide,axis=1,keepdims=True))
   assert not delta[protected].any()
   pack[k]=delta;pack[nk]=normal
   movement[key+'/'+k]=len(dest);clipped[key+'/'+k]=int((cap<1).sum())
  save(out,key,pack)
 for key in ['eyeballs']+(['overlay'] if code=='full' else []):
  z=arr(d/(key+'.npz'))
  for k in ['p','center']:
   if k in z:z[k]+=shift
  save(out,key,z)
 oral=arr(d/'oral.npz');oral['center']+=shift
 for prefix in ['tooth_','tang_']:
  for key in ('p','close','open'):oral[prefix+key]+=shift
  oral[prefix+'bounds'][0]+=shift
  oral[prefix+'stream'][:,:3]=oral[prefix+'p']
 save(out,'oral',oral)
 for item in ('iris.json','vowels.json'):shutil.copyfile(d/item,out/item)
 report=dict(code=code,removed=int(rem.sum()),added=int(add.sum()),vertices=len(pos),triangles=len(final),shift=shift.tolist(),protected=len(protected),motion=movement,clipped=clipped,neutral=sha(stage/'A.npz'),final=sha(out/'A.npz'))
 write(out,'fusion',report)
 return report
def finish(stage,dev,code):
 out=stage/'drive';d=profile(code)
 backup=dev/'neutral';backup.mkdir()
 for name in ('A.npz','face.png','native_band.npz','occlusion.png'):
  shutil.copyfile(dev/name,backup/name)
 for src in out.iterdir():shutil.copyfile(src,dev/src.name)
 tex(d/'occlusion.png',backup/'occlusion.png',dev/'occlusion.png',Image.open(out/'charts.png'))
 assert read(dev,'fusion')['final']==sha(dev/'A.npz')
 for src in (ROOT/'drivers'/code).iterdir():
  dst=dev.parent/src.name
  if src.is_dir():shutil.copytree(src,dst)
  else:shutil.copyfile(src,dst)

