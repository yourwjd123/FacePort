"""Offline static GLB import. No external URI resolution."""
import numpy as np,io,struct,json,cv2,base64
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from inspect_mesh import normals
def unit(n):
 return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-14)
def require(value,msg='GLB 数据不完整或格式不支持'):
 if not value:raise ValueError(msg)
class FaceTags(np.ndarray):
 """Preserve boolean compatibility while retaining user-selectable primitive ranges."""
 def __new__(cls,flags,parts):
  result=np.asarray(flags,dtype=bool).view(cls)
  result.parts=parts
  return result
 def __array_finalize__(self,parent):
  self.parts=getattr(parent,'parts',())
  self.alpha=getattr(parent,'alpha',None)

def _warn(info,text):
 if info is not None and text not in info.setdefault('warnings',[]):info['warnings'].append(text)

def _layout(weights,size):
 # Partition the usable region, retaining the reserved lower collar. Split
 # neighboring materials by visible surface area and native texel demand.
 result={}
 def place(items,x,y,w,h):
  if len(items)==1:
   require(w>8 and h>8,'材质过多，请合并小材质或减小贴图尺寸差异')
   result[items[0]]=(x,y,w,h);return
  total=sum(weights[j] for j in items)
  cumulative=np.cumsum([weights[j] for j in items])[:-1]
  k=int(np.argmin(np.abs(cumulative-total*.5)))+1
  share=np.clip(cumulative[k-1]/total,.24,.76)
  if w>=h:
   edge=int(round(w*share))
   place(items[:k],x,y,edge,h);place(items[k:],x+edge,y,w-edge,h)
  else:
   edge=int(round(h*share))
   place(items[:k],x,y,w,edge);place(items[k:],x,y+edge,w,h-edge)
 place(sorted(weights,key=weights.get,reverse=True),0,0,size,int(.875*size))
 return result

def load(raw,info=None):
 try:return _load(raw,info)
 except (IndexError,KeyError,TypeError,struct.error,RecursionError,OverflowError,np.linalg.LinAlgError) as e:
  raise ValueError('无法解析 GLB 的网格、贴图或变换，请确认使用标准三角网格和内嵌基础色贴图。') from e

def _load(raw,info):
 require(len(raw)>=28,'文件不完整，请重新导出 GLB 2.0')
 if info is not None:info.update(parts=[],warnings=[]);info.pop('alpha',None)
 magic,version,length,size,kind=struct.unpack_from('<5I',raw)
 require(magic==0x46546c67 and version==2 and length==len(raw) and kind==0x4e4f534a)
 d=json.loads(raw[20:20+size]);length,kind=struct.unpack_from('<II',raw,20+size)
 require(kind==0x004e4942)
 buf=memoryview(raw)[28+size:28+size+length]
 def view(i):
  b=d['bufferViews'][i];start=b.get('byteOffset',0);end=start+b['byteLength']
  require(b['buffer']==0 and 0<=start<end<=len(buf) and 'EXT_meshopt_compression' not in b.get('extensions',{}),'请导出不带 Meshopt 的内嵌 GLB')
  return buf[start:end],b.get('byteStride')
 def attr(i,dim):
  a=d['accessors'][i];require('bufferView' in a and 'sparse' not in a and 0<a['count']<=6000000)
  v,stride=view(a['bufferView']);typ=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5122:'<i2',5121:'u1',5120:'i1'}[a['componentType']])
  require(a['type']==('SCALAR' if dim==1 else 'VEC'+str(dim)))
  x=np.ndarray((a['count'],dim),typ,v,offset=a.get('byteOffset',0),strides=(stride or typ.itemsize*dim,typ.itemsize)).astype(float)
  require(np.isfinite(x).all())
  return x/np.iinfo(typ).max if a.get('normalized') else x
 parts=[];texs={};masks={};seen=set();total=0;rows=[];face_count=0
 def node(index,parent):
  nonlocal total,face_count
  require(index not in seen);seen.add(index)
  ob=d['nodes'][index];m=np.eye(4)
  if 'matrix' in ob:m=np.array(ob['matrix']).reshape(4,4).T
  else:
   m[:3,:3]=Rotation.from_quat(ob.get('rotation',[0,0,0,1])).as_matrix()*ob.get('scale',[1,1,1])
   m[:3,3]=ob.get('translation',[0,0,0])
  m=parent@m
  for j in ob.get('children',[]):node(j,m)
  if 'mesh' not in ob:return
  mesh=d['meshes'][ob['mesh']]
  for prim in mesh['primitives']:
   if prim.get('mode',4)!=4:
    _warn(info,'已忽略非三角图元，请确认所有可见部件。');continue
   require('KHR_draco_mesh_compression' not in prim.get('extensions',{}),'请先将 Draco 压缩模型导出成普通 GLB')
   a=prim['attributes'];p=attr(a['POSITION'],3)@m[:3,:3].T+m[:3,3]
   total+=len(p);require(total<1600000,'模型超过 160 万个顶点，请适度减面')
   f=(attr(prim['indices'],1).astype(int) if 'indices' in prim else np.arange(len(p))).reshape(-1,3)
   require(len(f)>0,'存在空网格，请清理后导出')
   require(f.min()>=0 and f.max()<len(p))
   if np.linalg.det(m[:3,:3])<0:f=f[:,::-1]
   n=unit(attr(a['NORMAL'],3)@np.linalg.inv(m[:3,:3])) if 'NORMAL' in a else normals(p,f)
   idx=prim.get('material',-1);mat=d['materials'][idx] if idx>=0 else {}
   base=mat.get('pbrMetallicRoughness',{});td=base.get('baseColorTexture')
   alpha_mode=mat.get('alphaMode','OPAQUE')
   require(alpha_mode in ('MASK','BLEND','OPAQUE'),'无法识别透明材质类型，请重新导出 GLB')
   if 'skin' in ob or 'JOINTS_0' in a or prim.get('targets'):
    _warn(info,'仅导入静态基础姿态。带蒙皮或形态键的模型请核对位置，必要时先烘焙当前姿态。')
   multiplier=np.array(base.get('baseColorFactor',[1,1,1,1]),float)
   require(multiplier.shape==(4,) and np.isfinite(multiplier).all(),'基础色参数无效')
   key=(idx,None)
   if 'COLOR_0' in a:
    cidx=a['COLOR_0'];dim=4 if d['accessors'][cidx]['type']=='VEC4' else 3
    vc=attr(cidx,dim)
    if np.ptp(vc,axis=0).max()<1e-6:
     multiplier[:dim]*=vc[0];key=(idx,tuple(multiplier))
    else:
     _warn(info,'检测到渐变顶点色，当前只用基础色，若需保留顶点色请先烘焙到贴图。')
   alpha=alpha_mode!='OPAQUE'
   # Preserve a single atlas entry for each material/factor combination.
   if key not in texs:
    require(len(texs)<64,'材质数超出 64 项')
    img=Image.new('RGB',(16,16),(219,176,151))
    if td:
     tex=d['textures'][td['index']]
     require('source' in tex,'请将压缩贴图转换为 GLB 内嵌 PNG 或 JPEG')
     obj=d['images'][tex['source']]
     if 'bufferView' in obj:data=view(obj['bufferView'])[0]
     else:
      require(obj['uri'].startswith('data:') and ';base64,' in obj['uri'],'需要内嵌基础色贴图')
      data=base64.b64decode(obj['uri'].split(',',1)[1],validate=True)
     with Image.open(io.BytesIO(data)) as im:
      require(im.width*im.height<=67108864,'单张贴图超过 8192² 像素，请缩小后导入')
      im.thumbnail((4096,4096))
      img=im.convert('RGBA' if alpha else 'RGB')
    mul=np.clip(multiplier[:3],0,1)**(1/2.2)
    if not td and (('baseColorFactor' in base and mul.min()<.98) or key[1] is not None):img=Image.new('RGB',(16,16),'white')
    rgb=img.convert('RGB')
    if mul.min()<1:rgb=Image.fromarray((np.asarray(rgb)*mul).clip(0,255).astype('uint8'))
    if alpha:
     opacity=np.asarray(img.convert('RGBA').getchannel('A'),float)/255*multiplier[3]
     if alpha_mode=='MASK':opacity=(opacity>=float(mat.get('alphaCutoff',.5))).astype(float)
     masks[key]=np.rint(opacity.clip(0,1)*255).astype('u1')
     _warn(info,'已保留发片透明通道。游戏后发材质的透明混合可能不同，头部皮肤不支持透明。')
    texs[key]=rgb
   labels=[str(x.get('name') or '').strip() for x in (mat,mesh,ob)]
   name=' '.join(labels).lower()
   tag=any(s in name for s in ('hair','bangs','ponytail','头发','頭髮','前髪','後髪')) and not any(s in name for s in ('brow','lash','睫毛','眉毛'))
   skin=not tag and any(s in name for s in ('brow','lash','skin','teeth','eye','body','face','clothing','dress','衣','睫毛','皮肤','眉毛'))
   uv=np.full((len(p),2),.5)
   if td:
    tr=td.get('extensions',{}).get('KHR_texture_transform',{})
    channel='TEXCOORD_'+str(tr.get('texCoord',td.get('texCoord',0)))
    require(channel in a,'基础色贴图缺少 '+channel+'，请检查导出设置')
    uv=attr(a[channel],2)
    b=tr.get('rotation',0);c,s=np.cos(b),np.sin(b)
    uv=(uv*tr.get('scale',[1,1]))@np.array([[c,s],[-s,c]])+tr.get('offset',[0,0])
    if ((uv<-.001)|(uv>1.001)).any():
     sampler=d['samplers'][tex['sampler']] if 'sampler' in tex else {}
     for j,k in enumerate(('wrapS','wrapT')):
      u=uv[:,j];mode=sampler.get(k,10497)
      if mode==33071:u[:]=u.clip(0,1)
      elif mode==33648:u[:]=1-abs(1-u%2)
      else:
       _warn(info,'有平铺 UV，跨越贴图边缘的三角面可能拉伸，建议先烘焙为单一图集。')
       u[:]=np.where((u<-.001)|(u>1.001),u%1,u)
    uv=uv.clip(0,1)
   # Triplets are serialized in this exact order for brush strokes and mapping.
   display=' · '.join(dict.fromkeys(v for v in labels if v)) or '网格部件'
   rows.append(dict(id=len(parts),name=display[:120],start=face_count,faces=len(f),tag=tag,alpha=alpha,skin=skin))
   face_count+=len(f)
   parts.append((p,f,n,uv,key,tag))
 nodes=d['nodes'];roots=d['scenes'][d.get('scene',0)]['nodes'] if d.get('scenes') else sorted(set(range(len(nodes)))-{i for x in nodes for i in x.get('children',[])})
 for root in roots:node(root,np.eye(4))
 require(parts,'未找到三角网格')
 size=4096 if len(texs)>1 or max(max(im.size) for im in texs.values())>2048 else 2048
 atlas=np.zeros((size,size,3),np.uint8)
 alpha_atlas=np.full((size,size),255,np.uint8) if masks else None
 area={key:0. for key in texs};importance={key:1. for key in texs}
 for row,(p,f,n,u,key,tag) in zip(rows,parts):
  # Area is geometric rather than triangle count, so tessellation alone never
  # earns more texels. Constant swatches remain tiny beside actual textures.
  for sub in np.array_split(f,len(f)//64000+1):
   a,b,c=p[sub].transpose(1,0,2)
   area[key]+=np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()
  if row['skin']:importance[key]=1.35
 total_area=max(1e-12,sum(area.values()))
 weights={key:importance[key]*max(.02,(area[key]/total_area)**.5)*max(.04,(im.width*im.height)**.5/size)
          for key,im in texs.items()}
 layout=_layout(weights,size)
 for key,im in texs.items():
  x,y,width,height=layout[key]
  def place(channel,dest):
   a=cv2.resize(np.asarray(channel),(width-8,height-8),interpolation=cv2.INTER_AREA)
   dest[y:y+height,x:x+width]=cv2.copyMakeBorder(a,4,4,4,4,cv2.BORDER_REPLICATE)
  place(im,atlas)
  if alpha_atlas is not None and key in masks:place(masks[key],alpha_atlas)
 if info is not None:
  info['parts']=rows
  if alpha_atlas is not None:info['alpha']=alpha_atlas
 points=[];faces=[];tags=[];offset=0
 for p,f,n,u,key,tag in parts:
  x,y,width,height=layout[key]
  points.append(np.c_[p,n,([x+4,y+4]+u*[width-8,height-8])/size]);faces.append(f+offset);offset+=len(p);tags.append(np.full(len(f),tag))
 A=np.vstack(points);f=np.vstack(faces);bad=np.linalg.norm(A[:,3:6],axis=1)<.1
 A[bad,3:6]=[0,0,1];require(np.isfinite(A).all() and np.ptp(A[:,:3],axis=0).max()>1.e-10)
 tags=FaceTags(np.concatenate(tags),rows)
 tags.alpha=alpha_atlas
 return A,f,atlas,tags
def sample(T,uv):
 return T[tuple((uv[:,::-1]*len(T)).astype(int).clip(0,len(T)-1).T)]
def align_plain(v):
 # Uniform albedo can change the detector box even for the same shape. For a
 # plausible front view, use the crown and the central profile on both meshes.
 with np.load(Path(__file__).parent/'assets/reference.npz') as ref:
  target=ref['p']
  radius=np.ptp(target[ref['ix'],0])*.5
 def profile(p):
  x,y,z=p.T
  mid=p[(abs(x)<radius*.6)&(y>-1.2*radius)&(y<1.6*radius)]
  if not len(mid):return None
  tip=mid[mid[:,2].argmax()]
  rise=y.max()-tip[1]
  if abs(tip[0])>.45*radius or not 2*radius<rise<5*radius:return None
  return tip,rise
 a,b=profile(v),profile(target)
 if not a or not b:return v
 scale=b[1]/a[1]
 if not .75<scale<1.35 or abs(a[0][2]-b[0][2])>radius:return v
 return (v-a[0])*scale+b[0]

def _face_detector():
 # OpenCV's native filename API can lose Unicode on Windows. Let pathlib
 # open the packaged XML and parse the same cascade entirely in memory.
 error='无法加载正面识别数据，请检查工作台运行环境中的 OpenCV 数据文件。'
 xml=Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'
 try:
  store=cv2.FileStorage(xml.read_text('utf-8-sig'),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
  try:
   detector=cv2.CascadeClassifier()
   require(store.isOpened() and detector.read(store.getFirstTopLevelNode()) and not detector.empty(),error)
   return detector
  finally:
   store.release()
 except (OSError,UnicodeError,cv2.error) as exc:
  raise ValueError(error) from exc

def orient(A,f,T,info=None):
 p=A[:,:3];cc=(p.min(0)+p.max(0))/2;factor=394/np.ptp(p,axis=0).max()
 cascade=_face_detector()
 best=None
 col=sample(T,A[:,6:]).mean(1)
 for axis in [2,0,1]:
  for sign in [1,-1]:
   rot=np.eye(3)[:,[(axis+1)%3,(axis+2)%3,axis]]*[sign,1,sign]
   v=(p-cc)@rot*factor
   import preview
   preview.T=T
   data=preview.draw(v,f,0,sz=416,attrs=A[:,6:],mode='source',zoom=1/416,center=(0,0,0),ns=A[:,3:6]@rot)
   img=cv2.cvtColor(data,cv2.COLOR_RGB2GRAY)
   for j in range(4):
    box,_,w=cascade.detectMultiScale3(np.ascontiguousarray(np.rot90(img,j)),1.10,3,minSize=(49,49),outputRejectLevels=True)
    for (x,y,width,_),score in zip(box,w):

     if best is None or score+width*.016>best[0]:best=float(score)+width*.016,rot@Rotation.from_euler('z',-90*j,degrees=True).as_matrix(),x+width/2-208,208-y-width/2,width
 if best:
  if best[0]<5. or best[-1]<75:_warn(info,'朝向识别置信度较低，请从正面和侧面检查比例与方向。')
  if np.ptp(col)<1.:_warn(info,'平色源模缺少纹理参照，请核对正面方向和头部比例。')
  score,M,x,y,width=best;scale=1.45/width
  v=(p-cc)@M*factor;v[:,:2]-=[x,y];v*=scale
  m=(abs(v[:,0])<.32)&(abs(v[:,1])<.4)
  v[:,2]+=1.015-np.percentile(v[m,2] if m.any() else v[:,2],96)
  v[:,1]+=.39
  if np.ptp(col)<1.:v=align_plain(v)
 else:
  _warn(info,'未检测到可靠正面，请手动校正朝向、大小与位置。')
  M=np.eye(3);v=(p-cc)*factor;v*=2.18/np.ptp(v,axis=0)[1];v[:,1]+=.50;v[:,2]+=.1
 out=np.c_[v,A[:,3:6]@M,A[:,6:]]
 if best:
  from size24 import register
  try:
   out,comparison=register(out,f,sample(T,out[:,6:]).astype(float))
   if info is not None:info['registration24']=comparison
  except ValueError as err:
   _warn(info,'自动定标未完成，请手动核对大小和位置。'+str(err))
   if info is not None:info['registration24']={'manual':True,'reason':str(err)}
 else:
  if info is not None:info['registration24']={'manual':True,'reason':'orientation'}
 return out,bool(best)

