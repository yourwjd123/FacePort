from importer import *
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parent
R,N,BI=np.load(ROOT/'assets/outer.npz').values()
B,BF,BU,BN=np.load(ROOT/'assets/neck.npz').values()
def smooth(x):
 a=np.clip(x,0,1);return a*a*(3-2*a)
def angle(P):return np.arctan2(P[:,0],P[:,2]+.045)%(2*np.pi)
def around(P,q,V):return np.stack([np.interp(q,angle(P),v,period=2*np.pi) for v in V.T],axis=1)
def compact(A,f):
 ix,j=np.unique(f,return_inverse=True)
 return A[ix].copy(),j.reshape(-1,3)
def split(A,f,target,trace=None,force=False,attachment=None):
 z=A[:,1]-target
 z[abs(z)<1e-6]=1e-6
 masks=(z[f]>0).sum(1)
 whole=f[masks==3];sel=np.flatnonzero((masks>0)&(masks<3))
 require(len(sel)>2 or (force and attachment is not None and len(whole)>4),
         '裁切线未穿过模型，请移动高度至颈部')
 extra=[];cache={};new=[];edges=[];orig=[]
 for k in sel:
  face=f[k];l=[];e=[]
  for i,j in zip(face,np.roll(face,-1)):
   if z[i]>0:l.append(i)
   if z[i]*z[j]<0:
    key=min(i,j),max(i,j)
    if key not in cache:
     cache[key]=len(A)+len(extra)
     extra.append(A[i]+(A[j]-A[i])*z[i]/(z[i]-z[j]))
    e.append(cache[key]);l.append(cache[key])
  edges.append(e)
  for j in range(1,len(l)-1):new.append([l[0],l[j],l[j+1]]);orig.append(k)
 if trace is not None:
  trace['edges']=np.asarray(list(cache),dtype=int).reshape(-1,2)
  trace['z']=z
 extra=np.asarray(extra,dtype=A.dtype).reshape(-1,A.shape[1]);extra[:,3:6]=unit(extra[:,3:6])
 pts=np.vstack([A,extra]);faces=np.vstack([whole,np.asarray(new,dtype=f.dtype).reshape(-1,3)])
 if force:
  from capture import boundary
  owners=np.r_[np.flatnonzero(masks==3),np.asarray(orig,dtype=int)]
  edges=np.asarray(edges,dtype=int).reshape(-1,2)
  if attachment is None:
   line,paths,closed=boundary(pts,edges)
  else:
   from boundary20 import choose
   line,paths,closed=choose(pts,faces,owners,edges,sel,attachment,trace,len(A),len(whole))
  if trace is not None:trace['completeBoundary']=closed
  return pts,faces,line,owners,paths
 edges=np.array(edges)-len(A)
 _,rep,ix=np.unique(extra[:,:3].round(6),axis=0,return_index=True,return_inverse=True);ix=ix.ravel()
 adj=[set() for i in rep]
 for i,j in ix[edges]:
  if i!=j:adj[i].add(j);adj[j].add(i)
 loops=[]
 for start in sorted(range(len(rep)),key=lambda i:len(adj[i])):
  while adj[start]:
   ls=[start];i=start
   while adj[i]:
    j=min(adj[i]);adj[i].remove(j);adj[j].remove(i);i=j
    if i==start:break
    ls.append(i)
   if len(ls)>2:
    ids=len(A)+rep[ls];v=pts[ids,:3]
    rho=np.hypot(v[:,0],v[:,2]+.045)
    good=(rho<.64)&(rho>.17)
    if good.all():loops.append(ids)
    else:
     ids=np.roll(ids,-np.argmin(good));good=np.roll(good,-np.argmin(good))
     for part in np.split(ids,np.flatnonzero(good[1:]!=good[:-1])+1):
      if len(part)>3 and np.hypot(pts[part[0],0],pts[part[0],2]+.045)<.64:loops.append(part)
 require(loops,'截面没有闭环，请调整高度或先修复源模型的开放边')
 def score(ids):
  v=pts[ids,:3];q=angle(v)
  return len(np.unique(np.floor(q*20))) - 42*abs(np.median(np.hypot(v[:,0],v[:,2]))-.42)
 line=max(loops,key=score);v=pts[line,:3]
 if np.unwrap(angle(v))[-1]<angle(v)[0]:line=line[::-1]
 return pts,faces,line,np.r_[np.flatnonzero(masks==3),orig],loops
def hairmask(A,f,T,tags,kind):
 # Compatibility for callers requesting an automatic mask directly.
 if kind=='bald':return np.zeros(len(f),bool)
 from strand import select
 return select(A,f,T,tags,dict(kind=kind),[])[0]
def hair(A,f,mask,static,kind):
 from strand import prune,bind
 prune(A,f,mask,np.zeros(len(f),bool))
 return bind(A,f,mask,dict(kind=kind),dict(warnings=[]))
def transform(A,o):
 a=A.copy()
 M=Rotation.from_euler('yxz',o['angles'],degrees=True).as_matrix().T
 a[:,:3]=(a[:,:3]-[0,.4,0])@M*o['scale']+np.array(o['offset'])+[0,.4,0]
 a[:,3:6]=a[:,3:6]@M
 return a
def height(P,o):
 a=np.array(o['levels']);return PchipInterpolator(np.arange(-2,15),np.r_[a[-2:],a,a[:3]])(angle(P)*6/np.pi)-o['slope']*(P[:,2]+.045)
def prepare(data,o):
 """Resolve all user selections once. Preview, cutting and mapping can share this result."""
 from strand import select,prune,bind
 A,f,T,tags=data[:4]
 stats=dict(warnings=[],faces=0,vertices=0,dynamic=0)
 if o['kind']=='bald':return np.zeros(len(f),bool),None,stats
 A=transform(A,o)
 mask,explicit=select(A,f,T,tags,o,stats['warnings'])
 prune(A,f,mask,explicit)
 stats['faces']=int(mask.sum())
 if not mask.any():
  if not stats['warnings']:stats['warnings'].append('未自动找到发束，请用部件或笔刷标记头发。')
  return mask,None,stats
 if mask.all():
  stats['warnings'].append('全部面片都被选为头发，请将皮肤设为非头发。')
  return mask,None,stats
 if len(np.unique(f[mask]))>=180000 and not (o.get('capture')=='force' and o.get('trimHair')):
  stats['warnings'].append('动态头发超过 18 万顶点，请排除非发束部件或对头发减面。')
  return mask,None,stats
 locks=bind(A,f,mask,o,stats)
 return mask,locks,stats
def calculate(data,o,trace=None):
 A,f,T,tags=data[:4];A=transform(A,o)
 target=height(A,o)
 mask,locks,_=data[4] if len(data)>4 else prepare(data,o)
 # Height fitting mutates coordinates. Do not permit preview, map replay,
 # or a later curve edit to shift the cached hair mesh.
 if locks is not None:locks=(locks[0].copy(),*locks[1:])
 if o['kind']!='bald' and locks is None:raise ValueError('缺少可用发束，请检查分色和手动选区，无头发时选择光头模式。')
 # Compact only after the true surface-plane intersection has been computed.
 if locks:require(len(locks[0])<180000,'动态头发超过 18 万顶点，请先对头发减面')
 force=o.get('capture')=='force'
 if force and trace is None:trace={}
 attachment=None
 if force:
  from boundary20 import context
  attachment=context(mask,o,T)
 a,faces,line,orig,loops=split(A,f[~mask],target,trace,force,attachment)
 if force:
  from capture import guide
  H=guide(a[line,:3].copy(),o,trace,trace['completeBoundary'])
  if trace is not None:
   trace.update(ids=np.unique(faces),line=line)
  P,F=compact(a,faces)
  require(len(F)>4,'截面以上没有可用头部。')
  return A,H,P,F,locks,loops,a
 # Exclude isolated cut-off strips disconnected from the head, without dropping eyes or jewellery above.
 _,ids=np.unique(a[:,:3].round(6),axis=0,return_inverse=True);v=ids.ravel()[faces]
 cc=connected_components(coo_matrix((np.ones(v.size),(v.ravel(),np.roll(v,1,axis=1).ravel())),shape=(ids.max()+1,)*2),directed=False)[1]
 lab=cc[v[:,0]];major=np.bincount(lab).argmax()
 faces=faces[(lab==major)|~np.isin(lab,np.unique(lab[faces.max(1)>=len(A)]))]
 from nape import guide
 H=guide(a[line,:3].copy(),o,trace)
 if trace is not None:
  trace['ids']=np.unique(faces)
  trace['line']=line
 P,F=compact(a,faces)
 require(len(F)>4,'裁切范围内没有可用头部')
 return A,H,P,F,locks,loops,a
