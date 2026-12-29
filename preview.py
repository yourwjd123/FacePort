import numpy as np,cv2
def orient(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
from inspect_mesh import normals
from PIL import Image
def draw(p,t,angle,sz=350,attrs=None,mode='gray',zoom=.425,center=(0,.56,.245),pitch=0,ns=None,light=(-.38,.47,.79),texture=None,depth_out=None,depth_limit=None):
 c,s=np.cos(angle),np.sin(angle);a,b=np.cos(pitch),np.sin(pitch)
 R=np.array([[c,0,-s],[0,1,0],[s,0,c]])@np.array([[1,0,0],[0,a,-b],[0,b,a]])
 u,ix=np.unique(p.round(5),axis=0,return_inverse=True);N=(normals(u,ix.ravel()[t])[ix.ravel()] if ns is None else ns)@R
 shade=np.clip(.62+.41*(N@light),.24,1.04)
 if attrs is None:attrs=p[:,:0]
 v=np.c_[shade,attrs]
 P=((p-center)@R)*[sz*zoom,-sz*zoom,sz*zoom]+sz*.5
 out=np.zeros((sz,sz,v.shape[1]));depth=np.full((sz,sz),-1e6)
 A,B,C=P[t].transpose(1,0,2);D=orient((B-A)[:,:2],(C-A)[:,:2])
 L=np.maximum(0,np.ceil(P[t,:,:2].min(1))).astype(int) if False else np.maximum(0,np.ceil(P[t][:,:,:2].min(1))).astype(int)
 W=np.minimum(sz-1,np.floor(P[t][:,:,:2].max(1))).astype(int)-L+1
 ok=np.flatnonzero((D< -1e-8)&(W>0).all(1))
 if depth_out is not None:rear=depth.copy()
 for start in range(0,len(ok),140):
  f=ok[start:start+140];cnt=W[f].prod(1)
  k=np.repeat(f,cnt);idx=np.arange(len(k))-np.repeat(np.cumsum(cnt)-cnt,cnt)
  x=L[k,0]+idx%W[k,0];y=L[k,1]+idx//W[k,0]
  d=np.c_[x,y]-A[k,:2]
  m=orient(d,(C[k]-A[k])[:,:2])/D[k];n=orient((B[k]-A[k])[:,:2],d)/D[k]
  z=A[k,2]+m*(B[k,2]-A[k,2])+n*(C[k,2]-A[k,2])
  inside=(m>=-1e-7)&(n>=-1e-7)&(m+n<=1.0000001)
  if depth_limit is not None:inside&=z<sz*(depth_limit[y,x]+.5)
  valid=inside&(z>depth[y,x])
  if depth_out is not None:prior=depth[y,x]
  np.maximum.at(depth,(y[valid],x[valid]),z[valid])
  if depth_out is not None:
   limit=depth[y,x]-.032*sz
   front=inside&(z<limit);old=inside&(prior<limit)
   np.maximum.at(rear,(y[front],x[front]),z[front])
   np.maximum.at(rear,(y[old],x[old]),prior[old])
  i=valid&(depth[y,x]==z)
  out[y[i],x[i]]=np.einsum('ij,ijk->ik',np.c_[1-m[i]-n[i],m[i],n[i]],v[t[k[i]]])
 def tex(im,coord):
  return cv2.remap(im,(coord*np.array([im.shape[1],im.shape[0]])-.5).astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 col=np.full((sz,sz,3),219.)
 if mode=='skin':
  col=tex(skin,out[:,:,1:3]*[1,-1]+[0,1]).astype(float)
  mask=tex(brow,out[:,:,3:5]*[1,-1]+[0,1])[:,:,2:3]/255.
  col=col*(1-mask)+[38,24,19]*mask
 if mode=='source':col=tex(T if texture is None else texture,out[:,:,1:3])
 img=np.clip(col*out[:,:,:1],0,255).astype('uint8');img[depth<0]=[29,35,44]
 if depth_out is not None:depth_out.extend((a/sz-.5 for a in (depth,rear)))
 return img

