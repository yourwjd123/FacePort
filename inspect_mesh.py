import numpy as np,cv2,sys
from PIL import Image
def normals(p,t):
 a,b,c=p[t].transpose(1,0,2)
 n=np.zeros_like(p,dtype=float)
 for j in t.T:np.add.at(n,j,np.cross(b-a,c-a))
 return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
def draw(p,t,ang,size=500):
 c,s=np.cos(ang),np.sin(ang);R=np.array([[c,0,-s],[0,1,0],[s,0,c]])
 n=normals(p,t)@R
 P=p@R
 P[:,0]-=.38*s;P[:,1]-=.395
 P=(P*[1,-1,1])*(size*.57)+size*.5
 gray=np.clip(94+145*n@[-.48,.52,.73],45,250)
 img=np.full((size,size),22,np.uint8);Z=np.full((size,size),-np.inf)
 for i,j,k in t:
  x,y,z=P[i];a,b,u=P[j]-P[i];d,e,v=P[k]-P[i];D=a*e-b*d
  if D>=-1.e-6:continue
  l=max(0,int(x+min(0,a,d)));r=min(size,int(x+max(0,a,d))+1)
  o=max(0,int(y+min(0,b,e)));h=min(size,int(y+max(0,b,e))+1)
  if l>=r or o>=h:continue
  f=np.arange(l,r)-x;g=np.arange(o,h)[:,None]-y
  m=(e*f-d*g)/D;n=(a*g-b*f)/D;depth=z+u*m+v*n
  ok=(m>=-1e-6)&(n>=-1e-6)&(m+n<=1.000001)&(depth>Z[o:h,l:r])
  img[o:h,l:r][ok]=(gray[i]+m*(gray[j]-gray[i])+n*(gray[k]-gray[i]))[ok]
  Z[o:h,l:r][ok]=depth[ok]
 return img
if __name__=='__main__':
 f=np.load(sys.argv[1]);p,t=f['arr_0'],f['arr_1']
 Image.fromarray(np.hstack([draw(p,t,a,430) for a in [0,.72,1.52]])).save(sys.argv[2])
