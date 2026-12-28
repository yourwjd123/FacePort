"""Identify only continuation of already-classified hair at a split in a Workbench17 oriented mesh."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import cv2
from PIL import Image
def sample(im,uv):
 return np.vstack([cv2.remap(im,(x[None]*im.shape[1::-1]-.5).astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[0] for x in np.array_split(uv,max(1,len(uv)//15000+1))])
def close_to(points,target,r):
 return cKDTree(target).query(points)[0]<r
def partition(a,b,delta,im,*,face=None):
 p,t,u,n,w,i,orig=b.values()
 v,faces,uv=a['p'],a['t'],a['uv']
 g=a['group']
 span=np.ptp(v,axis=0).max()
 step=span*1e-6
 # Protect the full eyelid support neighborhood, neck, oral opening and skin gradients.
 mobile=(delta!=0).any(1)
 mobile[np.unique(faces[mobile[faces].any(1)])]=True
 zone=(g==0)&~mobile[faces].any(1)
 seeds=np.unique(t)
 # Work only on unsplit skin vertices connected in 3D to a hair boundary.
 shared=close_to(v,p[seeds],step)
 # Single-tone calibration, independent of hair hue and without skin recoloring.
 colors=sample(im,u[t].mean(1)).astype(float)
 base=np.median(colors,axis=0)
 mid=base.mean()
 palette=np.percentile(colors,93,axis=0)
 center=uv[faces].mean(1)
 skin=sample(im,center).astype(float)
 # A prior pass may have re-packed eyelid or cheek islands. They must never seed growth.
 # Exclude before traversing the graph so they cannot bridge unrelated components.
 if face is not None:
  aligned=(skin==sample(face,center)).all(1)
  zone&=aligned
  if not zone.any(): raise ValueError('Missing correspondence between scalp and source atlas')
 contrast=np.percentile(skin[zone].mean(1),77)-mid
 if contrast<30: raise ValueError('Hair and skin cannot be separated automatically by this dark-hair profile')
 limit=min(mid+.42*contrast,palette.mean()+.15*contrast)
 inner=uv[faces].mean(1)
 extra=np.stack([sample(im,.76*uv[faces[:,j]]+.24*inner) for j in range(3)],axis=1)
 # Test against the dominant single-tone color. Seeded growth cannot jump across unrelated brows.
 strength=skin.mean(1)
 match=(strength<limit)&(skin[:,0]-skin[:,2]<max(base[0]-base[2]+.115*contrast,12))&(extra.mean(2).max(1)<limit+.30*contrast)
 # Bright highlights along the same strand often fall outside the original value gate.
 # Use the hue of the top decile and reject skin-toned boundaries and eye-adjacent polygons.
 bright=colors[colors.mean(1)>np.percentile(colors.mean(1),90)]
 warm=np.percentile(bright[:,0]-bright[:,2],85) if len(bright) else 0
 top=np.percentile(p[:,1],99.8)
 crown=v[faces,1].mean(1)>(top-.228*span)
 match|=(crown&(strength<np.percentile(skin[zone].mean(1),80)+20)&(skin[:,0]-skin[:,2]<min(28,warm+9)))
 valid=np.flatnonzero(zone&match)
 _,ids=np.unique(np.rint(v/step).astype('i8'),axis=0,return_inverse=True)
 q=ids.ravel()[faces[valid]]
 M=coo_matrix((np.ones(q.size),(q.ravel(),np.roll(q,1,axis=1).ravel())),shape=(ids.max()+1,)*2)
 labels=connected_components(M,directed=False)[1][q[:,0]]
 hit=shared[faces[valid]].sum(1)
 accept=valid[np.isin(labels,labels[hit>1])]
 moved=np.zeros(len(faces),bool);moved[accept]=True
 return moved,dict(base=base.tolist(),level=float(limit),connected=len(accept),tested=int(zone.sum()),matches=int((zone&match).sum()),protectedBlink=bool(not np.any(mobile[faces[moved]])))


