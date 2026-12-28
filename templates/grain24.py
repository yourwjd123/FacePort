"""Single tone hair: preserve original diffuse and carry strand luminance in native linear occlusion."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
import cv2,json

def bridge(p,t,u,head,outsize):
    # Contact with remaining static surface. Evaluate in 3D, including duplicate UV seams.
    span=max(float(np.ptp(head,axis=0).max()),1.e-6)
    contact=cKDTree(head).query(p)[0] < 1.e-6*span
    if not contact.any():return np.zeros((outsize[1],outsize[0]),np.uint8)
    d=cKDTree(p[contact]).query(p)[0]/(.034*span)
    blend=1-np.clip(d,0.,1.)
    weights=blend*blend*(3-2*blend)
    h,w=outsize[1],outsize[0]
    buf=np.zeros((h,w),np.uint8)
    # Barycentric interpolation in UV space, followed by a narrow island gutter.
    for tri in t[weights[t].max(1)>.002]:
        q=u[tri]*[w,h]-.5
        lo=np.maximum(np.floor(q.min(0)).astype(int),0)
        hi=np.minimum(np.ceil(q.max(0)).astype(int),[w-1,h-1])
        if (hi<lo).any():continue
        (ax,ay),(bx,by)=q[1:]-q[0]
        det=ax*by-ay*bx
        if abs(det)<1e-7:continue
        y,x=np.ogrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dx=x-q[0,0];dy=y-q[0,1]
        a=(dx*by-dy*bx)/det;b=(ax*dy-ay*dx)/det
        part=buf[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        v0,v1,v2=weights[tri]
        k=np.where((a>=0)&(b>=0)&(a+b<=1),v0+(v1-v0)*a+(v2-v0)*b,0)
        np.maximum(part,np.uint8(np.rint(255*np.clip(k,0,1))),out=part)
    return cv2.GaussianBlur(cv2.dilate(buf,np.ones((3,3),'u1')),(5,5),.92)

def make(dev,colors):
    dev=Path(dev)
    with np.load(dev/'locks.npz') as d:p,t,u,*_=d.values()
    with np.load(dev/'A.npz') as d:head=d['p'][np.unique(d['t'][d['group']==0])]
    src=Image.open(dev/'source.png').convert('L')
    # Source luminance relative to a robust high percentile, with an extra local band to preserve flyaways.
    L=np.asarray(src,dtype=np.float32)
    Y=colors@np.array([.299,.587,.114])
    anchor=max(8.,np.percentile(Y,91))
    base=cv2.GaussianBlur(L,(0,0),1.45)
    tone=np.clip((L+.25*(L-base))/anchor,0,1)
    gain=.13+.87*tone**1.16
    fade=bridge(p,t,u,head,src.size)
    # Any remaining transitional strand picks up a small fraction of the darker face-side shading.
    gain*=1.-.22*(fade.astype('f')/255.)
    occ=np.uint8(np.rint(255*np.clip(gain,0.,1.)))
    im=Image.fromarray(occ).convert('RGBA')
    x,y=np.int32((u[t].mean(1)*src.size).clip(0,np.array(src.size)-1)).T
    data=dict(reference=float(anchor),size=list(src.size),transitionTexels=int((fade>0).sum()),
              percentiles=[5,50,95],gain=(np.percentile(occ[y,x],[5,50,95])/255).tolist(),source=np.percentile(Y,[5,50,95]).tolist())
    (dev/'grain.json').write_text(json.dumps(data,indent=2),'utf8')
    return im
