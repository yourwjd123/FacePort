"""Measure the native game body's shoulder plane, then seat a rigid head.

The two game meshes share the same reference space as the exported rim.
The GLB supplies facial scale only. Never use its shoulders, bust or hair.
"""
from functools import lru_cache
import numpy as np
from geometry import B, BF, R, require
from fit4 import native, radius

def shoulder(p,t,x):
    a,b = p[t.ravel()],p[np.roll(t,1,axis=1).ravel()]
    cross = (a[:,0]>=x) != (b[:,0]>=x)
    a,b = a[cross], b[cross]
    require(len(a)>0,'原生身体的肩部截面缺失，请核对身体资源。')
    return float(np.max(a[:,1]+(b[:,1]-a[:,1])*(x-a[:,0])/(b[:,0]-a[:,0])))

@lru_cache(maxsize=1)
def frame():
    from anchor22 import _reference
    rb = radius()
    center = .5*(R[:,0].min()+R[:,0].max())
    left,right = (shoulder(B,BF,center+d*2.5*rb) for d in (-1,1))
    base = .5*(left+right)
    jaw = float(np.median(_reference()[2]))
    height = float(native()['p'][:,1].max()-jaw)
    require(abs(left-right)<.25*rb and height>3*rb and jaw>base,
            '游戏身体和头部基准不一致，请检查资源。')
    return base, jaw-base, height

def target(p,skin,tip,width,ref_width,jaw,trim):
    base,gap,height = frame()
    rb = radius()
    # Estimate the skin crown only in a supported central strip over the face.
    # A bare or partly exposed scalp is useful; under hair use the visible
    # forehead as a lower bound, constrained by bilateral cheek breadth.
    v = p[np.unique(skin),:3]
    x,y,z = (v-tip).T
    crown = (abs(x)<.85*rb)&(z> -2.85*rb)&(z<-.22*rb)&(y>1.25*rb)
    spans = []
    for j in np.linspace(-.6,.6,5):
        band = y[crown & (abs(x/rb-j)<.15)]
        if len(band)>=4:
            spans.append(float(np.max(band)+tip[1]-jaw))
    size = float(np.sqrt(np.clip(width/ref_width,.72,1.15)))
    if len(spans)>=3:
        # Avoid letting a bun or missing skin set the target.
        h = np.clip(np.median(spans)/height, size-.09, size+.09)
        size = .7*h+.3*size
    scale = float(np.clip(size,.855,1.))
    # Ignore sub-percent crown sampling noise on a full-size head.
    if scale>.99:
        scale = 1.
    wanted = gap*scale*(1.+trim)
    return dict(shoulderY=base,nativeGap=gap,nativeHead=height,
                nativeRatio=gap/height,scale=scale,targetGap=wanted,
                targetChin=base+wanted,trim=trim)
