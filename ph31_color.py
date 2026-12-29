"""Map the imported cheek palette to the native skin, then match both shores of the attachment."""
import numpy as np
import cv2
import ph31_tone31 as tone31
from PIL import Image
from ph31_neck import interp, smooth, tau
def sample(texture,uv):
    x=uv*np.asarray(texture.shape[1::-1])-.5
    return cv2.remap(texture,x[:,None].astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0].astype(float)
def save(img,path):
    assert img.dtype==np.uint8 and img.shape[2]==4
    Image.fromarray(img).save(path,compress_level=2)
def photo_uv(uv):
    return np.c_[uv[:,0],1.-uv[:,1]]
def byte(x):
    return np.rint(x).clip(0,255).astype(np.uint8)
def bake(a,r,m,path,o):
    H=np.array(Image.fromarray(a['T']).convert('RGBA'))
    B,native,Y=tone31.native()
    src=a["tone"].astype(float)
    tone=(src-native[:3])*o.tone
    if o.neck_tone:
        # Estimate the PH neck hue from the currently visible body, not the PH face alone.
        bp=r.b['v'];bound=r.r[:,1].min();rad=np.ptp(r.r[:,0])*.5
        band=(bp[:,1]>bound-.77*rad)&(bp[:,1]<bound+.3*rad)&(abs(bp[:,0])<1.15*rad)
        raw=sample(B,photo_uv(r.b['uv'][band]))[:,:3]
        if len(raw)<8:raise ValueError('Not enough neck texels for tone mapping')
        base=np.median(raw,axis=0)
        # Recenter chromaticity across the whole visible skin while preserving gradients.
        goal=src*base[0]/max(native[0],1.)
        luma=np.array([.2126,.7152,.0722])
        delta=goal-base
        delta-=.7*((delta-tone)@luma)
        tone=(1-o.neck_tone)*tone+o.neck_tone*delta
        m.info.update(neckMedian=base.tolist())
    # Keep native microstructure and the original subsurface mask, including the hands.
    for c in range(3):
        tab=np.arange(256.)
        tab=byte(tab+tone[c]*np.minimum(1,tab/max(native[c],1))**.65)
        B[:,:,c]=tab[B[:,:,c]]
    H[:,:,3]=byte(min(native[3],92))
    bUV=photo_uv(r.b['uv'][r.rim])
    X=sample(B,bUV)
    upper,Z,stats=tone31.sectors(H,m,r,src,X)
    tone31.torso(B,r,m,upper,src)
    X=sample(B,bUV)
    ang=np.arange(2048)*tau/2048
    low=interp(ang,m.beta,X)
    high=interp(ang,m.alpha,Z)
    lowS=interp(ang,m.beta,Y)
    spec=np.empty((1024,1024,4),'uint8');spec[:]=[255,247,68,246]
    for buf,lower,upper in [(H,low,high),(spec,lowS,np.zeros_like(lowS)+spec[0,0])]:
        n=len(buf);start=int(n*.878)
        y,x=np.mgrid[start:n,0:n]
        u=(x+.5)/n-.5;v=(y+.5)/n-.938
        q=np.arctan2(u,v)
        frac=smooth((np.hypot(u,v)-.028)/.022)[:,:,None]
        buf[start:]=byte(interp(q,ang,lower)*(1-frac)+interp(q,ang,upper)*frac)
    tone31.audit(H,B,m,r,stats)
    m.info['tone29']=stats
    save(H,path/'head.png');save(spec,path/'head_spec.png');save(B,path/'body.png')
    m.info.update(nativeCheek=native.tolist(),sourceCheek=src.tolist(),bodyShift=tone.tolist(),
       frontThroatRGB=np.median(X[np.cos(m.beta)>.6],axis=0).tolist(),sourceFrontRGB=np.median(Z[np.cos(m.alpha)>.6],axis=0).tolist())

