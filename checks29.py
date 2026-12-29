"""Head/neck checks on triangle UV pairs, contact strips and display-scale samples."""
import numpy as np
import cv2
from scipy.spatial import cKDTree
from geometry import R, BU, BI, angle, around
from neckshade import _sample
from tone29 import Y

def edges(t,ids):
    ans={}
    for i in range(3):
        face=t[:,[i,(i+1)%3]]
        for a,b in face[(ids[face]>=0).all(axis=1)]:
            if ids[a]==ids[b]:continue
            if ids[a]>ids[b]:a,b=b,a
            ans.setdefault((ids[a],ids[b]),[]).append([a,b])
    return ans

def lights(n,colors):
    # Move camera around the contour. Same diffuse modes as the workbench.
    res={'base':colors@Y}
    for name,v in [('soft',[-.43,.54,.84]),('left',[-.94,.1,.33]),('right',[.94,.1,.33])]:
        res[name]=res['base']*np.maximum(.22,.68+.39*(n@v)/np.linalg.norm(v))
    return res

def evaluate(source,face,body,p,f,band,U,trace,stats):
    from neckchannels import body_segments
    start=np.flatnonzero(band)[0]
    uv=p[:,6:8]
    raw=f[(f<start).all(axis=1)]
    stop=trace.get('rear_patch',{}).get('firstFace',len(f))
    dist,ids=cKDTree(U).query(p[:,:3])
    ids[dist>1.e-6]=-1
    skin=edges(raw,ids)
    bridge=edges(f[:stop][(f[:stop]>=start).all(1)],ids)
    common=[k for k in skin if len(skin[k])==len(bridge.get(k,[]))==1]
    info=stats['transfer29']
    res=stats['checks29']=dict(samplePairs=len(common),sectors=info['accepted'],confidence=info['confidence'],flags=[])
    res['shadingRoom']=round(info['shadingRoom'],4)
    res['bandMaxLuma']=round(float(np.max(np.abs((np.asarray(info['upper'])-info['lip'])@Y))),3)
    if info['shadingRoom']==0 and res['bandMaxLuma']>1.001:res['flags'].append('narrow_band')
    if info['fallback']:res['flags'].append('low_support')
    if not common:
        res['flags'].append('no_measured_arc')
        return res
    a,b=[np.asarray([table[k][0] for k in common]) for table in (skin,bridge)]
    t=np.linspace(0,1,17)[None,:,None]
    def mix(data,idx):
        return ((1-t)*data[idx[:,0],None]+t*data[idx[:,1],None]).reshape(-1,data.shape[1])
    u,v=mix(uv,a),mix(uv,b)
    pos=mix(p[:,:3],a)
    front=np.cos(angle(pos))>-.12
    if not front.any():front[:]=True
    initial=_sample(source,u).astype(float)
    corrected=_sample(face,u).astype(float)
    delta=(corrected-initial)@Y
    res['sourceLumaEdit']=round(float(np.median(np.abs(delta[front]))),3)
    res['positiveP90']=round(float(np.percentile(delta[front],90)),3)
    if res['positiveP90']>48:res['flags'].append('brightening')
    levels=[];im=face
    for k in range(5):
        err=np.max(np.abs(_sample(im,u).astype(float)-_sample(im,v)),axis=1)
        levels.append([round(float(np.quantile(err[front],.95)),3),int(err.max())])
        if k!=4:im=cv2.resize(im,(len(im)//2,)*2,interpolation=cv2.INTER_AREA)
    res['upperMipP95Max']=levels
    if levels[0][0]>5 or levels[-1][0]>16:res['flags'].append('uv_edge')
    # Lower contact measured again on the actual exported and compressed mip pyramid.
    bu=body_segments()
    test=_sample(body,((1-t)*bu[:,:1]+t*bu[:,1:]).reshape(-1,2))[:,:3]
    res['bodyLipError']=int(abs(test.astype(float)-np.array(info['lip'])).max())
    if res['bodyLipError']>0:res['flags'].append('body_border')
    # Sample area in the band, not just vertices. Near-equal distance bins
    # measure brightness slope, flat ramps and sharp changes on the visible arc.
    eligible=trace['eligible']
    tris=raw[eligible[raw].all(1)]
    chart=f[:stop][(f[:stop]>=start).all(1)]
    chart=chart[(uv[chart,1]<.99).all(1)]
    rad=stats['radius']
    measurements={}
    for side,tri in (('skin',tris),('bridge',chart)):
        if not len(tri):continue
        rng=np.array([[.33,.33,.34],[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
        pts=np.einsum('ab,fbc->fac',rng,p[tri]).reshape(-1,p.shape[1])
        theta=angle(pts)
        dist=cKDTree(pos).query(pts[:,:3])[0]/rad
        use=(np.cos(theta)>.04)&(dist<.46)
        pts,theta,dist=pts[use],theta[use],dist[use]
        if not len(pts):continue
        cols=_sample(face,pts[:,6:8]).astype(float)
        n=pts[:,3:6].copy()
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-7)
        x,z=n[:,0].copy(),n[:,2].copy()
        n[:,0]=x*np.cos(theta)-z*np.sin(theta)
        n[:,2]=x*np.sin(theta)+z*np.cos(theta)
        means={}
        for name,value in lights(n,cols).items():
            means[name]=[round(float(np.median(value[ix])),2) if np.sum(ix)>=3 else None for ix in
                [(dist>=i*.06)&(dist<(i+1)*.06) for i in range(7)]]
        measurements[side]=means
        changes=[abs(x-y) for row in means.values() for x,y in zip(row,row[1:]) if x is not None and y is not None]
        if max(changes,default=0)>20:res['flags'].append(side+'_gradient')
        if len(cols)>30 and np.ptp(np.percentile(cols@Y,[10,90]))<2 and abs((np.array(info['base'])-info['sampleMedian'])@Y)>14:
            res['flags'].append(side+'_flat')
    res['lightProfiles']=measurements
    return res
