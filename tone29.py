"""Source-to-body diffuse transfer in the registered neck frame.

Only the connected cut surface votes. The shared lower lip has a single
source-derived shade to keep the two independent UV charts exact at all LODs.
Directional gradients on both sides ease into it with zero derivative.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
from geometry import angle, smooth, R, B, BF, BU, around
from PIL import Image

Y=np.array([.22,.68,.10])
TAU=2*np.pi
BINS=72
GRID=np.arange(BINS)*TAU/BINS

def circular(values,q):
    v=(q*(len(values)/TAU))%len(values)
    i=np.floor(v).astype(np.int32)
    return values[i%len(values)]+(values[(i+1)%len(values)]-values[i%len(values)])*(v-i)[...,None]

def weights(colors,base):
    light=(colors@Y+5)/(base@Y+5)
    ratio=(colors+12)/(colors+12).sum(1,keepdims=True)
    d=np.linalg.norm(ratio-(base+12)/(base+12).sum(),axis=1)
    return smooth((light-.39)/.23)*smooth((1.55-light)/.28)*smooth((.17-d)/.10)

def median(c,w):
    order=np.argsort(c,axis=0)
    z=w[order].cumsum(0)
    return np.take_along_axis(c,order,axis=0)[(z>=z[-1]*.5).argmax(0),np.arange(3)]

def estimate(image,p,F,U,eligible,w,base,stats):
    from neckshade import _sample
    # The area vote integrates triangle interiors as well as the UV splits.
    # Adjacent floating islands, props and the inferred rear arc cannot vote.
    tri=F[eligible[F].all(1)&(w[F].max(axis=1)>.02)]
    a,b,c=p[tri,:3].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    mix=np.array([[1/3]*3,[.72,.14,.14],[.14,.72,.14],[.14,.14,.72]])
    pos=np.einsum('ij,kja->kia',mix,p[tri,:3]).reshape(-1,3)
    uv=np.einsum('ij,kja->kia',mix,p[tri,6:8]).reshape(-1,2)
    shade=np.broadcast_to(base,(BINS,3)).copy()
    support=np.zeros(BINS)
    if len(pos):
        rgb=_sample(image,uv).astype(float)
        membership=(w[tri]@mix.T).ravel()
        accept=weights(rgb,base)
        vote=np.repeat(np.minimum(area,4*np.median(area)),len(mix))*membership*accept
        good=vote>0
        if good.sum()>=6:
            vote=vote[good];rgb=rgb[good];az=angle(pos[good])
            # Bound the contribution from sparse sectors before smoothing.
            for j,t in enumerate(GRID):
                dx=np.abs((az-t+np.pi)%TAU-np.pi)
                sel=dx<.34
                if not np.any(sel):continue
                mass=vote[sel]*(1-(dx[sel]/.34)**2)**2
                if mass.sum()<=1e-15:continue
                shade[j]=median(rgb[sel],mass)
                support[j]=mass.sum()
    valid=support>1e-12
    conf=np.zeros(BINS)
    if valid.any():
        conf=np.clip(support/(np.median(support[valid])*.55),0,1)
    # Equal angular sectors, independent of vertex density. A hidden nape
    # cannot outweigh the two sides and the visible front.
    reliable=conf*(.20+.80*smooth((np.cos(GRID)+.62)/.95))
    trust=float(smooth((reliable.sum()-1.)/(BINS*.16)))
    typical=median(shade,reliable) if reliable.sum()>0 else base.copy()
    level=max(25.,float(base@Y))
    typical=base+trust*np.clip(typical-base,-.43*level,.24*level)
    outlier=np.abs((shade-typical)@Y)/level
    conf*=1.-smooth((outlier-.15)/.22)
    def blur(a):return gaussian_filter1d(a,1.75,axis=0,mode='wrap')
    local=typical+blur(conf[:,None]*np.clip(shade-typical,-.17*level,.17*level))
    def separate(d,shade_gain,chroma_gain):
        # Preserve low-frequency chroma. Do not reproduce a whole baked
        # cast shadow under the game's own lighting.
        lum=(d@Y)[...,None]
        return shade_gain*lum+chroma_gain*(d-lum)
    # The physical length of a short native sleeve can be a fraction of
    # the reconstructed collar length. Distribute the correction between
    # connected skin, sleeve and torso in proportion to available run.
    az=angle(U)
    length=np.linalg.norm(U-around(R,az,R),axis=1)/max(stats.get('radius',.5*np.ptp(R[:,0])),1e-8)
    front=(np.cos(az)>0)
    span=float(np.median(length[front] if front.any() else length))
    long=float(smooth((span-.085)/.33))
    # Keep the shared native edge at the calibrated source-cheek albedo.
    # A darker common RGB is numerically continuous yet amplifies the break
    # between the face and body specular responses in the actual game.
    # Only carry local shadow over skin that has enough room to release it.
    rim=base.copy()
    upper=base+separate(local-base,.52+.27*long,.64+.23*long)
    # Limit change per unit surface distance in short regions while leaving
    # longer regions enough room to preserve source shading.
    upper=base+separate(local-base,.52+.27*long,.64+.23*long)
    # A narrow strip may itself read as a new line even when both of its
    # edges match. Keep its entire diffuse range within a single colour
    # step if there is less than a tenth of a neck radius for the fade.
    room=float(smooth((span-.10)/.16))
    budget=1.+(level*(.066+.254*long)-1.)*room
    delta=upper-rim
    change=np.maximum(np.abs(delta@Y),(1.-room)*np.max(np.abs(delta),axis=1))
    upper=rim+delta*np.minimum(1.,budget/np.maximum(1.,change))[:,None]
    # Taper unreliable arc ends into the shared lip, never project hair.
    upper=rim+(upper-rim)*(.50+.50*blur(conf)[:,None])
    upper=np.clip(upper,0,255)
    stats['transfer29']=dict(direction='source_to_body',base=base.tolist(),sampleMedian=typical.tolist(),
        sectors=BINS,accepted=int(valid.sum()),confidence=trust,weightedSectors=round(float(reliable.sum()),3),
        spanRatio=span,shadingRoom=room,rangeLimit=budget,lipCarry=0.,anchor="source_cheek",lip=rim.tolist(),upper=upper.round(3).tolist(),coverage=blur(conf).round(3).tolist(),
        fallback=bool(trust==0),samples=int(len(pos)))
    return upper,rim

def targets(p,tri,xy,L,upper):
    # Project the angular field into source UV space, not screen space. Only
    # masked texels are consumed. Fill UV margins from the nearest triangle.
    n=min(1024,L)
    q=np.rint(p[:,6:8]*n-.5).astype('i')
    field=np.zeros((n,n,3),np.float32)
    empty=np.ones((n,n),np.uint8)
    nodal=circular(upper,angle(p))
    for face in tri:
        poly=q[face]
        cv2.fillConvexPoly(empty,poly,0)
        cv2.fillConvexPoly(field,poly,tuple(nodal[face].mean(0)))
    if not (empty==0).any():
        return np.broadcast_to(upper.mean(0),(len(xy),3))
    _,label=cv2.distanceTransformWithLabels(empty,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    lut=np.zeros((int(label.max())+1,3),'f')
    lut[label[empty==0]]=field[empty==0]
    atlas=cv2.GaussianBlur(lut[label],(5,5),.93)
    from neckshade import _sample
    return _sample(atlas,(xy+.5)/L)

def bridge_fraction(rad,r0,r1,inner_uv,center,stats):
    # Respect both the short closed sleeve and the longer reconstructed
    # collar. Infer the physical hand-off from the actual generated rows.
    # At the duplicated native edge both UV charts must have fully
    # converged, even on a short closed sleeve.
    inner=np.linalg.norm(inner_uv-center,axis=1).max() if len(inner_uv) else r0
    start=max(.12,min(.45,(inner-r0)/(r1-r0)+.035))
    stats['transfer29']['innerFraction']=float(start)
    return smooth(((rad-r0)/(r1-r0)-start)/(.95-start))

def body_map(template,stats,path):
    """Propagate the measured local change over actual body UV triangles."""
    info=stats['transfer29']
    base=np.array(info['base'])
    rim=np.array(info['lip'])
    upper=np.array(info['upper'])
    radius=.5*np.ptp(R[:,0])
    # Work on the immutable calibration surface, in native units. Use
    # distance to the continuous rim rather than nearest sparse vertex.
    theta=angle(B)
    span=np.linalg.norm(B-around(R,theta,R),axis=1)/radius
    active=span<1.55
    tris=BF[active[BF].any(1)]
    use=np.unique(tris)
    img=np.array(template,copy=True)
    H,W=img.shape[:2]
    points=BU*[W,H]-.5
    # Leave head/arm UV islands untouched. A narrow outward margin supports
    # bilinear filtering and the first mip levels on the two neck islands.
    pad=28
    lo=np.maximum(0,np.floor(points[use].min(0)).astype(int)-pad)
    hi=np.minimum([W,H],np.ceil(points[use].max(0)).astype(int)+pad+1)
    q=points-lo
    shape=tuple((hi-lo)[::-1])
    part=img[lo[1]:hi[1],lo[0]:hi[0],:3]
    delta=np.zeros((*shape,3),'f')
    owned=np.zeros(shape,np.uint8)
    # Carry diffuse hue and directional variation onto the real torso
    # without painting a second dark jaw shadow below the shader boundary.
    # The region straddling the native edge remains the cheek base colour.
    mean=upper.mean(0)
    # Use measured neck hue even when the strip is too narrow to carry
    # shadow. Its diffuse colour is applied only beyond the native edge.
    residual=mean-base
    residual+=.35*(1.-info['shadingRoom'])*(np.array(info['sampleMedian'])-mean)
    chroma=np.clip(residual-residual@Y,-12.,12.)
    tint=.20*chroma
    directional=.24*(upper-mean)
    for face in tris:
        corners=q[face]
        left,top=np.floor(corners.min(0)).astype(int)
        right,end=np.ceil(corners.max(0)).astype(int)+1
        left,top=max(left,0),max(top,0)
        a,b,c=corners
        v,u=b-a,c-a
        det=v[0]*u[1]-v[1]*u[0]
        if abs(det)<1.e-9:continue
        y,x=np.mgrid[top:end,left:right]
        s=((x-a[0])*u[1]-(y-a[1])*u[0])/det
        t=((y-a[1])*v[0]-(x-a[0])*v[1])/det
        ok=(s>=-1.e-6)&(t>=-1.e-6)&(s+t<=1.000001)
        if not ok.any():continue
        y,x,s,t=y[ok],x[ok],s[ok,None],t[ok,None]
        a,b,c=B[face]
        P=a+s*(b-a)+t*(c-a)
        q1=angle(P)
        dist=np.linalg.norm(P-around(R,q1,R),axis=1)/radius
        fall=smooth((dist-.15)/1.26)[:,None]
        soft=smooth((dist-.15)/.45)[:,None]
        local=circular(directional,q1)
        delta[y,x]=(1-fall)*(rim-base+soft*(tint+local))
        owned[y,x]=1
    dist,lab=cv2.distanceTransformWithLabels(1-owned,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    palette=np.zeros((int(lab.max())+1,3),'f')
    palette[lab[owned!=0]]=delta[owned!=0]
    change=palette[lab]*smooth((pad-dist)/5)[...,None]
    part[:]=np.rint(part+change).clip(0,255).astype('u1')
    info['torsoTint']=tint.round(3).tolist()
    info['bodyTexels']=int((np.max(abs(change),axis=2)>=.5).sum())
    Image.fromarray(img).save(path,compress_level=2)
    return img
