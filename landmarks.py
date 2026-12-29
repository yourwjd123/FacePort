"""Local frontal landmark estimates. Coordinates are fractions of the measured crop."""
import base64
import cv2
import numpy as np
from geometry import R, require

def frame(p):
    # Work in the calibrated coordinate system. Estimate the central ridge
    # and cheek width after registration. The landmarks belong to this crop.
    rb = .5*np.ptp(R[:,0])
    mid = np.mean(R[:,0])
    near = (abs(p[:,0]-mid)<.48*rb)&(p[:,1]>-.35*rb)&(p[:,1]<1.16*rb)
    require(near.any(),'头模中线偏离，请校正头部方向和比例。')
    tip=p[near][p[near,2].argmax()]
    a=p[(abs(p[:,1]-tip[1])<.6*rb)&(p[:,2]>tip[2]-1.02*rb)]
    require(len(a)>20,'正面几何不足，请校正方向。')
    left,right=np.quantile(a[:,0],[.015,.985])
    width=np.clip((right-left)*1.40,2.8*rb,4.25*rb)
    cx=.6*tip[0]+.4*(left+right)/2
    return np.array([cx,tip[1]+.073*width,tip[2]]),width

def sample_view(p,t,uv,n,stage,depth_out=None,depth_limit=None):
    from PIL import Image
    import preview
    center,w=frame(p)
    with Image.open(stage/'face.png') as tex:
        atlas=np.array(tex.crop((0,0,tex.width//2,tex.height//2)))
    im=preview.draw(p,t,0,sz=480,attrs=uv*2,mode='source',zoom=1/w,center=center,
                    ns=n,light=(0,.1,.94),texture=atlas,depth_out=depth_out,depth_limit=depth_limit)
    return im,center,w

def landmarks(im):
    s=len(im)
    v=im.astype('f')/255.
    Y=v@np.array([.27,.62,.11],dtype='f')
    y,x=np.mgrid[:s,:s].astype('f')/s
    skin=np.median(Y[(y>.43)&(y<.57)&(abs(x-.5)<.24)])
    dark=np.clip((skin-Y)/max(.1,skin),0,1)
    signals=[]
    def blur(a,h,v):return cv2.GaussianBlur(a,(0,0),h*s,sigmaY=v*s)
    def centroid(data,mask,axis):
        z=mask*data
        return float((z*axis).sum()/max(z.sum(),1.e-7))
    # First find the ocular fissure on both sides. Distinguish brows by
    # the vertical area of the dark pupil and local high-frequency texture.
    ink=blur(dark,.004,.004)
    detail=blur(abs(Y-blur(Y,.012,.012)),.029,.021)
    score=blur(dark**2,.027,.025)+1.45*detail
    points=[]
    for sign in (-1,1):
        roi=((x-.5)*sign>.073)&((x-.5)*sign<.296)&(y>.21)&(y<.446)
        weights=np.exp(-.5*((y-.333)/.081)**2-.5*(((x-.5)*sign-.18)/.083)**2)
        iy,ix=np.unravel_index(np.argmax(score*roi*weights),x.shape)
        cx=ix/s;cy=iy/s
        inside=(abs(x-cx)<.145)&(abs(y-cy)<.069)
        peak=float(np.quantile(ink[inside],.984))
        high=(ink>max(.135,peak*.43))&inside
        cx0=cx
        if high.sum()>24:
            a,b=np.quantile(x[high],[.016,.984])
            scl=np.clip((b-a)*.505,.078,.131)
            cx=float(.82*(a+b)*.5+.18*cx)
            narrow=(abs(x-cx)<scl*.50)&(abs(y-cy)<.07)
            iris=(ink>max(.17,peak*.41))&narrow
            if iris.sum()>16:
                top,btm=np.quantile(y[iris],[.025,.982])
                h=np.clip(btm-top+.009,.053,.100)
                cy=float((top+btm)/2+.003)
            else:h=.07
        else:scl=.093;h=.07
        # Refine lid height from the dark iris column, ignoring the brow.
        col=abs(x[0]-cx)<scl*.42
        lum=np.quantile(Y[:,col],.19,axis=1)
        window=abs(y[:,0]-cy)<.048
        low=np.min(lum[window])
        active=lum<low+.375*max(.05,skin-low)
        anchor=int(np.argmin(np.where(window,lum+abs(y[:,0]-cy)*.80,np.inf)))
        l=u=anchor
        while l>0 and active[l-1] and anchor-l<s*.06:l-=1
        while u+1<s and active[u+1] and u-anchor<s*.073:u+=1
        if .03<(u-l)/s<.12:
            cy=(u+l+3)/(2*s)
            h=np.clip((u-l+1)/s,.048,.099)
        if peak<.27 or detail[iy,ix]<.018 or abs(cx-cx0)>.069:
            signals.append('眼部纹理较弱')
            if peak<.14:cx=.5+sign*.18;cy=.33;scl=.10;h=.07
        points.extend([[cx-scl,cy+h*(.18+.18*sign)],[cx,cy-h*.50],
                       [cx+scl,cy+h*(.18-.18*sign)],[cx,cy+h*.50]])
    # The lip line is usually darker and redder than the local skin.
    red=(v[:,:,0]-v[:,:,1])/np.maximum(.12,v[:,:,0])
    blush=np.median(red[(y>.55)&(y<.68)&(abs(x-.5)<.22)])
    r=np.maximum(0,red-blush-.06)
    lines=blur(ink+.85*r,.038,.012)
    mx=(points[1][0]+points[5][0])/2
    roi=(abs(x-mx)<.091)&(y>.65)&(y<.831)
    iy,ix=np.unravel_index(np.argmax(lines*roi*np.exp(-.5*((x-mx)/.07)**2-.5*((y-.738)/.07)**2)),x.shape)
    cy=iy/s
    area=(abs(x-mx)<.2)&(abs(y-cy)<.045)
    lip=blur(ink+.68*r,.004,.004)
    threshold=np.clip(np.quantile(lip[area],.95)*.41,.12,.43)
    hot=(lip>threshold)&area
    if hot.sum()>35:
        a,b=np.quantile(x[hot],[.005,.995])
        width=np.clip((b-a)*.505,.10,.185)
        mx=.5*(a+b)
    else:width=.139
    if hot.sum()<75 or lines[iy,ix]<.20:
        signals.append('唇缝不明确')
        if hot.sum()<30:cy=.736
    for dx in (-width,0,width):
        col=abs(x-(mx+dx*.9))<.015
        rows=np.mean(ink[:,col[0]],axis=1)
        z=np.arange(s)/s
        local=(abs(z-cy)<.033)
        best=int(np.argmax(local*(rows+.05)*np.exp(-.5*((z-cy)/.023)**2)))
        points.append([mx+dx,best/s])
    if abs(points[1][1]-points[5][1])>.045:signals.append('双眼高度差较大')
    return np.asarray(points),list(dict.fromkeys(signals))

def validate(raw):
    if raw is None or (isinstance(raw,list) and not raw):return []
    z=np.asarray(raw,dtype=float)
    require(z.shape==(11,2) and np.isfinite(z).all() and z.min()>.001 and z.max()<.999,
            'D5 标记无效，请恢复自动定位。')
    return z.tolist()

def verify(z):
    for k in (0,4):
        a,b,c,d=z[k:k+4]
        require(min(a[1],c[1])>=b[1]-.009 and max(a[1],c[1])<=d[1]+.012 and
            .068<c[0]-a[0]<.38 and .018<d[1]-b[1]<.18 and
            a[0]<min(b[0],d[0]) and max(b[0],d[0])<c[0] and abs(b[0]-d[0])<.12 and
            abs(a[1]-c[1])<.13,'请按顺序校正眼角、上眼睑和下眼睑。')
    a,b,c=z[8:]
    require(z[2,0]+.015<z[4,0] and .16<z[5,0]-z[1,0]<.67 and
            z[:8,1].max()+.08<z[8:,1].min() and .108<c[0]-a[0]<.49 and
            a[0]+.025<b[0]<c[0]-.025 and np.ptp(z[8:,1])<.11,
            '眼口标记重叠或位置异常，请校正眼角与唇缝。')

def measure(stage,mesh,o,depth_out=None):
    im,center,w=sample_view(mesh['p'],mesh['t'],mesh['uv'],mesh['n'],stage,depth_out)
    detected,warnings=landmarks(im)
    manual=bool(o.get('landmarks'))
    points=np.asarray(o['landmarks'] if manual else detected)
    jpeg=cv2.imencode('.jpg',im[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])[1]
    data=dict(image='data:image/jpeg;base64,'+base64.b64encode(jpeg).decode(),
              points=points.tolist(),manual=manual,notes=[] if manual else warnings)
    return data,center,w,im
