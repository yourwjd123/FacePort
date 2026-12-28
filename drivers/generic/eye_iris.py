"""D2.3 iris measurement and transfer from this model to native card controls."""
from pathlib import Path
import json,numpy as np
from scipy.ndimage import gaussian_filter
from copy import deepcopy

def measure(rgb,mask,width,aspect):
    # Trace bilateral dark-to-sclera transitions in the central visible rows.
    luma=rgb@np.array([.24,.66,.10])
    sm=gaussian_filter(luma,(.8,2.2))
    dx=np.gradient(sm,axis=1)
    edges=[]
    extent=np.arange(mask.shape[1])/(mask.shape[1]-1)
    for y in range(33,65):
        good=mask[y]
        if np.mean(good)<.42:continue
        L=np.flatnonzero(good&(extent>.07)&(extent<.477))
        R=np.flatnonzero(good&(extent>.523)&(extent<.93))
        if not len(L) or not len(R):continue
        i=L[np.argmin(dx[y,L])];j=R[np.argmax(dx[y,R])]
        if min(-dx[y,i],dx[y,j])<2.2 or not .22<(j-i)/256<.74:continue
        edges.append((i,j,y))
    if len(edges)<12:return None
    edges=np.asarray(edges)
    i,j=np.median(edges[:,:2],0);span=j-i
    err=np.median(np.abs(edges[:,:2]-[i,j]),0)
    if err.max()>.07*span:return None
    cy,cx=np.mgrid[:mask.shape[0],:mask.shape[1]]
    radial=abs(cx-(i+j)/2)/span
    valid=mask&(cy>32)&(cy<65)
    ring=valid&(radial>.21)&(radial<.43)
    white=valid&(radial>.565)&(radial<.72)
    if min(white.sum(),ring.sum())<100:return None
    dark=np.median(rgb[ring],0)
    pale=np.median(rgb[white],0)
    if (pale-dark).mean()<24:return None
    # A tiny black core may be inseparable from a dark iris. Only reduce its
    # size when the central dark interval is visible and has sufficient support.
    pupil=[]
    for y in range(35,56):
        core=np.flatnonzero((radial[y]<.21)&(sm[y]<np.median(sm[y,ring[y]])*.62))
        if len(core)>4:pupil.append((core[-1]-core[0]+1)/span)
    ratio=float(np.median(pupil)) if len(pupil)>8 else None
    spec=mask&(radial<.29)&(cy<48)&(cy>7)&(luma>max(124,.8*pale.mean()))
    spot=2*np.sqrt(spec.sum()*(256*aspect/98)/np.pi)/span

    from scipy.ndimage import label
    # Separate the pupil's dark connected core from the iris and the lash shadow.
    # Bright glints are excluded when computing the centre, without moving the UV pole.
    xc=(i+j)/2
    Y=(cy-49)*(256*aspect/98)/span
    candidates=mask&(radial<.236)&(np.abs(Y)<.22)
    darkbase=np.median(luma[ring])
    black=np.percentile(sm[candidates],12) if candidates.any() else 999.
    center=None
    quality={}
    if darkbase>black+10:
        region=candidates&(sm<black+.43*(darkbase-black))
        labels,n=label(region)
        for k in np.argsort(-np.bincount(labels.ravel())[1:])+1:
            area=labels==k
            yr,xr=cy[area],cx[area]
            if len(yr)<40:continue
            xl,xh=np.percentile(xr,[1,99]);yl,yh=np.percentile(yr,[1,99])
            width_px=xh-xl+1
            height_px=(yh-yl+1)*256*aspect/98
            if not (.1*span<width_px<.425*span and .46*width_px<height_px<1.46*width_px):continue
            if np.abs((xl+xh)/2-xc)>.112*span:continue
            center=[float((.5*xc+.5*(xl+xh)*.5)/256),float((yl+yh)/196)]
            quality=dict(black=float(black),ring=float(darkbase),n=int(len(yr)),
                         width=float(width_px/span),height=float(height_px/span))
            break
    return dict(eyeWidth=float(width),irisFraction=float(span/256),irisWidth=float(span*width/256),
                pupilFraction=ratio,rgbIris=dark.tolist(),rgbWhite=pale.tolist(),
                centerUV=center,irisX=float(xc/256),pupilQuality=quality,
                sourceHighlightFraction=float(spot),edgeRows=len(edges),medianErrorPx=err.tolist())

def tune(stats,radii):
    valid=[(s,r) for s,r in zip(stats,radii) if s]
    if not valid:
        raise ValueError('眼表纹理对比度不足。请标注虹膜左右缘和眼白，或保留原生虹膜设置。')
    ss=[s for s,r in valid]
    # Lens 23 calibration from D2.1: for the stock card and frontal view
    # expected visible iris diameter is ~0.895 * fitted globe radius. Optical
    # transfer approximation, not an engine guarantee or landmark locator.
    ratio=np.median([s['irisWidth']/(.895*r) for s,r in valid])
    ratio=float(np.clip(ratio,.59,1.24))
    col=np.median([s['rgbIris'] for s in ss],0)/255
    # Mix source chroma with luminance to attenuate baked-in lighting.
    color=np.clip(.50*(.62*col+.38*col.mean()),.035,.82)
    white=np.median([s['rgbWhite'] for s in ss],0)/255
    white=np.clip(white*.75+.25*white.mean(),.45,.9)
    pp=[s['pupilFraction'] for s in ss if s['pupilFraction'] is not None]
    pupil=float(np.clip(np.median(pp)/.28,.83,1.2)) if pp else 1.
    spot=np.median([s['sourceHighlightFraction'] for s in ss])
    highlight=float(np.clip(spot/.125,.78,1.05)) if spot>.05 else .83
    return dict(targetDiameterRatio=ratio,relativePupilScale=pupil,highlightScale=highlight,
        highlightAlpha=.30,highlightId=7,pupilColor=color.tolist()+[1.0],whiteColor=white.tolist()+[1.0])


def settings(face,opt):
    def scale(s,ratio,a,b):
        return float(np.float32(np.clip((a-(a-(a-b)*s)/ratio)/(a-b),0,1)))
    eye=deepcopy(face['pupil'])
    for p in eye:
        assert (p['pupilId'],p['blackId'])==(23,0)
        for name in ['pupilW','pupilH']:p[name]=scale(p[name],opt['targetDiameterRatio'],2.,.5)
        for name in ['blackW','blackH']:p[name]=scale(p[name],opt['relativePupilScale'],4.,.4)
        for name in ['pupilColor','whiteColor']:p[name]=np.float32(opt[name]).astype(float).tolist()
    # Keep the card's original highlight and its own catalogue dependencies.
    return dict(pupil=eye)

def apply(raw,dev):
    import native09,library
    old=library.validate(raw)[3]
    opt=json.loads((Path(dev)/'d5.json').read_bytes())['gaze']['iris']
    if opt is None:return raw
    updates=settings(old,opt)
    out=native09.rewrite(raw,updates)
    assert library.validate(out)[3]==dict(old,**updates)
    return out
