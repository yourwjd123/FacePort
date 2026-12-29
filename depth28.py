"""Local camera-space skin support. Never modify neutral geometry or a manual mark."""
import cv2
import numpy as np

def sclera(im,support,mid,span,x,y):
    img=im.astype(float);lum=img.mean(2)
    r,g,b=img.transpose(2,0,1)
    u,v=mid
    region=(abs(x-u)<.36*span)&(abs(y-v)<.13*span)&support
    if region.sum()<180:return
    pale=region&(r-b<np.clip(.49*np.quantile((r-b)[region],.83),14,26))&(r-g<29)&(lum>max(48,.45*np.quantile(lum[region],.86)))
    count,labels,stats,centers=cv2.connectedComponentsWithStats(pale.astype('u1'))
    s=len(im);d=span*s
    possible=[i for i in range(1,count) if .00033*d*d<stats[i,4]<.021*d*d and max(stats[i,2:4])<.174*d]
    best=None
    for i in possible:
        for j in possible:
            dx,dy=(centers[j]-centers[i])/s
            if not (.119*span<dx<.306*span and abs(dy)<.046*span):continue
            cx,cy=(centers[j]+centers[i])/(2*s)
            if abs(cx-u)>.17*span or abs(cy-v)>.082*span:continue
            central=(abs(x-cx)<.21*dx)&(abs(y-cy)<.115*dx)&support
            if central.sum()<8:continue
            contrast=min(np.median(lum[labels==k]) for k in (i,j))-np.median(lum[central])
            if contrast<8:continue
            quality=(stats[i,4]*float(stats[j,4]))**.5*np.exp(-.5*((dx/span-.215)/.063)**2-.5*(dy/span/.029)**2)
            if best is None or quality>best[0]:best=(quality,i,j)
    if not best:return
    _,i,j=best
    lr=(labels==i)|(labels==j)
    a,b=np.quantile(x[lr],[.027,.973])
    if not .175*span<b-a<.42*span:return
    center=(a+b)/2
    l,r=np.quantile(y[lr],[.025,.975])
    if not .019*span<r-l<.128*span:return
    width=np.clip(1.39*(b-a),.304*span,.46*span)
    return np.array([[center-width*.5,np.median(y[labels==i])],
                     [center,l-.109*width],[center+width*.5,np.median(y[labels==j])],
                     [center,r+.047*width]])

def evaluate(im,depth,initial,manual,deeper=None):
    # For each camera ray compare the near layer with the deeper layer,
    # the neighbourhood and the contralateral depth. Small eye highlights
    # and painted lashes on a continuous surface do not count as occluders.
    s=len(im);y,x=np.mgrid[:s,:s]/s
    front,back=depth
    front=front.astype('f');back=back.astype('f')
    skin=(front>-.39)&(front<.16)
    layer=(back>-.365)&(front-back>.032)
    profile=front.copy()
    profile[layer]=back[layer]
    profile=np.maximum(profile,-.40)
    local=cv2.GaussianBlur(profile,(0,0),.018*s)
    folded=layer&((front-local>.018)|(front-profile[:,::-1]>.031))
    suspect=folded|((front-local>.052)&(front-profile[:,::-1]>.034))
    bad=cv2.dilate(suspect.astype('u1'),np.ones((3,3),'u1'))!=0
    support=skin&~bad
    zones=[]
    for j in (0,4,8):
        e=initial[j:j+4]
        z=(x>=e[:,0].min()-.01)&(x<=e[:,0].max()+.01)&(y>=e[:,1].min()-.018)&(y<=e[:,1].max()+.018)
        zones.append(dict(overlap=int((bad&z).sum()),rays=int(z.sum()),missing=int((z&~skin).sum())))
    note=dict(mode='manual' if manual else 'original',zones=zones)
    if manual:return initial,note,None,im
    centers=np.array([initial[[j+1,j+3]].mean(0) for j in (0,4)])
    span=centers[1,0]-centers[0,0]
    if not .16<span<.67:return initial,note,None,im
    pair=[sclera(im,support,c,span,x,y) for c in centers]
    out=initial.copy()
    if all(p is not None for p in pair):
        diff=pair[1][1,0]-pair[0][1,0]
        widths=np.array([np.ptp(p[:,0]) for p in pair])
        heights=np.array([np.ptp(p[:,1]) for p in pair])
        if (.65*span<diff<1.31*span and abs(pair[0][1,1]-pair[1][1,1])<.1*diff
            and widths.max()<1.42*widths.min() and heights.max()<1.62*heights.min()):
            out[:8]=np.vstack(pair)
    cleaned=im
    # The central natural lip crease and layered eyelids are not sufficient
    # evidence of external obstruction. Look for a sheet crossing the lip ROI.
    upper=initial[8:,1].min()
    lip_edge=folded&(abs(x-initial[9,0])<.19)&(y<upper-.016)&(y>upper-.043)
    lip_blocked=bool(zones[2]['overlap']>12 and lip_edge.sum()>.0001*s*s)
    if lip_blocked:
        from landmarks import landmarks
        lip=(abs(x-initial[9,0])<.23)&(abs(y-initial[9,1])<.079)
        # Re-render the second sheet where it agrees with the cheek/lip
        # depth. No synthesized colour or displacement goes into the atlas.
        visible=lip&folded&(abs(back-local)<.036)
        if deeper is not None and visible.any():
            lower=deeper(front-.032)
            cleaned=im.copy()
            cleaned[visible]=lower[visible]
            note['lipRearRays']=int(visible.sum())
        else:
            visible[:]=False
        pts,warn=landmarks(cleaned)
        ij=np.rint(pts[8:]*s).astype(int).clip(0,s-1)
        if ('唇缝不明确' not in warn and (support|visible)[ij[:,1],ij[:,0]].all()
            and np.max(abs(pts[8:]-initial[8:]))<.09):out[8:]=pts[8:]
    note['pair']=bool(np.any(initial[:8]!=out[:8]))
    note['lip']=bool(np.any(initial[8:]!=out[8:]))
    # Keep previous successful D5 measurements on continuous eyes and on
    # ordinary lashes. Fallback candidates still have to pass gaze clearance.
    displacement=float(np.max(np.linalg.norm(out[:8]-initial[:8],axis=1))/span)
    eye_blocked=any(z['overlap']>.07*z['rays'] for z in zones[:2]) and displacement>.067
    note['obstructed']=bool(eye_blocked or lip_blocked)
    if not eye_blocked and lip_blocked:
        out[:8]=initial[:8]
        note['pair']=False
    if not (note['pair'] or note['lip']):return initial,note,None,im
    return out,note,(folded,profile),cleaned

def on_skin(work,q,idx):
    # Cull only triangles conclusively in front of a second local sheet.
    test=getattr(work,'depth28',None)
    if test is None:return np.ones(len(idx),bool)
    mask,reference=test
    pt=q[work.faces[idx]].mean(1)
    i,j=np.rint(pt[:,:2]*len(mask)).astype(int).clip(0,len(mask)-1).T
    return ~(mask[j,i]&(pt[:,2]-reference[j,i]>.025))
