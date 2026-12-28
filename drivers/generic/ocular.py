"""Open a textured D5 aperture and seat two independent native D4.1 eyeballs.

All points are measured in the local, aligned head frame.  The source
positions, UVs and the original 39 expression fields remain intact.
"""
import numpy as np
import cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from geometry import require
from .eye_fit import fit_shell, unit
from .eye_iris import measure, tune

GAZE={'gazeLeft':(-18,0),'gazeRight':(18,0),'gazeUp':(0,-12),'gazeDown':(0,12)}
PREVIEW_COUNT=2*27*53

def aperture_marks(marks, manual, im):
    # Find the left and right patches of sclera. White is assessed against
    # local skin colour, avoiding the upper lashes and bright pupil highlights.
    z=marks.copy()
    if manual:return z
    s=len(im)
    rgb=im.astype(float)
    red=rgb[:,:,0]-rgb[:,:,2]
    luma=rgb.mean(2)
    yy,xx=np.mgrid[:s,:s]/s
    for i in (0,4):
        q=z[i:i+4]
        q[:,0]=q[:,0].mean()+.84*(q[:,0]-q[:,0].mean())
        q[:,1]=q[[1,3],1].mean()+.91*(q[:,1]-q[[1,3],1].mean())
        w=np.ptp(q[:,0]);h=np.ptp(q[:,1])
        cx=q[1,0];cy=(q[1,1]+q[3,1])*.5
        win=(abs(xx-cx)<.60*w)&(abs(yy-cy)<.70*h)
        pale=win&(red<np.clip(np.percentile(red[win],66)*.63,14,23))&(luma>78)
        num,label,stats,centroid=cv2.connectedComponentsWithStats(pale.astype('u1'))
        good=[];ends=[]
        for sign in (-1,1):
            candidates=np.flatnonzero((stats[:,4]>.009*w*h*s*s)&
                   (sign*(centroid[:,0]/s-cx)>.082*w)&(abs(centroid[:,1]/s-cy)<.59*h))
            candidates=candidates[candidates>0]
            if not len(candidates):break
            selected=candidates[np.argmax(stats[candidates,4])]
            x=xx[label==selected];y=yy[label==selected]
            edge=(sign*x>np.quantile(sign*x,.86))
            ends.append([np.quantile(sign*x,.98)*sign+sign*.051*w,np.median(y[edge])])
            good.append((x,y))
        if len(ends)!=2:
            # Hard lashes and layered eye textures can disconnect one side.
            # Use the combined neutral-colour envelope only when it spans
            # both sides of the measured pupil and both canthi have support.
            pool=win&(red<15)&(luma>100)
            if pool.sum()<.055*w*h*s*s:continue
            left,right=np.quantile(xx[pool],[.025,.975])
            if right-left<.45*w:continue
            mid=(left+right)*.5
            good=[];ends=[]
            for sign in (-1,1):
                region=pool&((xx-mid)*sign>.12*w)
                if region.sum()<.01*w*h*s*s:break
                x,y=xx[region],yy[region]
                edge=sign*x>np.quantile(sign*x,.84)
                ends.append([np.quantile(sign*x,.97)*sign+sign*.072*w,np.median(y[edge])])
                good.append((x,y))
            if len(ends)!=2:continue
        a,c=np.array(ends)
        width=c[0]-a[0]
        if not .52*w<width<1.24*w or abs(a[1]-c[1])>.82*h:continue
        center=(a[0]+c[0])*.5
        if abs(center-cx)>.26*w:continue
        q[0],q[2]=a,c
        q[[1,3],0]=center
        low=[];high=[]
        for x,y in good:
            for u in np.unique(x):
                if abs(u-center)>.39*width:continue
                rho=(u-a[0])/width
                line=a[1]+rho*(c[1]-a[1])
                k=max(.24,(1-(2*rho-1)**2)**.8)
                low.append((np.min(y[x==u])-line)/k)
                high.append((np.max(y[x==u])-line)/k)
        if len(low)>4:
            btm=np.clip(.5*(a[1]+c[1])+np.quantile(high,.83)+.015*w,cy+.22*h,cy+.80*h)
            top=np.clip(.5*(a[1]+c[1])+np.quantile(low,.17)-.028*w,cy-.67*h,cy-.24*h)
            q[1,1]=min(top,a[1]-.004,c[1]-.004)
            q[3,1]=max(btm,a[1],c[1])
    return paired_apertures(marks,z,rgb)


def paired_apertures(initial, measured, rgb):
    """Retry inconsistent automatic eye spans with paired scleral evidence.

    A lash or temple can become the outer corner if the initial pupil is
    off-centre. Require two separate bright patches around a dark core in
    *each* eye. Use their own contours, never mirror or move source vertices.
    """
    widths=np.array([np.ptp(measured[k:k+4,0]) for k in (0,4)])
    if widths.max()<1.25*widths.min():return measured
    s=len(rgb)
    y,x=np.mgrid[:s,:s]/s
    gray=rgb.mean(2)
    red=rgb[:,:,0]-rgb[:,:,2]
    out=measured.copy()
    ipd=initial[5,0]-initial[1,0]
    if ipd<=0:return measured
    for k in (0,4):
        e=initial[k:k+4]
        cx,cy=e[[1,3]].mean(0)
        win=(abs(x-cx)<.38*ipd)&(abs(y-cy)<.156*ipd)
        if win.sum()<64:return measured
        neutral=red<np.clip(.46*np.quantile(red[win],.80),15,32)
        pale=win&neutral&(gray>max(55,.41*np.quantile(gray[win],.80)))
        count,labels,stats,centers=cv2.connectedComponentsWithStats(pale.astype('u1'))
        candidates=[]
        for i in range(1,count):
            l,t,w,h,area=stats[i]/s
            if area/s<.002*ipd**2 or h<.05*ipd or max(w,h)>.24*ipd:continue
            if abs(centers[i,1]/s-cy)>.085*ipd:continue
            candidates.append(i)
        pairs=[]
        for i in candidates:
            for j in candidates:
                dx,dy=(centers[j]-centers[i])/s
                if not (.13*ipd<dx<.34*ipd and abs(dy)<.06*ipd):continue
                mx,my=(centers[i]+centers[j])/(2*s)
                if abs(mx-cx)>.16*ipd:continue
                middle=(abs(x-mx)<.18*dx)&(abs(y-my)<.10*dx)
                if not middle.any():continue
                level=np.median(gray[middle])
                if level>.78*min(np.median(gray[labels==q]) for q in (i,j)):continue
                pairs.append((stats[i,4]*float(stats[j,4]),i,j))
        if not pairs:return measured
        _,i,j=max(pairs)
        a,b=labels==i,labels==j
        l,r=np.quantile(x[a],.035),np.quantile(x[b],.965)
        span=r-l
        if not .22*ipd<span<.47*ipd:return measured
        mid=(l+r)*.5
        edge=[]
        for mask,sign in ((a,-1),(b,1)):
            outer=mask&(sign*x>=np.quantile(sign*x[mask],.72))
            edge.append([mid+sign*.64*span,np.median(y[outer])])
        top,bot=np.quantile(y[a|b],[.018,.982])
        if not .15*span<bot-top<.57*span:return measured
        out[k:k+4]=[edge[0],[mid,min(top-.11*span,min(q[1] for q in edge)-.004)],
                    edge[1],[mid,max(bot+.023*span,max(q[1] for q in edge)+.004)]]
    extent=np.array([np.ptp(out[k:k+4],axis=0) for k in (0,4)])
    if (extent.max(0)>extent.min(0)*[1.17,1.32]).any():return measured
    if abs(out[1,1]-out[5,1])>.09*ipd:return measured
    return out


def _iris(im,e,w):
    from d5 import aperture
    x,y=np.meshgrid(np.linspace(e[0,0],e[2,0],257),
                    np.linspace(e[:,1].min(),e[:,1].max(),99))
    tex=cv2.remap(im,(x*len(im)).astype('f'),(y*len(im)).astype('f'),cv2.INTER_LINEAR)
    a,b=aperture(x,e)
    return measure(tex.astype(float),(y>=a)&(y<=b),np.ptp(x)*w,np.ptp(y)/np.ptp(x))

def _border(faces,mask,ids):
    # Match across UV duplicates using their coincident positions.
    def edges(f):
        return np.stack((f,np.roll(f,-1,axis=1)),axis=-1).reshape(-1,2)
    def key(ed):
        a,b=np.sort(ids[ed],1).T
        return a.astype('i8')*len(ids)+b
    outside=edges(faces[~mask])
    return outside[np.isin(key(outside),key(edges(faces[mask])))]

def _shell(p,tri,e,border,work,frames,common):
    from d5 import rows,aperture
    q=rows(p,work.center,work.w)
    ids=np.unique(border)
    x,y,_=q[ids].T
    upper,lower=aperture(x,e)
    top=y<=(upper+lower)*.5
    require(min(top.sum(),(~top).sum())>=4,'眼缘采样不足，请校正两个眼角及上下睑标记。')
    c,r,pole,detail=fit_shell(p[np.unique(tri)],p[ids[top]],p[ids[~top]],common)
    width=detail['width']
    # A spherical clearance constraint across blink, wink and smile.  Keep
    # the original face fixed and recess the globe, never move the face.
    points=np.vstack([p[ids]]+[p[ids]+frames['f'+str(i)][ids] for i in range(1,16)])
    dist=np.sum((points[:,:2]-c[:2])**2,1)
    zlim=points[:,2]-np.sqrt(np.maximum(0,(r+.006*width)**2-dist))
    c[2]=min(c[2],zlim.min())
    detail.update(center=c.tolist(),rimCount=len(ids),eyeFaces=len(tri),
                  minRimGap=float(np.linalg.norm(points-c,axis=1).min()-r))
    return c,r,pole,detail

def _lining(work,z,rims,frames,C):
    """Create dark, continuous under-lid strips behind each exposed skin edge.

    Co-located vertices keep their exact parent deltas. The recessed strip
    extends into the globe and follows the full closure of each individual lid.
    """
    from d5 import aperture,rows
    for side,edges in enumerate(rims):
        e=z[side*4:side*4+4]
        width=(e[2,0]-e[0,0])*work.w
        ids,edge=np.unique(edges,return_inverse=True)
        s=work.v[ids]
        x,y,_=rows(s[:,:3],work.center,work.w).T
        a,b=aperture(x,e)
        top=y<=(a+b)*.5
        direction=np.where(top,-1.,1.)
        span=np.maximum(0,b-a)
        near=np.minimum(.01*width,.12*span*work.w)*direction
        v=np.tile(s,(3,1,1))
        v[1,:,1]+=near;v[1,:,2]-=.005*width
        v[2,:,1]+=near;v[2,:,2]=C[side,2]
        v[:,:,3:6]=[0,0,1]
        v[:,:,6]=.68
        v[:,:,7]=np.array([.029,.049,.098])[:,None]
        i,j=edge.reshape(-1,2).T
        k=np.arange(s.shape[0])
        start=len(work.v)
        face=[]
        for r in (0,1):
            u=start+r*len(s)+k
            t=u+len(s)
            face.extend([np.c_[u[j],u[i],t[i]],np.c_[u[j],t[i],t[j]]])
        new=np.vstack(face)
        work.v=np.vstack([work.v,v.reshape(-1,8)])
        work.faces=np.vstack([work.faces,new])
        work.group=np.r_[work.group,np.zeros(len(new),work.group.dtype)]
        for name,move in frames.items():
            d=np.tile(move[ids],(3,1,1))
            key=int(name[1:])
            if key in (1,5,6,12,15) or key in ((3,8,11) if not side else (2,7,10)):
                # Keep a fine, overlapping lash line even where narrow, folded
                # triangles limited the skin's displacement along one canthus.
                lift={5:1.,6:.35,7:.35,8:.35,10:.76,11:.76,12:.76,15:-.16}.get(key,0)
                root=np.maximum(0,1-((x-e[0,0])*2/(e[2,0]-e[0,0])-1)**2)
                line=a+span*(.735+.069*root-.21*root*lift)
                yclose=(.5-line)*work.w+work.center[1]+direction*.009*width
                d[1:,:,1]=yclose-v[1:,:,1]
            frames[name]=np.vstack([move,d.reshape(-1,3)])



def open_eyes(work,z,frames,im,out):
    from d5 import rows,aperture
    p=work.v[:,:3];t=work.faces
    q=rows(p,work.center,work.w)
    x,y,depth=q[t].mean(1).T
    ids=np.unique(p.round(8),axis=0,return_inverse=True)[1].ravel()
    total=np.zeros(len(t),bool)
    centers=[];radius=[];axes=[];stats=[];report=[];rims=[]
    common=.74*max(z[2,0]-z[0,0],z[6,0]-z[4,0])*work.w
    for j in (0,4):
        e=z[j:j+4]
        a,b=aperture(x,e)
        # Use the centre of each already split triangle in this opening.
        # Limit selection to the front skin, excluding hair and the neck.
        removed=(work.group==0)&(depth>-.39)&(y>a)&(y<b)&(x>e[0,0])&(x<e[2,0])
        require(removed.sum()>=8,'眼表网格不足，请重新定位眼角和上下眼睑。')
        border=_border(t,removed,ids)
        c,r,pole,row=_shell(p,t[removed],e,border,work,frames,common)
        stat=_iris(im,e,work.w)
        if stat:
            uv=np.array(stat['centerUV'] or [stat['irisX'],.41])
            pt=e.min(0)+uv*np.ptp(e,axis=0)
            target=(pt-.5)*[work.w,-work.w]+work.center[:2]
            xy=(target-c[:2])/r
            if np.linalg.norm(xy-pole[:2])*r<.133*row['width'] and np.linalg.norm(xy)<.45:
                pole=np.r_[xy,np.sqrt(1-xy@xy)]
        centers.append(c);radius.append(r);axes.append(pole);rims.append(border)
        stats.append(stat);report.append(row)
        total|=removed
    C,R,A=np.array(centers),np.array(radius),np.array(axes)
    require(C[0,0]<C[1,0],'左右眼位置异常，请重新校正头模朝向。')
    # HS2 only permits individual X pivots. Keep optical centres independent
    # but avoid large eccentricities during look rotation on asymmetric heads.
    from binocular27 import PairOffset, facts, joint, offset
    pair=None
    if offset(C,R)>.12:
        problem=facts(C,R,work,z)
        solution=joint(C,R)
        if solution is None:raise PairOffset(problem)
        C,pair=solution
    pivot=C.copy();pivot[:,1:]=pivot[:,1:].mean(0)
    require((np.linalg.norm(C-pivot,axis=1)/R).max()<=.12,
            '双眼高度或深度差过大，请校正朝向、眼角和上下睑。')
    # Rotate about the common HS2 Y/Z. Bound eccentric centre travel during
    # combined yaw and pitch and compensate on both eyes by the same depth.
    clearance=.59*np.linalg.norm(C-pivot,axis=1).max()+.014*R.max()
    C[:,2]-=clearance
    pivot[:,2]-=clearance
    for i,row in enumerate(report):row.update(center=C[i].tolist(),extraRecess=float(clearance))
    first=int(work.band['firstFace'])
    work.band['firstFace']=np.array(first-int(total[:first].sum()))
    work.faces=t[~total];work.group=work.group[~total]
    from d5 import guard_motion
    guard_motion(work,frames)
    check=None
    if pair is not None or getattr(work,'validate_pose',False):
        import binocular27
        check=binocular27.clearance(work,frames,rims,C,R,pivot)
        if not binocular27.reliable(check,R):
            if pair is not None:raise PairOffset(problem)
            raise ValueError('转向后的眼球与眼缘间隙不足，请检查眼角和上下眼睑。')
    _lining(work,z,rims,frames,C)
    iris=tune(stats,R) if any(stats) else None
    for i,row in enumerate(report):row['axis']=A[i].tolist()
    if out is not None:np.savez(out/'ocular.npz',center=C,radius=R,axis=A,pivot=pivot,
             left=rims[0],right=rims[1],removed=t[total])
    result=dict(route='D4.1 native look',eyes=report,measurements=stats,iris=iris)
    if check is not None:
        result['audit27']=dict(ratio=offset(C,R),clearance=check,joint=pair)
    return result

def swatch(stage,calibration):
    # Standalone preview chart. This chart is never used as the native iris.
    with Image.open(stage/'face.png') as tex:
        side=round(tex.width*.10)
        y,x=np.mgrid[:side,:side]/side*2-1.
        x,y=x/.72,y/.72
        r=np.hypot(x,y)
        color=np.array([77,54,44]) if calibration is None else np.asarray(calibration['pupilColor'][:3])*420
        rgb=np.empty(r.shape+(3,));rgb[:]=[224,216,215]
        mask=r<=1
        rgb[mask]=color*(1-.42*y[mask,None])
        rgb[(r>.88)&mask]*=.52
        rgb[r<.35]=[17,12,14]
        rgb[np.hypot(x+.31,y+.42)<.15]=[255,251,239]
        tex.paste(Image.fromarray(rgb.clip(0,255).astype('u1')),(round(tex.width*.55),round(tex.width*.017)))
        shade=np.linspace(0,1,side)[:,None,None]
        strip=np.broadcast_to([60,29,28]+shade*np.array([93,80,73]),(side,max(8,side//3),3))
        tex.paste(Image.fromarray(strip.astype('u1')),(round(tex.width*.665),round(tex.width*.016)))
        tex.save(stage/'face.png',compress_level=1)

def preview(root,mode,p,t,n,uv):
    import json
    with np.load(root/'ocular.npz') as data:
        C,R,A,B=[data[k] for k in ('center','radius','axis','pivot')]
    cal=json.loads((root/'d5.json').read_bytes())['gaze']['iris']
    scale=.4475*(cal['targetDiameterRatio'] if cal else 1.)
    angle=Rotation.from_euler('yx',GAZE.get(mode,(0,0)),degrees=True)
    a,b=np.mgrid[.0001:2.16:27j,0:2*np.pi:53j].reshape(2,-1)
    v=np.c_[np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)]
    eye_uv=np.clip(v[:,:2]*(.72/scale),-.96,.96)
    eye_uv=eye_uv*[.05,-.05]+[.60,.067]
    ix=np.arange(len(v)).reshape(27,53)[:-1,:-1].ravel()
    faces=np.vstack([np.c_[ix,ix+53,ix+54],np.c_[ix,ix+54,ix+1]])
    for c,r,axis,pivot in zip(C,R,A,B):
        turn=Rotation.align_vectors(axis[None],[[0.,0.,1.]])[0]
        normal=turn.apply(v)
        points=angle.apply(c+r*normal-pivot)+pivot
        t=np.vstack([t,faces+len(p)]);p=np.vstack([p,points])
        n=np.vstack([n,angle.apply(normal)]);uv=np.vstack([uv,eye_uv])
    return p,t,n,uv

