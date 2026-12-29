"""PlayHome head in PH bone space -> M2.7 D5 -> PlayHome. No QR, fitting or game write."""
from pathlib import Path
import sys, json, shutil, argparse, hashlib
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import d5,landmarks,preview,binocular27,depth28
from drivers.generic import ocular
from geometry import smooth

from geometry import require
from drivers.generic.ocular import _border, _shell, _iris, _lining, tune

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
        if getattr(work,'depth28',None) is not None:
            removed[removed]=depth28.on_skin(work,q,np.flatnonzero(removed))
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
    # PlayHome transforms each globe around its own real optical centre.
    # Leave the fitted vertical and depth offsets independent on both sides.
    from binocular27 import offset
    require(offset(C,R)<.65,'双眼深度或高度差异明显，请校对朝向和眼角。')
    pair=None
    clearance=.014*R.max()
    C[:,2]-=clearance
    pivot=C.copy()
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
            
            raise ValueError('转向后的眼球与眼缘间隙不足，请检查眼角和上下眼睑。')
    _lining(work,z,rims,frames,C)
    iris=tune(stats,R) if any(stats) else None
    for i,row in enumerate(report):row['axis']=A[i].tolist()
    if out is not None:np.savez(out/'ocular.npz',center=C,radius=R,axis=A,pivot=pivot,
             left=rims[0],right=rims[1],removed=t[total])
    result=dict(route='PlayHome independent gaze',eyes=report,measurements=stats,iris=iris)
    if check is not None:
        result['audit27']=dict(ratio=offset(C,R),clearance=check,joint=pair)
    return result

def solve(m,img,out,manual=None):
    rot,s,trans=m['rot'],float(m['scale']),m['shift']
    assert np.linalg.det(rot)<0 and np.allclose(rot@rot.T,np.eye(3)) and s>0
    def inverse(q):return (q-trans)@rot.T/s
    p=inverse(m['p']);n=m['n']@rot.T;uv=m['uv'];t=m['t'][:,::-1]
    neck=m['guard'].astype(int).ravel()
    fixed=np.zeros(len(p),bool);fixed[neck]=True
    assert len(neck)>0 and not np.any((m['weight']>0)&~fixed)
    group=fixed[t].any(1).astype('u1')
    mesh=dict(p=p,n=n,uv=uv,t=t,group=group)
    center,w=landmarks.frame(p)
    depth=[]
    im=preview.draw(p,t,0,sz=480,attrs=uv,mode='source',zoom=1/w,center=center,
                    ns=n,light=(0,.1,.94),texture=img,depth_out=depth)
    Image.fromarray(im).save(out/'input.png')
    z,notes=landmarks.landmarks(im)
    if manual:
        z=np.asarray(landmarks.validate(manual))
        notes=[]
    (out/'marks.json').write_text(json.dumps(dict(points=z.tolist(),notes=notes),ensure_ascii=False),'utf8')
    if notes:raise ValueError('定位置信度不足，请检查并确认眼口标记。'+str(notes))
    landmarks.verify(z)
    z=ocular.aperture_marks(z,bool(manual),im)
    landmarks.verify(z)
    def deeper(limit):
        return preview.draw(p,t,0,sz=480,attrs=uv,mode='source',zoom=1/w,center=center,
                            ns=n,light=(0,.1,.94),texture=img,depth_limit=limit)
    candidate,note,filtered,clean=depth28.evaluate(im,depth,z,bool(manual),deeper)
    def run(alternate):
        points,view,layer=(candidate,clean,filtered) if alternate else (z,im,None)
        landmarks.verify(points)
        note['mode']='filtered' if alternate else ('manual' if manual else 'original')
        return solve_surface(points,view,layer)
    def solve_surface(z,im,layer):
        top=im.copy()
        for i,row in enumerate(z):
            cv2.circle(top,tuple(np.round(row*len(im)).astype(int)),2,(0,255,170),-1)
        Image.fromarray(top).save(out/'anchors.png')
        dist=cKDTree(p[neck]).query(p)[0]
        vm=dict(origin=fixed.astype(int),jaw_fade=smooth((dist/w-.015)/.13))
        band=dict(target=neck,top=neck,layers=neck,firstFace=len(t))
        work=d5.Surface(mesh,band,center,w)
        work.validate_pose=True
        work.depth28=layer
        for k in (0,4):
            eye=z[k:k+4]
            for end in (0,1):
                work.split(lambda x:d5.aperture(x,eye)[end],eye[0,0]-.024,eye[2,0]+.024)
        existing=d5.baked_teeth(im,z[8:])
        lip=d5.lip_path(im,z[8:],bool(manual),existing)
        work.split(lambda x:np.interp(x,*lip),z[8,0]-.028,z[10,0]+.028,True)
        work.lining(z[8:])
        if len(m['hair_p']):
            np.savez(out/'locks.npz',inverse(m['hair_p']))
        weight,shared=d5.boundary_weights(work,vm,out,dict(kind='hair' if len(m['hair_p']) else 'bald'))
        frames,protected=d5.motion(work,z,band,lip,vm,weight)
        guard=np.flatnonzero(weight==0)
        work.fixed=np.union1d(protected,guard)
        gaze=open_eyes(work,z,frames,im,out)
        spec=dict(np.load(out/'ocular.npz'))
        # PH rotates each sphere about its own measured centre. Also check PH centres separately.
        C,R=spec['center'],spec['radius']
        rims=[spec['left'],spec['right']]
        gaps=binocular27.clearance(work,frames,rims,C,R,C)
        assert binocular27.reliable(gaps,R)
        assert np.array_equal(work.v[:len(p)],np.c_[p,n,uv])
        assert all(not move[work.fixed].any() for move in frames.values())
        assert np.isfinite(work.v).all() and work.faces.max()<len(work.v)<200000
        assert np.array_equal(work.faces[work.group==1],t[group==1])
        result=dict(backend='D5 + PH independent gaze',depth28=note.copy(),manual=bool(manual),
                    original=len(p),vertices=len(work.v),triangles=len(work.faces),lips=len(work.lips),
                    sharedHair=len(shared),protected=len(work.fixed),guardedNeck=len(neck),sourceTeeth=existing,
                    iris=gaze,marks=z.tolist(),center=center.tolist(),width=w,
                    phEyeGapMM=(np.array(gaps['minGap'])*s*1000).tolist(),
                    phEyeFrontCoverMM=(np.array(gaps['neutralCover'])*s*1000).tolist(),
                    motions={k:int(np.any(d,1).sum()) for k,d in frames.items()})

        print('D5',len(p),len(work.v),len(frames),'gaps (mm)',result['phEyeGapMM'],flush=True)

        (out/'marks.json').write_text(json.dumps(dict(points=z.tolist(),notes=notes),ensure_ascii=False),'utf8')
        return work,frames,spec,result


    prefer=filtered is not None and note.get('obstructed',False)
    if prefer:
        try:return run(True)
        except ValueError as problem:note['candidateError']=str(problem)
    try:return run(False)
    except ValueError as first:
        if filtered is None or prefer:raise
        try:return run(True)
        except ValueError as problem:
            raise first from problem

def patch_atlas(img,src,out,work,info):
    """Only write to two empty rectangles, beyond the cut source tiles and away from the polar neck chart."""
    ua=work.v[:,6:].copy()
    mucosa=work.inner.ravel()
    eyelids=np.arange(mucosa.max()+1,len(ua))
    # Run the original M2.7 oral shading recipe on a standalone auxiliary atlas.
    aux=out/'oral'
    aux.mkdir(exist_ok=True)
    side=2048
    Image.new('RGB',(side,side)).save(aux/'face.png')
    d5.shade_mouth(aux,info['sourceTeeth'])
    ocular.swatch(aux,info['iris']['iris'])
    wedge=Image.open(aux/'face.png')
    for ids,start,end,xy,extent in [
          (mucosa,[.65,.15],[.86,.32],[.080,.899],[.20,.080]),
          (eyelids,[.669,.022],[.692,.105],[.790,.900],[.025,.076])]:
        x0=np.asarray(start);x1=np.asarray(end)
        xy=np.asarray(xy);extent=np.asarray(extent)
        assert ((ua[ids]>=x0)&(ua[ids]<=x1+1e-8)).all()
        a,b=np.rint((x0*side,x1*side)).astype(int)
        l,r=np.rint((xy*img.size,(xy+extent)*img.size)).astype(int)
        uv0=ua[work.faces[work.faces.max(1)<mucosa.min()]]
        assert not (((uv0.max(1)>(xy-.005)).all(1))&((uv0.min(1)<(xy+extent+.005)).all(1))).any()
        block=wedge.crop(tuple(np.r_[a,b])).resize(tuple(r-l),Image.Resampling.LANCZOS)
        pad=12
        fill=Image.fromarray(np.pad(np.array(block),((pad,pad),(pad,pad),(0,0)),mode='edge'))
        fill.putalpha(56)
        img.paste(fill,tuple(l-pad))
        ua[ids]=(l+(ua[ids]*side-a)*(r-l)/(b-a))/img.size
    img.save(out/'head.png',compress_level=2)

    return ua

def eye_chart(stat,calibration):
    # Reconstruct only the visible optical parameters from the imported image.
    # A dark limbal ring, two glints and an angular iris profile avoid projecting
    # eyelids, lashes or already painted occlusion onto the moving eye.
    size=512
    v,u=(np.mgrid[:size,:size]-(size-1)*.5)/(.305*size)
    r=np.hypot(u,v);phi=np.arctan2(v,u)
    iris=np.array(stat['rgbIris'] if stat else [65.,48.,38.])
    white=np.array(stat['rgbWhite'] if stat else [170.,161.,161.])
    pupil=(stat or {}).get('pupilFraction') or .29
    bright=np.clip((stat or {}).get('sourceHighlightFraction',.1),.07,.135)
    cols=iris[None,None,:]*(.84+.17*r+.19*v+.06*np.cos(45*phi+r*5)+.047*np.sin(72*phi-r*2))[:,:,None]
    cols*=1-.60*smooth((r-.73)/.22)[:,:,None]
    cols+=smooth((v-.04)/.6)[:,:,None]*[12,12,10]
    def blend(a,c):
        return cols*(1.-a[:,:,None])+np.asarray(c)*a[:,:,None]
    cols=blend(1-smooth((r-pupil+.04)/.09),[12,7,8])
    cols=blend(smooth((r-.955)/.09),np.clip(white*1.18+8,116,218))
    cols=blend(.28*np.exp(-((r-1.00)**2)/.014),[34,21,21])
    d=np.hypot(u+.31,v+.38)/bright
    cols=blend(.13*np.exp(-d*d/11.),[249,239,231])
    cols=blend(.88*(1-smooth((d-.65)/.67)),[255,248,248])
    d=np.hypot(u+.45,v+.26)/bright
    cols=blend(.52*(1-smooth((d-.32)/.42)),[230,225,225])
    return np.clip(cols,0,255).astype('u1')

def globes(out,spec,info,m):
    # Full spheres with one centre each. Polar mapping avoids the duplicate
    # iris on a back hemisphere after rotation. UV rects stay 2% inside tile.
    rot,s,shift=m['rot'],float(m['scale']),m['shift']
    C,R,A=spec['center'],spec['radius'],spec['axis']
    stats=info['iris']['measurements']
    valid=[v for v in stats if v]
    scale=.4475*(info['iris']['iris']['targetDiameterRatio'] if valid else 1.)
    ar=np.arcsin(scale)
    rows,cols=48,72
    polar=np.arange(1,rows)*np.pi/rows
    phase=np.arange(cols)*2.*np.pi/cols
    a,b=np.meshgrid(polar,phase,indexing='ij')
    v=np.c_[(np.sin(a)*np.cos(b)).ravel(),(np.sin(a)*np.sin(b)).ravel(),np.cos(a).ravel()]
    v=np.vstack([v,[0.,0.,1.],[0.,0.,-1.]])
    k=np.arange(len(v)-2).reshape(-1,cols)
    nextcol=np.roll(k,-1,axis=1)
    f=np.vstack([np.c_[k[:-1].ravel(),k[1:].ravel(),nextcol[1:].ravel()],
                 np.c_[k[:-1].ravel(),nextcol[1:].ravel(),nextcol[:-1].ravel()],
                 np.c_[k[0]*0+len(v)-2,k[0],nextcol[0]],
                 np.c_[k[0]*0+len(v)-1,nextcol[-1],k[-1]]])
    assert np.min((np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])*v[f[:,0]]).sum(1))>0
    radial=np.minimum(.48,.305*a/ar)
    uv=np.c_[(radial*np.cos(b)).ravel(),(-radial*np.sin(b)).ravel()]
    uv=np.vstack([uv,[0.,0.],[.48,0.]])+.5
    pp=[];nn=[];uu=[];tt=[];patch=[]
    for i,(c,r,axis) in enumerate(zip(C,R,A)):
        gaze=Rotation.align_vectors(axis[None],[[0.,0.,1.]])[0]
        g=gaze.apply(v)
        pp.append((g*r+c)@rot*s+shift)
        nn.append(g@rot)
        uu.append((uv+[i,0])*[.5,1.])
        tt.append(f[:,::-1]+i*len(v))
        patch.append(eye_chart(stats[i] or (valid[0] if valid else None),info['iris']['iris']))
    e=dict(p=np.vstack(pp),n=np.vstack(nn),t=np.vstack(tt),uv=np.vstack(uu),
           center=C@rot*s+shift,axis=A@rot,radius=R*s)
    assert np.allclose(np.linalg.norm(e['p'].reshape(2,-1,3)-e['center'][:,None,:],axis=-1),e['radius'][:,None])
    Image.fromarray(np.hstack(patch)).save(out/'eyes.png')
    return e

def export(src,out,m,img,work,frames,spec,info):
    rot,s,trans=m['rot'],float(m['scale']),m['shift']
    uv=patch_atlas(img,src,out,work,info)
    p=work.v[:,:3]@rot*s+trans
    n=work.v[:,3:6]@rot
    total=len(p);old=len(m['p'])
    assert np.allclose(p[:old],m['p']) and np.array_equal(uv[:old],m['uv'])
    p[:old]=m['p'];n[:old]=m['n']
    frames={k:(d@rot*s).astype('<f4') for k,d in frames.items()}
    assert len(frames)==39 and all(d.shape==p.shape for d in frames.values())
    head=dict(p=p,n=n,uv=uv,t=work.faces[:,::-1],
              body=np.r_[m['body'],np.full(total-old,-1)],weight=np.r_[m['weight'],np.zeros(total-old)],**frames)

    eyes=globes(out,spec,info,m)
    info['phGlobeCenter']=eyes['center'].tolist()
    info['phGlobeRadius']=eyes['radius'].tolist()
    info['phGlobePole']=eyes['axis'].tolist()
    info['phOpticalSupport']=refine(out,head,spec,info,work,rot)
    return head,eyes

def normalize(n):
    return n/np.maximum(1e-12,np.linalg.norm(n,axis=-1,keepdims=True))
def paint(p,uv,t,factor,tint,img,field=None):
    ids=t[(factor[t].max(axis=1)>.001)]
    h,w=img.shape[:2]
    alpha=np.zeros((h,w),np.float32)
    for f in ids:
        co=uv[f]*[w,h]-.5
        x0,y0=np.clip(np.floor(np.min(co,axis=0)).astype(int),[0,0],[w-1,h-1])
        x1,y1=np.clip(np.ceil(np.max(co,axis=0)).astype(int),[0,0],[w-1,h-1])
        d=co[1:]-co[0]
        det=d[0,0]*d[1,1]-d[1,0]*d[0,1]
        if abs(det)<1e-6:continue
        y,x=np.mgrid[y0:y1+1,x0:x1+1]
        a,b=((np.stack([x,y],axis=-1)-co[0])@np.linalg.inv(d)).transpose(2,0,1)
        c=1-a-b
        if field is None:
            weight=c*factor[f[0]]+a*factor[f[1]]+b*factor[f[2]]
        else:
            vals=c[...,None]*p[f[0]]+a[...,None]*p[f[1]]+b[...,None]*p[f[2]]
            weight=field(vals[:,:,0],vals[:,:,1])
        inside=(c>=0)&(a>=0)&(b>=0)
        ys,xs=y[inside],x[inside]
        alpha[ys,xs]=np.maximum(alpha[ys,xs],weight[inside])
    alpha=cv2.GaussianBlur(cv2.dilate(alpha,np.ones((3,3),np.uint8)),(3,3),.7)
    ys,xs=np.where(alpha>.0001)
    col=img[ys,xs,:3].astype(float)
    amount=alpha[ys,xs,None]
    img[ys,xs,:3]=np.round(col*(1-amount)+tint*amount).clip(0,255).astype('uint8')
    return len(ys)

def refine(out,d,edges,report,work,rot):
    img=np.array(Image.open(out/'head.png').convert('RGBA'))
    labels=np.array(report['marks'])
    center=np.array(report['center']);w=report['width']
    points=work.v[:,:3]
    index=dict(inner=work.inner)
    q=d5.rows(points,center,w)
    x,y,z=q.T
    forward=d['n']@rot.T

    original=index['inner'].max()+1
    face_end=index['inner'].min()
    valid=np.arange(len(x))<face_end
    triangles=d['t'][d['t'].max(1)<face_end]
    add=[]
    result=[]
    for side,key in enumerate(('left','right')):
        lid=labels[side*4:side*4+4]
        width=lid[2,0]-lid[0,0]
        h=lid[3,1]-lid[1,1]
        cx=(lid[2,0]+lid[0,0])*.5
        cy=(lid[3,1]+lid[1,1])*.5
        near=valid&(abs(x-cx)<.91*width)&(abs(y-cy)<2.1*h)&(z>-.35)
        start,end=d5.aperture(x,lid)
        u=2*(x-cx)/width
        stripe=1.-smooth((abs(u)-.7)/.43)
        # Estimate neutral, unshadowed skin and supporting normals from this same socket.
        upper=(start-y)/h
        lower=(y-end)/h
        sample=near&(forward[:,2]>.42)&(abs(u)<.93)&(lower>.56)&(lower<1.43)
        raw=d['uv'][sample]*img.shape[1::-1]-.5
        if len(raw)<4:raw=d['uv'][near&(lower>0)]*img.shape[1::-1]-.5
        skin=np.median(cv2.remap(img,raw[:,None,:].astype('f'),None,cv2.INTER_LINEAR)[:,0,:3],axis=0)
        # Disconnected lash spurs have dark, nearly horizontal tip normals. Blend
        # with smooth surrounding support, while leaving the deepest lash margin dark.
        anchor=np.where(near&(forward[:,2]>.58)&((lower>.79)|(upper>.89)))[0]
        if len(anchor)<8 or len(raw)<2:
            result.append(dict(eye=key,warning='眼周样本不足，保留原贴图'))
            continue
        ids=np.where(near&(stripe>.0)&((abs(lower)<1.1)|(abs(upper)<1.)))[0]
        dist,idx=cKDTree(q[anchor]*[1,1,.6]).query(q[ids]*[1,1,.6],k=min(20,len(anchor)))
        sup=normalize(np.sum(forward[anchor[idx]]/(.17*h+dist[:,:,None])**2,axis=1))
        amt=(stripe[ids]*(.98*(1-smooth((abs(lower[ids]-.47)-.37)/.38))+.18*(1-smooth(abs(upper[ids])/.66))))[:,None]
        forward[ids]=normalize(forward[ids]*(1.-amt)+sup*amt)
        dark=near*stripe*smooth((upper+.008)/.16)*(1-smooth((upper-.14)/.57))
        # Pale lid overlay replaces only the stretched strip immediately above the iris.
        def tintUpper(ux,uy):
            upper,_=d5.aperture(ux,lid)
            a=(upper-uy)/h
            l=1.-smooth((abs(2*(ux-cx)/width)-.6)/.51)
            return .51*l*smooth((a-.022)/.105)*(1.-smooth((a-.137)/.40))
        wash=paint(q,d['uv'],triangles,near,skin*[.97,.94,.93],img,tintUpper)
        mask=near*stripe*(1-smooth((abs(lower-.36)-.09)/.40))*smooth((lower-.03)/.21)
        def tintLower(ux,uy):
            _,lower=d5.aperture(ux,lid)
            a=(uy-lower)/h
            l=1.-smooth((abs(2*(ux-cx)/width)-.83)/.50)
            return .44*l*smooth((a-.13)/.21)*(1.-smooth((a-.5)/.31))
        washed=paint(q,d['uv'],triangles,near,skin,img,tintLower)
        # M2.7 builds three strips per eye. Resolve open boundary ends of
        # disconnected source sheets by pairing opposite edge endpoints.
        seg=edges[key]
        nodes,occ=np.unique(seg,return_counts=True)
        ends=nodes[occ==1]
        corner=[]
        for i in ends:
            ix=int(np.where(seg==i)[1][0])
            choice=np.intersect1d(seg[:,1-ix],ends)
            if not len(choice):continue
            j=choice[np.argmin(np.linalg.norm(q[choice]-q[i],axis=1))]
            if ix!=1 or np.linalg.norm(q[i]-q[j])>.4*width:continue
            other=np.intersect1d(seg[:,1],ends)
            if i!=other[np.argmin(np.linalg.norm(q[other]-q[j],axis=1))]:continue
            corner.append([int(i),int(j)])
        anchor=original+(0 if side==0 else 3*len(np.unique(edges['left'])))
        lidrows=anchor+np.arange(3)[:,None]*len(nodes)+np.arange(len(nodes))[None,:]
        assert np.allclose(points[lidrows[0]],points[nodes])
        patches=[]
        for i,j in corner:
            a,b=lidrows[:,np.searchsorted(nodes,[i,j])].T
            for k in range(2):
                patches.extend([[a[k+1],a[k],b[k]],[b[k+1],a[k+1],b[k]]])
        if patches:d['t']=np.vstack([d['t'],patches])
        result.append(dict(eye=key,normalBlendCount=len(ids),sampleColor=skin.tolist(),
            lidTexels=wash,lowerTexels=washed,corners=corner))

    valid2=(np.linalg.norm(d['n']-forward@rot,axis=1)>1.e-8)&valid
    d['n'][valid2]=forward[valid2]@rot
    Image.fromarray(img).save(out/'head.png',compress_level=1)
    return result
