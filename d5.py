"""D5. Local facial motion derived from the current surface and editable landmarks.

Source coordinates are never fitted to a template. Cutting a triangle inserts
barycentric copies of its position and UV. Original vertices remain in place.
"""
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from geometry import require, smooth, unit
import landmarks

def rows(p,center,w):
    return (p-center)*[1,-1,1]/w+[.5,.5,0]

def aperture(x,marks):
    a,b,c,d=marks
    u=np.clip((x-a[0])/(c[0]-a[0]),0,1)
    line=a[1]+u*(c[1]-a[1])
    def curve(k):
        v=np.clip((k[0]-a[0])/(c[0]-a[0]),.18,.82)
        r=np.where(u<v,(u-v)/v,(u-v)/(1-v))
        return line+(k[1]-a[1]-v*(c[1]-a[1]))*np.maximum(0,1-r*r)**.8
    return curve(b),curve(d)

def baked_teeth(im,points):
    # A mouth already painted open on a single skin mesh must not get
    # a second row of teeth. Look for a substantial achromatic inner strip.
    s=len(im)
    a,b,c=points
    u=(c[0]-a[0])*s
    x,y=b*s
    i,j=max(0,int(y-.068*u)),min(s,int(y+.10*u))
    l,r=max(0,int(x-.24*u)),min(s,int(x+.24*u))
    strip=im[i:j,l:r].astype(float)
    light=(np.ptp(strip,2)<32)&(strip.min(2)>74)
    return bool(light.mean()>.14 and light.mean(1).max()>.44)

def lip_path(im,points,manual,existing):
    a,b,c=points
    x=np.linspace(a[0],c[0],81)
    guide=np.interp(x,points[:,0],points[:,1])
    if manual:return x,guide
    # Follow the internal lip line, not the red extent of the lips.
    y=guide[:,None]+np.linspace(-.018,.018,19)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    z=cv2.remap(gray,(np.broadcast_to(x[:,None],y.shape)*len(im)).astype('f'),
                (y*len(im)).astype('f'),cv2.INTER_LINEAR).astype(float)
    k=np.arange(z.shape[1])
    cost=z*.006+.0026*(k-9)**2
    if existing:
        # Cut below the tooth strip. Keep a continuous gum line across
        # the dark gap at its centre.
        cost+=np.maximum(0,13-k)*.095*np.sin(np.linspace(0,np.pi,len(x)))[:,None]
    step=.041*(k[:,None]-k)**2
    prev=[]
    for j in range(1,len(x)):
        score=cost[j-1,:,None]+step
        prev.append(np.argmin(score,axis=0))
        cost[j]+=score.min(0)
    seq=[np.argmin(cost[-1])]
    for row in reversed(prev):seq.append(row[seq[-1]])
    line=y[np.arange(len(y)),seq[::-1]]
    return x,np.convolve(np.pad(line,2,mode='edge'),[.08,.24,.36,.24,.08],'valid')


class Surface:
    def __init__(self,mesh,band,center,w):
        self.v=np.c_[mesh['p'],mesh['n'],mesh['uv']]
        self.original=len(self.v)
        self.faces=mesh['t'].copy()
        self.group=mesh['group'].copy()
        self.band=band
        self.center,self.w=center,w
        self.segments=[]
        self.links=[]
        self.seam=[]
    def split(self,field,x0,x1,mark=False):
        # Compute signed distances on original triangle corners. Intersections
        # shared by adjacent faces reuse the same vertex, even on a fold.
        q=rows(self.v[:,:3],self.center,self.w)
        x,y,z=q.T
        dist=y-field(x)
        dist[abs(dist)<1.e-8]=1.e-8
        tri=self.faces
        sign=dist[tri]>0
        good=(sign.any(1)&(~sign).any(1)&(self.group==0)&
              (x[tri].max(1)>x0)&(x[tri].min(1)<x1)&(z[tri].min(1)>(-.26 if mark else -.39)))
        if not mark:
            # Both curves meet at their endpoints. Avoid splitting the same
            # near-zero edge twice on the coincident outer extensions.
            good &= (abs(dist[tri]).min(1)>1.5e-5)
        if getattr(self,"depth28",None) is not None:
            import depth28
            good[good]=depth28.on_skin(self,q,np.flatnonzero(good))
        hit=np.flatnonzero(good)
        if not len(hit):return 0
        vertex=[];lookup={};added=[];labels=[]
        def point(i,j,side):
            a,b=sorted((int(i),int(j)))
            if (a,b) not in lookup:
                u=dist[a]/(dist[a]-dist[b])
                v=(1-u)*self.v[a]+u*self.v[b]
                v[3:6]/=max(1e-8,np.linalg.norm(v[3:6]))
                idx=len(self.v)+len(vertex)
                vertex.append(v)
                if mark:
                    vertex.append(v.copy())
                    self.seam.append((idx,idx+1))
                lookup[a,b]=idx
                self.links.append((a,b,float(u),idx,mark))
            return lookup[a,b]+int(mark and side)
        for k in hit:
            face=tri[k];out=[[],[]];pairs=[]
            for i,j in zip(face,np.roll(face,-1)):
                side=int(dist[i]>0)
                out[side].append(int(i))
                if side!=int(dist[j]>0):
                    a=point(i,j,0);b=point(i,j,1)
                    out[0].append(a);out[1].append(b)
                    pairs.append((a,b))
            if mark:self.segments.append(pairs)
            for polygon in out:
                for j in range(1,len(polygon)-1):
                    added.append((polygon[0],polygon[j],polygon[j+1]))
                    labels.append(self.group[k])
        self.v=np.vstack([self.v,vertex])
        self.faces=np.vstack([tri[~good],np.asarray(added,dtype=tri.dtype)])
        self.group=np.r_[self.group[~good],np.asarray(labels,dtype=self.group.dtype)]
        self.band['firstFace']=np.array(int(self.band['firstFace'])-int(good[:int(self.band['firstFace'])].sum()))
        return len(hit)

    def lining(self,lip):
        # The two coincident lip rims are backed by a recessed V section.
        # A separate chart in the unoccupied atlas quadrant shades the inner
        # wall and dental strip. All outer lip UVs remain the source UVs.
        require(len(self.seam)>=6,'唇缝没有穿过足够的表面，请校正三个唇部标记。')
        ids=np.array(self.seam)
        anchor=self.v[ids[:,0]]
        x=rows(anchor[:,:3],self.center,self.w)[:,0]
        a,_,c=lip
        width=c[0]-a[0]
        r=(x-a[0])/width
        require(r.min()<.24 and r.max()>.76,'唇缝截面过短，请重新标记两个嘴角。')
        # Keep a narrow, hidden rest depth. Each row follows the current
        # opening and has an individual depth profile.
        distances=[0,.09,.13,.145,.16,.19,.21,.17,.12,.08,0]
        self.oral_t=np.array([0,.07,.12,.23,.28,.33,.57,.75,.86,.94,1.])
        offset=len(self.v)
        idx={a:i for i,(a,b) in enumerate(self.seam)}
        self.inner=np.arange(offset,offset+len(ids)*len(distances)).reshape(len(distances),len(ids))
        verts=np.tile(anchor,(len(distances),1,1))
        verts[:,:,2]-=self.w*width*np.array(distances)[:,None]*np.clip(1-(2*r-1)**2,.17,1)
        # Keep the support hidden behind the lips at rest.
        verts[:,:,1]+=self.w*width*np.sin(2*np.pi*self.oral_t)[:,None]*.012
        verts[:,:,3:6]=[0,0,1]
        verts[:,:,6]=.65+.21*np.clip(r,0,1)
        verts[:,:,7]=.15+.17*self.oral_t[:,None]
        add=[]
        for (i,_),(j,_) in self.segments:
            a,b=idx[i],idx[j]
            if x[a]>x[b]:a,b=b,a
            for prev,nxt in zip(self.inner,self.inner[1:]):
                add.extend([(prev[a],nxt[a],nxt[b]),(prev[a],nxt[b],prev[b])])
        self.v=np.vstack([self.v,verts.reshape(-1,8)])
        self.faces=np.vstack([self.faces,np.array(add,dtype=self.faces.dtype)])
        self.group=np.r_[self.group,np.zeros(len(add),self.group.dtype)]
        self.lips=ids

def shade_mouth(stage,existing):
    # Atlas region is outside both the scaled source chart and native UVs.
    with Image.open(stage/'face.png') as im:
        x0,y0=np.floor(np.array([.65,.15])*im.width).astype(int)
        wd,ht=np.ceil(np.array([.21,.17])*im.width).astype(int)
        y,x=np.mgrid[-12:ht+12,-12:wd+12]
        x=x/wd;y=y/ht
        u=2*x-1
        col=np.empty(x.shape+(3,),'f');col[:]=[49,14,22]
        def mix(c,r):
            col[:]+=(np.asarray(c,dtype='f')-col)*r[:,:,None]
        mix([143,47,54],smooth((.33-y)/.32)*.72)
        mix([165,64,71],smooth((y-.58-.11*u*u)/.26))
        teeth=smooth((y-.083)/.046)*smooth((.37-y-.095*u*u-.014*np.cos(x*44))/.024)
        fade=np.clip(1-.72*u*u-.16*np.maximum(0,np.cos(x*44))**14,0,1)
        if not existing:mix([221,194,174],teeth*fade)
        mix([93,34,37],smooth((y-.86)/.11))
        im.paste(Image.fromarray(col.astype('u1')),(x0-12,y0-12))
        im.save(stage/'d5face.png',compress_level=1)
    (stage/'d5face.png').replace(stage/'face.png')

def boundary_weights(surface,vm,stage,o):
    """Fade facial motion at retained skin edges touching the independent hair.

    Work in registered head space. Protect every coincident UV copy and every
    cut/neck row, not an arbitrary scalp height. Inserted face vertices use
    the same smooth envelope as the source surface.
    """
    from scipy.spatial import cKDTree
    p=surface.v[:,:3]
    n=surface.original
    seam=np.flatnonzero(vm['origin']>0)
    guards=[p[seam]]
    shared=np.empty(0,dtype=int)
    if o.get('kind')=='hair' and (stage/'locks.npz').is_file():
        with np.load(stage/'locks.npz',allow_pickle=False) as locks:
            hair=locks['arr_0']
        eps=surface.w*2.e-6
        shared=np.flatnonzero(cKDTree(hair).query(p[:n],distance_upper_bound=eps)[0]<eps)
        if len(shared):guards.append(p[shared])
    # Cover the thin triangles of the hairline, without reaching across a
    # fringe that merely overlaps the brow from a frontal camera angle.
    dist=cKDTree(np.vstack(guards)).query(p,distance_upper_bound=.086*surface.w)[0]
    weight=smooth((dist/surface.w-.003)/.082)
    if o.get('kind')=='hair':
        require(np.all(weight[surface.lips]>.99),
                '唇缝太靠近发束或裁线，请检查涂选、裁切高度与嘴角标记。')
    return weight,shared

def limit_eyes(p,faces,move,indices,groups,pinned=None):
    # Project only the at-risk wedges onto a positive oriented area. Apply
    # a common correction at coincident UV copies to avoid opening a crack.
    support=faces[move[faces].any((1,2))]
    def normal(q):
        a,b,c=q.transpose(1,0,2)
        return np.cross(b-a,c-a)
    old=normal(p[support])
    size=np.linalg.norm(old,axis=1)
    axis=old/np.maximum(1e-16,size[:,None])
    for _ in range(18):
        tri=(p+move)[support]
        signed=(normal(tri)*axis).sum(1)
        bad=(signed<.018*size)&(size>1.e-13)
        if not bad.any():break
        a,b,c=tri[bad].transpose(1,0,2)
        g=np.stack([np.cross(b-c,axis[bad]),np.cross(c-a,axis[bad]),np.cross(a-b,axis[bad])],axis=1)
        gain=(.025*size[bad]-signed[bad])/np.maximum(1.e-14,(g*g).sum((1,2)))
        correction=np.zeros((len(indices),3))
        np.add.at(correction,groups[support[bad]].ravel(),(g*gain[:,None,None]).reshape(-1,3))
        move+=.84*correction[groups]
        if pinned is not None:move[pinned]=0.
    return move

def guard_motion(work,frames):
    """Correct isolated inverted wedges left by thin triangles in an action.

    Only examine the visible skin, after the eye openings and before lining.
    Project in displacement space. Do not move either lip rim, neck or hair
    contacts, and keep a common correction for coincident source UV copies.
    """
    p=work.v[:,:3]
    f=work.faces[work.faces.max(1)<work.inner.min()]
    stop=np.zeros(len(p),bool)
    stop[np.r_[work.fixed,work.lips.ravel(),work.inner.ravel()]]=True
    _,group=np.unique(p.round(8),axis=0,return_inverse=True)
    group=group.ravel()
    stop=np.isin(group,group[stop])
    def normal(v):
        a,b,c=v.transpose(1,0,2)
        return np.cross(b-a,c-a)
    base=normal(p[f])
    size=np.linalg.norm(base,axis=1)
    axis=base/np.maximum(1.e-16,size[:,None])
    def inverted(d):
        signed=(normal((p+d)[f])*axis).sum(1)
        return np.flatnonzero((signed<0)&(size>1.e-13))
    for key,d in frames.items():
        bad=inverted(d)
        if not len(bad):continue
        original=d.copy()
        require(len(bad)<150,'表情区域有较多翻面，请核对眼口标记。')
        for _ in range(32):
            # Recompute after each local projection. The vast majority of
            # frames take the fast path and remain byte-for-byte identical.
            for j in bad:
                idx=f[j]
                a,b,c=p[idx]+d[idx]
                n=axis[j]
                signed=np.dot(np.cross(b-a,c-a),n)
                if signed>=0:continue
                g=np.cross(np.array([b-c,c-a,a-b]),n)
                g[stop[idx]]=0
                gain=(.025*size[j]-signed)/max(1.e-18,(g*g).sum())
                require(np.linalg.norm(gain*g)<.008*work.w,'局部翻面调整过大，请核对眼口标记。')
                for i,shift in zip(idx,gain*g):
                    if shift.any():d[group==group[i]]+=shift
            bad=inverted(d)
            if not len(bad):break
        require(not len(bad) and np.linalg.norm(d-original,axis=1).max()<.004*work.w,
                '局部表情网格翻折，请检查眼角和嘴角标记。')
        assert np.array_equal(d[stop],original[stop])

def motion(surface,z,band,lip,vm,weight=None):
    p=surface.v[:,:3]
    x,y,depth=rows(p,surface.center,surface.w).T
    delta=np.zeros_like(p)
    locked=np.unique(np.r_[band['target'],band['top'],band['layers'].ravel()])
    free=smooth((depth+.27)/.10)
    # Outer canthi lie deeper than the centre of a curved face.
    for k in (0,4):
        a,b,c,d=z[k:k+4]
        zone=(x>a[0]-.02)&(x<c[0]+.02)&(y>b[1]-.05)&(y<d[1]+.04)
        free[zone]=smooth((depth[zone]+.39)/.074)
    free[locked]=0
    pinned=None
    if weight is not None:
        free*=weight
        pinned=weight==0
    for j in [0,4]:
        a,b,c,d=z[j:j+4]
        require(np.sum((x>a[0])&(x<c[0])&(y>b[1]-.025)&(y<d[1]+.025)&(depth>-.23))>10,
                '眼区没有足够的有效网格，请核对 D5 标记。')
    frames={}
    _,indices,groups=np.unique(p.round(8),axis=0,return_index=True,return_inverse=True)
    groups=groups.ravel()
    test_faces=surface.faces[(depth[surface.faces].min(1)>-.39)&(y[surface.faces].max(1)<z[8:,1].min()-.05)]
    def send(k,move):
        move=move*[surface.w,-surface.w,surface.w]*free[:,None]
        if k<=25:
            move=limit_eyes(p,test_faces,move,indices,groups,pinned)
        move[np.max(abs(move),axis=1)<1.e-9]=0.
        require(np.isfinite(move).all() and not np.any(move[locked]) and np.any(move),
                'D5 动作超出有效区域，请核对标记。')
        frames['f'+str(k)]=move.astype('<f4')
    def eye(k):
        a,b,c,d=z[k:k+4]
        half=(c[0]-a[0])/2
        h=d[1]-b[1]
        cx=(a[0]+c[0])/2
        q=(x-cx)/half
        root=np.maximum(0,1-q*q)
        top,bottom=aperture(x,z[k:k+4])
        gap=np.maximum(0,bottom-top)
        close=top+gap*(.735+.069*root)
        # A monotone map on each vertical section. The textured aperture
        # folds into a fine lash line. Outer skin recovers over one lid width.
        inside=np.clip(y,top,bottom)
        # Restrict the upper skin influence to the local eyelid. Brows
        # have independent presets and must not be dragged into a blink.
        weight=1-smooth(abs(y-inside)/np.where(y<top,.34*h,.78*h))
        field=(close-inside)*.986*weight
        field[gap<=0]=0
        blink=delta.copy();blink[:,1]=field
        blink[:,2]=.04*gap*weight
        lift=delta.copy();lift[:,1]=-gap*.21*weight*root
        brow=(1-smooth((abs(q)-.45)/1.13))*(1-smooth(abs(y-(b[1]-.70*h))/(1.07*h)))
        brow*=smooth((b[1]+.05*h-y)/(.51*h))
        brow*=smooth((x-z[2,0]+.02)/.09) if k else smooth((z[4,0]-x+.02)/.09)
        arc=delta.copy();arc[:,1]=-brow*h*.31
        tilt=arc.copy();tilt[:,1]*=np.clip(q,-1,1)*(-1 if k else 1)
        return blink,lift,arc,tilt
    L,U,lb,lt=eye(0);R,V,rb,rt=eye(4)
    close=L+R;up=U+V
    for k,d in {1:close,2:R,3:L,4:.30*close+up,5:close+up,6:close+.35*up,
                7:R+.25*L+.35*(V+.25*U),8:L+.25*R+.35*(U+.25*V),9:-.11*close,
                10:R+.76*V,11:L+.76*U,12:close+.76*up,13:.49*close,
                14:.17*close-.22*up,15:close-.16*up}.items():send(k,d)
    brows=lb+rb;tilt=lt+rt
    for k,d in {16:.43*brows-.22*tilt,17:.67*brows-.43*tilt,
                18:-.35*brows-.7*tilt,19:-.58*brows-.96*tilt,
                20:.21*brows+.64*tilt,21:.4*brows+.81*tilt,
                22:-.45*brows+.51*tilt,23:brows,24:rb,25:lb}.items():send(k,d)
    a,b,c=z[8:];half=(c[0]-a[0])/2
    cx=(a[0]+c[0])/2
    q=(x-cx)/half
    v=(y-np.interp(x,*lip))/half
    # Signed field for each face sheet. The opening vanishes at the
    # corners and the two copies coincide for a neutral or closed smile.
    low=v>0
    upper,lower=surface.lips.T
    low[upper]=False;low[lower]=True
    v[lower]=v[upper]=0.
    aperture_w=np.maximum(0,1-q*q)**1.08
    neighbor=(1-smooth((abs(q)-.74)/1.02))
    influence=neighbor*(1-smooth((abs(v)-.20)/.79))
    smile=neighbor*(1-smooth((abs(v)-.09)/.76))*np.minimum(1,q*q)
    # Keep the jaw within the original fade. No rigid drift of the seam.
    jaw=neighbor*smooth((v-.20)/.69)*(1-smooth((v-1.12)/.92))
    jaw[:surface.original]*=np.clip(vm['jaw_fade'],0,1)
    def mouth(opening,grin,stretch,rounding):
        move=delta.copy()
        move[:,0]=half*stretch*q*influence
        move[:,1]=-half*grin*smile
        open_y=aperture_w*(1-smooth((abs(v)-.035)/1.09))*np.where(low,.70,-.30)
        # Smooth the upper dental arc independently of the source Cupid’s bow.
        ease=aperture_w*(1-smooth((abs(v)-.04)/.78))
        move[:,1]+=half*opening*(open_y+.37*jaw)
        move[:,1]-=ease*min(1,opening/.28)*.60*(np.interp(x,*lip)-np.interp(x,z[[8,10],0],z[[8,10],1]))
        move[:,2]=half*(rounding*influence-.12*opening*jaw)
        # Follow rim positions exactly. The liner cannot open a side gap.
        alpha=surface.oral_t[:,None,None]
        move[surface.inner]=(1-alpha)*move[upper]+alpha*move[lower]
        return move
    for k,pars in {26:(0,.113,.067,0),27:(.266,.149,.096,0),
             28:(0,.159,.102,0),29:(.49,.187,.142,0),30:(0,-.07,.015,.021),
             31:(.34,-.084,.035,0),34:(0,-.066,-.108,.077),35:(.22,-.058,-.085,.057),
             42:( .49,0,-.026,-.005),52:(.48,0,-.02,0),53:(.175,.022,.123,0),
             54:(.169,0,-.21,.11),55:(.347,.04,.09,.01),56:(.43,0,-.17,.081)}.items():
        send(k,mouth(*pars))
    assert all(not d[locked].any() for d in frames.values())
    return frames,locked

def build(stage,o,meta,*,support_only=False,validate_pose=False):
    with np.load(stage/'A.npz') as data:mesh=dict(data)
    with np.load(stage/'native_band.npz') as data:band=dict(data)
    with np.load(stage/'vertex_map.npz') as data:vm=dict(data)
    from drivers.generic import ocular
    from binocular27 import PairOffset
    import depth28
    depth=[]
    info,center,w,im=landmarks.measure(stage,mesh,o,depth)
    meta['d5']=info
    z=np.asarray(info['points'])
    landmarks.verify(z)
    z=ocular.aperture_marks(z,info['manual'],im)
    info['points']=z.tolist()
    def deeper(limit):
        return landmarks.sample_view(mesh['p'],mesh['t'],mesh['uv'],mesh['n'],stage,depth_limit=limit)[0]
    new,note,layer,clean=depth28.evaluate(im,depth,z,info['manual'],deeper)
    meta['depth28']=note
    def run(alt):
        import copy
        points=new if alt else z
        landmarks.verify(points)
        data=dict(info,points=points.tolist(),notes=list(info['notes']))
        require(not data['notes'],'D5 定位置信度不足，请检查并确认眼口标记。')
        result=_solve(stage,o,support_only,validate_pose or alt,mesh,copy.deepcopy(band),vm,data,center,w,
                      clean if alt else im,points,layer if alt else None)
        meta['d5']=data
        if alt:note['mode']='filtered'
        return result
    prefer=layer is not None and note.get('obstructed',False)
    if prefer:
        try:return run(True)
        except ValueError as problem:note['candidateError']=str(problem)
    try:return run(False)
    except PairOffset:raise
    except ValueError as first:
        if layer is None or prefer:raise
        try:return run(True)
        except ValueError as problem:
            note['candidateError']=str(problem)
            raise first

def _solve(stage,o,support_only,validate_pose,mesh,band,vm,info,center,w,im,z,layer):
    from drivers.generic import ocular
    work=Surface(mesh,band,center,w)
    work.depth28=layer
    work.validate_pose=validate_pose
    for k in (0,4):
        eye=z[k:k+4]
        for end in (0,1):
            work.split(lambda x:aperture(x,eye)[end],eye[0,0]-.024,eye[2,0]+.024)
    existing=baked_teeth(im,z[8:])
    if existing:info['notes'].append('源模疑似露齿，保留原有牙面。请检查张口和闭口。')
    lip=lip_path(im,z[8:],info['manual'],existing)
    work.split(lambda x:np.interp(x,*lip),z[8,0]-.028,z[10,0]+.028,True)
    work.lining(z[8:])
    weight,shared=boundary_weights(work,vm,stage,o)
    frames,protected=motion(work,z,band,lip,vm,weight)
    out=stage/'drive'
    if not support_only:out.mkdir(exist_ok=True)
    guard=np.flatnonzero(weight==0)
    work.fixed=np.union1d(protected,guard)
    # Static completion needs the same veto as a driven export. Evaluate
    # the actual solve without emitting, applying or saving a facial rig.
    gaze=ocular.open_eyes(work,z,frames,im,None if support_only else out)
    if support_only:return work.faces,frames
    from expression40 import apply as transfer_expression
    with np.load(out/'ocular.npz',allow_pickle=False) as eye:
        transfer=transfer_expression(work,z,frames,(eye['left'],eye['right']))
    assert all(not move[guard].any() for move in frames.values())
    v=work.v;f=work.faces
    require(len(v)<200000 and f.max()<len(v) and np.isfinite(v).all(),'D5 网格容量不足，请先对源模减面。')
    assert np.array_equal(v[:work.original,:3],mesh['p'])
    assert np.array_equal(v[:work.original,6:],mesh['uv'])
    assert np.array_equal(v[:work.original,3:6],mesh['n'])
    first=int(band['firstFace']);cnt=int(band['faceCount'])
    assert np.isin(f[first:first+cnt],band['target']).all()
    np.savez(out/'A.npz',p=v[:,:3],t=f,uv=v[:,6:],n=v[:,3:6],ring=mesh['ring'],
             group=work.group,use=np.arange(len(v)))
    np.savez(out/'native_band.npz',**band)
    np.savez_compressed(out/'generic.npz',**frames)
    np.savez(out/'d5map.npz',links=np.array(work.links),lips=work.lips,inner=work.inner,
             protected=protected,guard=guard,shared=shared,original=work.original,guide=z,
             band=np.flatnonzero(vm['region']>=2))
    shade_mouth(stage,existing)
    ocular.swatch(stage,gaze['iris'])
    report=dict(code='generic',expression40=transfer,sourceTeeth=existing,manual=info['manual'],marks=info['points'],center=center.tolist(),width=w,
                gaze=gaze,previewEyeVertices=ocular.PREVIEW_COUNT,
                original=work.original,vertices=len(v),triangles=len(f),protected=len(protected),
                lips=len(work.lips),guarded=len(guard),hairContacts=len(shared),neutralMaxDelta=0,sourceUVMaxDelta=0,
                motion={key:int(np.count_nonzero(np.any(d,1))) for key,d in frames.items()})
    (out/'d5.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
    return report

def finish(stage,dev):
    import shutil
    backup=dev/'neutral'
    backup.mkdir()
    for name in ('A.npz','native_band.npz'):
        shutil.copyfile(dev/name,backup/name)
    for name in ('A.npz','native_band.npz','generic.npz','d5.json','d5map.npz','ocular.npz'):
        src=stage/'drive'/name
        shutil.copyfile(src,dev/name)
        require((dev/name).read_bytes()==src.read_bytes(),'D5 导出与校验预览不一致。')

POSE={'rest':0,'blink':1,'wink':2,'open':42,'smile':26,'brow':23,'squint':4,
      'a':52,'i':53,'u':54,'e':55,'o':56}
from drivers.generic import ocular
POSE.update(dict.fromkeys(ocular.GAZE,0))

# PH imports POSE for its own 39-channel reader. Keep additions local to HS2.
HS2_POSE=dict(POSE,anger=32,smirkR=38,smirkL=40,wideOpen=43,purse=44)
def pose(root,mode):
    from editor import mesh_bytes
    from expression40 import MIX
    require(mode in HS2_POSE or mode in MIX,'此动作尚未定义。')
    with np.load(root/'A.npz') as m:
        p,t,n,uv=[m[k] for k in ('p','t','n','uv')]
    if mode in MIX or HS2_POSE[mode]:
        weights=MIX[mode] if mode in MIX else {HS2_POSE[mode]:1.}
        with np.load(root/'generic.npz') as data:
            d=sum(weight*data['f'+str(j)] for j,weight in weights.items())
        from geometry import normals
        m0=normals(p,t)
        p=p+d
        n=unit(n+normals(p,t)-m0)
    p,t,n,uv=ocular.preview(root,mode,p,t,n,uv)
    marker=np.zeros(len(p))
    with np.load(root/'d5map.npz') as guide:
        if 'band' in guide:marker[guide['band']]=1
    return mesh_bytes(p,t,n,uv,marker)
