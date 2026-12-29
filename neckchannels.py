"""Match the body detail chart at the neck and release into the source's own skin."""
from compat28 import require_bundle
import json, hashlib
import numpy as np
import UnityPy, cv2
from PIL import Image
from scipy.spatial import cKDTree
from geometry import angle, B, BF, BU, R, require, smooth
from neckshade import _sample

BODY_DETAIL='chara/00/ft_detail_b_00'
BODY_SHA='3990c55051c7b07ae500bc2617c79fd08a7f57aa27bc8992c2a757f8c5c4caa2'

def body_segments():
    # Use the body face that actually owns each edge, including its UV splits.
    dist,index=cKDTree(R).query(B)
    edges=np.vstack([BF[:,[0,1]],BF[:,[1,2]],BF[:,[2,0]]])
    edges=edges[(dist[edges]<1e-5).all(1)]
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    pairs=[]
    for i in range(len(R)):
        sides=sorted([i,(i+1)%len(R)])
        match=edges[np.all(np.sort(index[edges],1)==sides,axis=1)]
        require(len(match)==1,'未能核对身体颈圈贴图边界')
        a,b=match[0]
        pairs.append(BU[[a,b] if index[a]==i else [b,a]])
    return np.asarray(pairs)

def read_detail(game):
    data=(game/'abdata'/(BODY_DETAIL+'.unity3d')).read_bytes()
    require_bundle('chara/00/ft_detail_b_00',data)
    for o in UnityPy.load(data).objects:
        if o.type.name!='Texture2D':continue
        tex=o.read()
        if tex.m_Name=='cf_body_00_o':
            assert tex.m_ColorSpace==0 and tex.m_Height==tex.m_Width
            return np.asarray(tex.image.convert('RGB'))
    raise ValueError('未找到身体颈部遮蔽贴图')

def read_body_normal(game):
    data=(game/'abdata'/(BODY_DETAIL+'.unity3d')).read_bytes()
    require_bundle('chara/00/ft_detail_b_00',data)
    for obj in UnityPy.load(data).objects:
        if obj.type.name=='Texture2D':
            tex=obj.read()
            if tex.m_Name=='cf_body_00_n':
                assert tex.m_ColorSpace==0 and tex.m_Height==tex.m_Width
                return np.asarray(tex.image.convert('RGBA'))
    raise ValueError('未找到身体颈部法线贴图')

def _points(edges,steps):
    s=np.linspace(0,1,steps)[None,:,None]
    return (edges[:,:1]*(1-s)+edges[:,1:] * s).reshape(-1,edges.shape[-1])

def _angular_field(bu,body):
    # Keep circumferential variation (sides vs front/back). Diffuse only small
    # details that cannot continue across unrelated UV islands.
    from scipy.ndimage import gaussian_filter1d
    edges=np.stack([R,np.roll(R,-1,axis=0)],axis=1)
    t=angle(_points(edges,65))
    samples=_sample(body,_points(bu,65))
    bins=np.linspace(0,2*np.pi,1024,endpoint=False)
    values=np.column_stack([np.interp(bins,t,ch,period=2*np.pi) for ch in samples.T])
    lut=gaussian_filter1d(values,len(bins)*.025,axis=0,mode='wrap')
    def value(theta):
        index=np.rint(theta*len(bins)/(2*np.pi)).astype(int)%len(bins)
        return lut[index]
    return value

def _project(uv,world,tri,value,res=1024):
    # Low-frequency field only. Interpolate in the actual UV triangles, then
    # extend their margins to handle filtering. No effect outside the collar.
    q=uv*res-.5
    img=np.zeros((res,res,3),np.float32)
    empty=np.ones((res,res),np.uint8)
    for face in tri:
        a,b,c=q[face]
        lo,hi=np.floor(q[face].min(0)).astype(int),np.ceil(q[face].max(0)).astype(int)
        x0,y0=np.clip(lo,0,res-1); x1,y1=np.clip(hi,0,res-1)
        if (x1-x0+1)*(y1-y0+1)>.05*res**2:continue
        ab,ac=b-a,c-a
        den=ab[0]*ac[1]-ac[0]*ab[1]
        if abs(den)<1.e-8:continue
        y,x=np.ogrid[y0:y1+1,x0:x1+1]
        v=((x-a[0])*ac[1]-(y-a[1])*ac[0])/den
        w=(ab[0]*(y-a[1])-ab[1]*(x-a[0]))/den
        j,i=np.where((v>=0)&(w>=0)&(v+w<=1))
        p,r,s=world[face]
        pts=p+v[j,i,None]*(r-p)+w[j,i,None]*(s-p)
        img[y0+j,x0+i]=value(angle(pts))
        empty[y0+j,x0+i]=0
    ids=np.unique(tri)
    require(len(ids)>0,'未找到可匹配的颈部过渡面')
    x,y=np.rint(q[ids]).astype(int).clip(0,res-1).T
    img[y,x]=value(angle(world[ids]))
    empty[y,x]=0
    _,label=cv2.distanceTransformWithLabels(empty,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    palette=np.zeros((label.max()+1,3),np.float32)
    palette[label[empty==0]]=img[empty==0]
    return cv2.GaussianBlur(palette[label],(5,5),.85)

def _occlusion(full,dev,stats,collar,value,neutral):
    L=len(collar)
    nb=dict(np.load(dev/'native_band.npz'))
    m=dict(np.load(dev/'A.npz'))
    uv,p,t=m['uv'],m['p'],m['t']
    first=int(nb['firstFace'])
    native=_project(uv,p,t[first:first+int(nb['faceCount'])],value)
    # Only the lower half belongs to the native skin. Resize in small slabs.
    for k in range(L,2*L,128):
        y,x=np.mgrid[k:min(k+128,2*L),0:2*L].astype('f')
        coords=np.stack([x,y],axis=-1)
        part=cv2.remap(native,(coords+.5)*(len(native)/(2*L))-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        full[k:k+len(part)]=np.rint(part).astype('u1')
    full[:L,:L]=neutral
    x0,y0,x1,y1=stats['chart']
    source=uv*2
    ix,iy=(source*L).astype(int).clip(0,L-1).T
    active=(collar[iy,ix]>0)&(iy<y0)
    tri=t[:first]
    tri=tri[active[tri].any(1)]
    y,x=np.nonzero(collar[:y0])
    if len(y) and len(tri):
        low=_project(source,p,tri,value)
        colors=_sample(low,(np.column_stack([x,y])+.5)/L)
        full[y,x]=np.rint(neutral+(colors-neutral)*(collar[y,x,None]/255.))
    cx,cy=stats['uv_center']
    y,x=np.ogrid[y0:y1,x0:x1]
    full[y0:y1,x0:x1]=np.rint(value(np.arctan2((x+.5)/L-cx,(y+.5)/L-cy)))

def _lip(full,lower,upper,body,detail,base,native_normals=None):
    # Extend into the UV margin as well as the native skirt. Distance is local
    # to each UV edge, with a compact support strictly short of the upper seam.
    # The transition across the rest of the neck uses mesh distance instead.
    size=len(full)
    start=size//2
    best=np.full((size-start,size),65535,np.uint16)
    roof=cKDTree(_points(upper,256))
    for (a,b),(u,v) in zip(lower,body):
        edge=b-a
        length=edge@edge
        assert length>0
        t0=np.linspace(0,1,65)
        span=roof.query(a+edge*t0[:,None])[0]*.77
        limit=span.max()
        x0,y0=np.maximum(0,np.floor((np.minimum(a,b)-limit)*size).astype(int))
        x1,y1=np.minimum(size,np.ceil((np.maximum(a,b)+limit)*size).astype(int))
        assert y0>=start
        y,x=np.ogrid[y0:y1,x0:x1]
        dx=(x+.5)/size-a[0];dy=(y+.5)/size-a[1]
        t=np.clip((dx*edge[0]+dy*edge[1])/length,0,1)
        d=np.hypot(dx-t*edge[0],dy-t*edge[1])/np.interp(t,t0,span)
        yi,xi=np.where(d<1.)
        j=yi+y0;i=xi+x0
        alpha=1-smooth((d[yi,xi]-.12)/.88)
        # Closest edge wins, including near vertices where both fades plateau.
        distance=np.rint(65534*d[yi,xi]).astype(np.uint16)
        use=distance<best[j-start,i]
        if not use.any():continue
        q=t[yi[use],xi[use]]
        j,i=j[use],i[use]
        best[j-start,i]=distance[use]
        if detail is not None:
            target=_sample(detail,u+q[:,None]*(v-u))
        else:
            target=_sample(native_normals,np.column_stack([i+.5,j+.5])/size)
        origin=full[j,i].astype(float) if detail is not None else base
        full[j,i]=np.rint(origin+(target-origin)*alpha[use,None]).clip(0,255).astype('u1')

def bake_channels(game,dev,stats):
    from native_skin import native,source_segments
    ref=native()
    assert np.array_equal(ref['p'][ref['ix']],R)
    lower=source_segments(ref,ref['ix'])
    upper=source_segments(ref,ref['rim'])
    bu=body_segments()
    body=read_detail(game)
    s=_sample(body,_points(bu,65))
    tone=np.median(s,axis=0).astype(float)
    np.savez(dev/'native_edges.npz',uv=lower,body=bu)
    # Only the native skirt accesses the lower half. Upper quadrant charts stay
    # neutral everywhere except the locked collar mask from preview.
    with Image.open(dev/'collar.png') as raster:
        collar=np.array(raster)
    L=len(collar)
    assert collar.shape==(L,L) and stats['face_size']==2*L
    full=np.empty((2*L,2*L,3),np.uint8)
    full[:]=tone
    neutral=np.array([184.,244.,0.])
    _occlusion(full,dev,stats,collar,_angular_field(bu,body),neutral)
    if stats.get('nape_art'):
        from nape_art import occlusion
        occlusion(full,dev,stats,neutral)
    _lip(full,lower,upper,bu,body,tone)
    Image.fromarray(full).save(dev/'occlusion.png',compress_level=1)
    del full,body
    # Upper copies have different tangent frames. Fade to flat before they
    # meet. Keep the native perturbation at the physical body contact.
    data=(game/'abdata/chara/30/ft_skin_f_30.unity3d').read_bytes()
    require_bundle('chara/30/ft_skin_f_30',data)
    tex=next(o.read() for o in UnityPy.load(data).objects if o.type.name=='Texture2D' and o.read().m_Name=='cf_head_02_00_n')
    assert tex.m_ColorSpace==0
    native_normals=np.asarray(tex.image.convert('RGBA'))
    flat=np.array([255.,128.,128.,128.])
    full=np.empty((2*len(native_normals),2*len(native_normals),4),np.uint8)
    full[:]=flat
    _lip(full,lower,upper,bu,None,flat,native_normals)
    # Match the actual body's packed perturbation at contact. The native
    # face chart alone has a different neutral value. Keep its falloff.
    body_normal=read_body_normal(game)
    contact=_sample(body_normal,_points(bu,65))
    require(np.ptp(contact,axis=0).max()<=1,'身体接口的法线并非平坦场，请复核游戏资源版本。')
    _lip(full,lower,upper,bu,body_normal,flat)
    measured=_sample(full,_points(lower,65))
    gap=int(np.max(np.abs(measured.astype(int)-contact.astype(int))))
    require(gap<=1,'身体接口法线未对齐，请复核原始贴图。')
    stats['normalContact']=dict(samples=len(contact),maxError=gap,body='cf_body_00_n')
    Image.fromarray(full).save(dev/'normal.png',compress_level=1)
    stats['channels']=dict(body='cf_body_00_o',edge_count=len(bu),contact_median=tone.tolist(),
                           angular=True,neutral=neutral.tolist(),mask='collar.png',normal='body contact through native chart to flat')
    (dev/'shading.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),'utf8')

